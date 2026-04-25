"""Shared helpers: I/O, seeds, parsing, logging."""

from __future__ import annotations

import json
import logging
import random
import re
import sys
from pathlib import Path
from typing import Any, Mapping, MutableSequence, TypedDict, TypeVar

T = TypeVar("T", bound=Mapping[str, Any])


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger once (idempotent enough for CLI scripts)."""
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_json(path: Path | str) -> Any:
    p = Path(path)
    if not p.is_file():
        return []
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path | str, data: Any) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def make_image_id(index: int) -> str:
    return f"img_{index:04d}"


def make_edit_image_name(image_id: str) -> str:
    return f"edit_{image_id}.png"


def normalize_objects(objects: list[str] | None) -> list[str]:
    if not objects:
        return []
    out: list[str] = []
    for o in objects:
        s = str(o).strip().lower()
        if s:
            out.append(s)
    return out


class Blip2ParseResult(TypedDict):
    caption: str
    objects: list[str]
    raw_response: str


def sanitize_blip2_completion(text: str) -> str:
    """
    BLIP-2 often continues past the answer and echoes another ``Question:`` block; drop that tail.
    """
    t = (text or "").strip()
    if not t:
        return ""
    m = re.search(r"(?is)(?:\n\s*){1,2}question\s*:", t)
    if m:
        t = t[: m.start()].strip()
    first_nl = t.find("\n")
    if first_nl != -1 and first_nl < len(t) - 1:
        tail = t[first_nl + 1 :]
        if re.search(r"(?im)^\s*question\s*:", tail):
            t = t[:first_nl].strip()
    return t


def clean_blip2_answer(text: str) -> str:
    """Strip echoed ``Answer:`` and collapse excessive whitespace after ``sanitize_blip2_completion``."""
    t = sanitize_blip2_completion(text)
    if not t:
        return ""
    t = re.sub(r"(?is)^\s*answer:\s*", "", t).strip()
    return t


def _trim_repeated_ngram_suffix(text: str, n: int = 3) -> str:
    """Remove trailing copies when the model repeats the same n-gram (e.g. ``… park park park``)."""
    words = text.split()
    changed = True
    while changed and len(words) >= n * 2:
        changed = False
        if words[-n:] == words[-2 * n : -n]:
            words = words[:-n]
            changed = True
    return " ".join(words)


def polish_blip_caption(text: str) -> str:
    """One concise caption: first meaningful line(s), no glued repetitions, no fake headings."""
    t = clean_blip2_answer(text)
    if not t:
        return ""
    t = re.sub(r"(?is)^(caption|description|title)\s*:\s*", "", t).strip()
    raw_lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if not raw_lines:
        return ""
    if len(raw_lines[0]) >= 36:
        base = raw_lines[0]
    elif len(raw_lines) >= 2:
        base = f"{raw_lines[0]} {raw_lines[1]}".strip()
    else:
        base = raw_lines[0]
    base = re.sub(r"\s+", " ", base).strip()
    base = _trim_repeated_ngram_suffix(base, n=3)
    base = _trim_repeated_ngram_suffix(base, n=4)
    if len(base) > 320:
        cut = base[:320].rsplit(" ", 1)[0]
        base = cut.rstrip(",; ") if cut else base[:320]
    return base


def _strip_leading_determiner(s: str) -> str:
    return re.sub(r"^(the|a|an)\s+", "", s.strip(), flags=re.I).strip()


def _explode_object_fragments(objects_line: str) -> list[str]:
    """Split on commas / newlines; also split long ``X and Y`` segments into separate tags."""
    raw = objects_line.strip()
    if not raw:
        return []
    pieces: list[str] = []
    for seg in re.split(r"[,;|/\n]+", raw):
        seg = seg.strip()
        if not seg:
            continue
        if len(seg) > 28 and re.search(r"\s+and\s+", seg, flags=re.I):
            for sub in re.split(r"\s+and\s+", seg, flags=re.I):
                sub = sub.strip()
                if sub:
                    pieces.append(sub)
        else:
            pieces.append(seg)
    return pieces


def _keep_blip_object_token(s: str) -> bool:
    """Drop echoed prompts, obvious sentences, and filler; allow short noun phrases."""
    sl = s.lower().strip()
    if not sl or len(sl) > 80:
        return False
    if sl in ("etc", "etc.", "things", "items", "stuff", "something", "object", "objects"):
        return False
    if "question:" in sl or sl.startswith("question"):
        return False
    if "answer:" in sl:
        return False
    if "list the main" in sl or "comma-separated" in sl or "nouns only" in sl:
        return False
    ntok = len(sl.split())
    if ntok > 12:
        return False
    if ntok > 5 and (
        " is " in sl
        or " are " in sl
        or " was " in sl
        or " were " in sl
        or " wearing " in sl
        or " doing " in sl
    ):
        return False
    return True


def blip_objects_answer_to_list(answer: str, max_items: int = 20) -> list[str]:
    """Turn a BLIP-2 objects answer into a deduped lowercase noun list."""
    t = clean_blip2_answer(answer)
    return _finalize_blip2_objects_line(t, max_items=max_items)


def _finalize_blip2_objects_line(objects_line: str, max_items: int = 20) -> list[str]:
    """Split, lower, trim, drop empties, dedupe (stable order), drop junk tokens."""
    if not objects_line or not objects_line.strip():
        return []
    parts = _explode_object_fragments(objects_line)
    stripped = [_strip_leading_determiner(p) for p in parts]
    normalized = normalize_objects(stripped)
    seen: set[str] = set()
    out: list[str] = []
    for x in normalized:
        if not _keep_blip_object_token(x):
            continue
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
        if len(out) >= max_items:
            break
    return out


def _strict_description_objects_lines(text: str) -> tuple[str | None, str | None]:
    """
    Strict template: a line ``Description: ...`` and a line ``Objects: ...``
    (case-insensitive labels). Returns (caption, objects_line) or (None, None).
    """
    if not text or not text.strip():
        return None, None
    raw = text.strip()
    dm = re.search(r"(?im)^\s*Description:\s*(.*?)\s*$", raw)
    om = re.search(r"(?im)^\s*Objects:\s*(.*?)\s*$", raw)
    if dm is None or om is None:
        return None, None
    caption = dm.group(1).strip()
    objects_line = om.group(1).strip()
    return caption, objects_line


def _find_objects_line_loose(text: str) -> tuple[str | None, str | None]:
    """
    Find ``Objects:`` anywhere (line-based value after first match).
    Returns (caption_candidate, objects_line) or (None, None) if no Objects.
    """
    if not text or not text.strip():
        return None, None
    raw = text.strip()
    m = re.search(r"(?im)Objects:\s*(.*?)(?:\n|$)", raw)
    if m is None:
        return None, None
    objects_line = m.group(1).strip()
    before = raw[: m.start()].strip()
    before = re.sub(r"(?im)^\s*Description:\s*", "", before)
    before = re.sub(r"(?im)\bDescription:\s*", " ", before).strip()
    caption_candidate = before if before else None
    return caption_candidate, objects_line


_OBJECT_COUNTER_SPAM = re.compile(r"\bobject\d+\b", re.IGNORECASE)


def _looks_like_object_counter_hallucination(text: str) -> bool:
    """True when the model kept generating ``object42``-style tokens from a bad prompt example."""
    if not text or not text.strip():
        return False
    return len(_OBJECT_COUNTER_SPAM.findall(text)) >= 6


def _first_phrase_caption(text: str) -> str:
    """Best-effort first phrase (sentence or line) for caption fallback."""
    t = text.strip()
    if not t:
        return ""
    t = re.sub(r"(?im)^\s*Description:\s*", "", t).strip()
    for part in re.split(r"(?<=[.!?])\s+|[\n\r]+", t):
        p = part.strip()
        if p:
            return p
    for part in re.split(r"[.!?\n]+", t):
        p = part.strip()
        if p:
            return p
    return t


def parse_blip2_response(text: str) -> Blip2ParseResult:
    """
    Parse BLIP-2 style text into ``caption``, ``objects``, ``raw_response``.

    Order: strict ``Description:`` / ``Objects:`` lines → any ``Objects:`` line
    → first phrase as caption with empty objects. Never raises.
    """
    raw_response = text if isinstance(text, str) else ""
    safe_empty: Blip2ParseResult = {
        "caption": "",
        "objects": [],
        "raw_response": raw_response,
    }
    try:
        if not raw_response.strip():
            safe_empty["caption"] = "(no caption)"
            return safe_empty

        if _looks_like_object_counter_hallucination(raw_response):
            return {
                "caption": "(unclear output; re-run with --force after prompt update)",
                "objects": [],
                "raw_response": raw_response,
            }

        # 1) Strict line template
        desc_s, obj_s = _strict_description_objects_lines(raw_response)
        if desc_s is not None and obj_s is not None:
            caption = desc_s.strip() if desc_s.strip() else _first_phrase_caption(raw_response)
            if not caption:
                caption = raw_response.strip() or "(no caption)"
            objects = _finalize_blip2_objects_line(obj_s)
            return {
                "caption": caption,
                "objects": objects,
                "raw_response": raw_response,
            }

        # 2) Any line containing Objects:
        cap_cand, obj_line = _find_objects_line_loose(raw_response)
        if obj_line is not None:
            caption = (cap_cand or "").strip()
            if not caption:
                caption = _first_phrase_caption(raw_response)
            if not caption:
                caption = raw_response.strip() or "(no caption)"
            objects = _finalize_blip2_objects_line(obj_line)
            return {
                "caption": caption,
                "objects": objects,
                "raw_response": raw_response,
            }

        # 3) First phrase only
        caption = _first_phrase_caption(raw_response)
        if not caption:
            caption = raw_response.strip() or "(no caption)"
        return {
            "caption": caption,
            "objects": [],
            "raw_response": raw_response,
        }
    except Exception:
        fallback = raw_response.strip() or "(no caption)"
        return {
            "caption": fallback,
            "objects": [],
            "raw_response": raw_response,
        }


def _extract_edittype_prompt(text: str) -> tuple[str | None, str | None]:
    if not text or not text.strip():
        return None, None
    raw = text.strip()
    et = re.search(r"(?im)^\s*EditType:\s*(.+?)\s*$", raw, re.MULTILINE)
    pr = re.search(r"(?im)^\s*Prompt:\s*(.+?)\s*$", raw, re.MULTILINE)
    edit_type = et.group(1).strip() if et else None
    prompt = pr.group(1).strip() if pr else None
    if edit_type is None or prompt is None:
        # Inline fallback
        et2 = re.search(r"(?i)EditType:\s*([^\n]+)", raw)
        pr2 = re.search(r"(?i)Prompt:\s*([^\n]+)", raw)
        edit_type = edit_type or (et2.group(1).strip() if et2 else None)
        prompt = prompt or (pr2.group(1).strip() if pr2 else None)
    return edit_type, prompt


def parse_prompt_model_response(text: str) -> tuple[str | None, str | None, str]:
    """Return (edit_type, edit_prompt, raw). Tolerates messy model output."""
    raw = text or ""
    edit_type, prompt = _extract_edittype_prompt(raw)
    return edit_type, prompt, raw


def resize_image_if_needed(image: Any, target_size: int) -> Any:
    """Resize to ``target_size`` square if needed; requires Pillow at runtime."""
    from PIL import Image as PILImage

    if not isinstance(image, PILImage.Image):
        raise TypeError("resize_image_if_needed expects a PIL.Image.Image")
    w, h = image.size
    if w == target_size and h == target_size:
        return image
    return image.resize((target_size, target_size), PILImage.Resampling.LANCZOS)


def append_or_update_record(
    records: MutableSequence[T],
    key_name: str,
    key_value: str,
    new_record: T,
) -> None:
    """Replace first record with matching key_value or append."""
    for i, rec in enumerate(records):
        if rec.get(key_name) == key_value:
            records[i] = new_record
            return
    records.append(new_record)
