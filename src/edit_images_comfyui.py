"""Edit images via ComfyUI API (batch over results/edit_prompts.json).

This is the most Windows-stable path: ComfyUI loads the heavy model; we only drive its HTTP API.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import requests

from src import config
from src.config import EditPromptRecord
from src.utils import ensure_dir, load_json, make_edit_image_name, resize_image_if_needed, setup_logging

logger = logging.getLogger(__name__)


def _deep_replace(obj: Any, mapping: dict[str, str]) -> Any:
    if isinstance(obj, str):
        out = obj
        for k, v in mapping.items():
            out = out.replace(k, v)
        return out
    if isinstance(obj, list):
        return [_deep_replace(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: _deep_replace(v, mapping) for k, v in obj.items()}
    return obj


def _load_workflow(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "prompt" in raw and isinstance(raw["prompt"], dict):
        return raw["prompt"]
    if isinstance(raw, dict):
        # This might be a ComfyUI "API format" export (a dict of node_id -> node spec).
        # If it's a UI (LiteGraph) export, it will contain "nodes"/"links" and is NOT accepted by /prompt.
        if "nodes" in raw and "links" in raw:
            raise ValueError(
                "This looks like a ComfyUI UI workflow export (has 'nodes'/'links'). "
                "Please export in API format (ComfyUI: Workflow → Save (API Format)) "
                "and point --workflow to that JSON."
            )
        return raw
    raise ValueError(
        f"Workflow JSON must be an object (API format) or {{'prompt': ...}}; got {type(raw).__name__}"
    )


def _apply_comfyui_api_placeholders(workflow: dict[str, Any], *, image_name: str, prompt: str) -> dict[str, Any]:
    """Patch common ComfyUI API-workflow fields in-place (copy returned).

    Your exported workflow uses:
    - LoadImage.inputs.image
    - PrimitiveStringMultiline.inputs.value (then wired into TextEncode node)
    """
    wf = json.loads(json.dumps(workflow))  # cheap deep copy
    for _node_id, node in wf.items():
        if not isinstance(node, dict):
            continue
        ctype = node.get("class_type")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        if ctype == "LoadImage" and isinstance(inputs.get("image"), str):
            inputs["image"] = image_name
        if ctype == "PrimitiveStringMultiline" and isinstance(inputs.get("value"), str):
            inputs["value"] = prompt
    return wf


def _upload_image(session: requests.Session, server: str, image_path: Path) -> str:
    url = f"{server}/upload/image"
    with image_path.open("rb") as f:
        files = {"image": (image_path.name, f, "image/jpeg")}
        data = {"overwrite": "true"}
        r = session.post(url, files=files, data=data, timeout=120)
    r.raise_for_status()
    j = r.json()
    name = j.get("name") or j.get("filename")
    if not name:
        raise RuntimeError(f"Unexpected upload response: {j}")
    return str(name)


def _submit_prompt(session: requests.Session, server: str, workflow_prompt: dict[str, Any]) -> str:
    url = f"{server}/prompt"
    payload = {"prompt": workflow_prompt, "client_id": str(uuid.uuid4())}
    r = session.post(url, json=payload, timeout=120)
    r.raise_for_status()
    j = r.json()
    pid = j.get("prompt_id")
    if not pid:
        raise RuntimeError(f"Unexpected /prompt response: {j}")
    return str(pid)


def _wait_for_history(session: requests.Session, server: str, prompt_id: str, *, poll_s: float = 1.0) -> dict[str, Any]:
    url = f"{server}/history/{prompt_id}"
    while True:
        r = session.get(url, timeout=120)
        r.raise_for_status()
        j = r.json()
        if isinstance(j, dict) and prompt_id in j:
            return j[prompt_id]
        time.sleep(poll_s)


def _download_first_output_image(session: requests.Session, server: str, history: dict[str, Any], dest: Path) -> None:
    outputs = history.get("outputs") or {}
    for _node_id, node_out in outputs.items():
        imgs = node_out.get("images") if isinstance(node_out, dict) else None
        if not imgs:
            continue
        first = imgs[0]
        filename = first.get("filename")
        subfolder = first.get("subfolder", "")
        ftype = first.get("type", "output")
        if not filename:
            continue
        view = f"{server}/view"
        params = {"filename": filename, "subfolder": subfolder, "type": ftype}
        r = session.get(view, params=params, timeout=300)
        r.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        return
    raise RuntimeError(f"No images found in history outputs: keys={list(outputs.keys())}")


def _load_edit_prompts(path: Path) -> list[EditPromptRecord]:
    raw = load_json(path)
    if not isinstance(raw, list) or not raw:
        return []
    rows: list[EditPromptRecord] = []
    for item in raw:
        if isinstance(item, dict) and item.get("image_id"):
            rows.append(item)  # type: ignore[assignment]
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch edit via ComfyUI API.")
    p.add_argument("--server", default="http://127.0.0.1:8000", help="ComfyUI server URL.")
    p.add_argument(
        "--workflow",
        default=str(Path("workflows/comfyui_qwen_image_edit.api.json")),
        help="Workflow JSON exported from ComfyUI (API format).",
    )
    p.add_argument("--force", action="store_true", help="Re-run editing if output file exists.")
    p.add_argument(
        "--ids",
        default="",
        help="Comma-separated image_id list to process (example: img_0008,img_0012). If empty, process all.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most N images (after filtering). 0 = no limit.",
    )
    return p.parse_args()


def run(server: str, workflow_path: Path, force: bool, *, ids: set[str] | None = None, limit: int = 0) -> str:
    root = config.PROJECT_ROOT
    prompts_path = root / config.EDIT_PROMPTS_PATH
    print(f"edit_images_comfyui: reading prompts from {prompts_path}", flush=True)
    rows = _load_edit_prompts(prompts_path)
    if not rows:
        print("edit_images_comfyui: no rows; run generate_prompts first.", flush=True)
        return "no_rows"

    base_workflow = _load_workflow(workflow_path)

    out_dir = ensure_dir(root / config.EDITED_DIR)
    session = requests.Session()

    pending: list[EditPromptRecord] = []
    for row in rows:
        image_id = str(row["image_id"])
        if ids is not None and image_id not in ids:
            continue
        dest = out_dir / make_edit_image_name(image_id)
        if not force and dest.is_file():
            continue
        if not str(row.get("edit_prompt") or "").strip():
            continue
        pending.append(row)

    if not pending:
        print("edit_images_comfyui: nothing to do (use --force to regenerate).", flush=True)
        return "no_pending"

    if limit and limit > 0:
        pending = pending[:limit]
    print(f"edit_images_comfyui: will process {len(pending)} image(s).", flush=True)

    saved = 0
    for row in pending:
        image_id = str(row["image_id"])
        file_name = str(row.get("file_name") or f"{image_id}.jpg")
        src = (root / config.INPUT_DIR / file_name).resolve()
        dest = (root / config.EDITED_DIR / make_edit_image_name(image_id)).resolve()
        prompt = str(row.get("edit_prompt") or "").strip()

        try:
            if not src.is_file():
                raise FileNotFoundError(f"Source image not found: {src}")

            # Resize on client side to match pipeline expectation (keeps ComfyUI workflow simpler).
            from PIL import Image

            with Image.open(src) as im:
                rgb = im.convert("RGB")
            rgb = resize_image_if_needed(rgb, int(config.TARGET_SIZE))
            with tempfile.NamedTemporaryFile(suffix=f"_{image_id}.png", delete=False) as f:
                tmp_path = Path(f.name)
            try:
                rgb.save(tmp_path, format="PNG")
                uploaded_name = _upload_image(session, server, tmp_path)
            finally:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass

            wf = _apply_comfyui_api_placeholders(base_workflow, image_name=uploaded_name, prompt=prompt)

            pid = _submit_prompt(session, server, wf)
            hist = _wait_for_history(session, server, pid)
            _download_first_output_image(session, server, hist, dest)
            saved += 1
            print(f"edit_images_comfyui: saved {saved}/{len(pending)} — {dest.name}", flush=True)
        except Exception:
            logger.exception("ComfyUI edit failed for %s", image_id)
            print(f"edit_images_comfyui: FAILED on {image_id}", flush=True)

    print(f"edit_images_comfyui: done — saved {saved}/{len(pending)}", flush=True)
    return "completed"


def main() -> None:
    args = parse_args()
    setup_logging()
    ids = None
    if str(args.ids).strip():
        ids = {s.strip() for s in str(args.ids).split(",") if s.strip()}
    try:
        status = run(
            server=str(args.server).rstrip("/"),
            workflow_path=Path(args.workflow),
            force=bool(args.force),
            ids=ids,
            limit=int(args.limit or 0),
        )
    except Exception as err:
        logging.exception("edit_images_comfyui stopped with an error")
        print(f"edit_images_comfyui: FATAL {type(err).__name__}: {err}", file=sys.stderr, flush=True)
        raise SystemExit(1) from err

    if status == "no_rows":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

