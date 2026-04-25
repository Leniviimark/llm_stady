"""Step 1: download subset from COCO2017 HF dataset into data/input/."""

from __future__ import annotations

import argparse
import logging
import random
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, cast

from datasets import Dataset, concatenate_datasets, load_dataset
from PIL import Image

from src import config
from src.config import InputManifestRecord
from src.utils import ensure_dir, load_json, make_image_id, save_json, set_seed, setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download images from Hugging Face dataset.")
    p.add_argument("--count", type=int, default=config.DEFAULT_IMAGE_COUNT, help="Number of images.")
    p.add_argument("--seed", type=int, default=config.DEFAULT_SEED, help="Random seed for selection.")
    p.add_argument("--force", action="store_true", help="Re-download / overwrite manifest entries.")
    p.add_argument("--url-timeout", type=int, default=300, help="Timeout (seconds) for coco_url download.")
    p.add_argument("--url-retries", type=int, default=3, help="Retries for coco_url download.")
    p.add_argument(
        "--url-total-timeout",
        type=int,
        default=240,
        help="Hard cap (seconds) per single coco_url download (prevents hangs).",
    )
    return p.parse_args()


def _load_combined_dataset() -> Dataset:
    """Load train+validation as a single indexed dataset."""
    ds_dict = load_dataset(config.DATASET_NAME)
    train = ds_dict["train"]
    val = ds_dict["validation"]
    return cast(Dataset, concatenate_datasets([train, val]))


def _select_indices(total: int, count: int, seed: int) -> list[int]:
    """Deterministic random subset of row indices (unique)."""
    set_seed(seed)
    if count <= 0:
        return []
    k = min(count, total)
    if k < count:
        logger.warning("Requested count=%s exceeds dataset size=%s; using %s.", count, total, k)
    return random.sample(range(total), k)


def _pil_from_row(
    row: Mapping[str, Any],
    *,
    url_timeout_s: int,
    url_retries: int,
    url_total_timeout_s: int,
) -> Image.Image:
    """Build RGB PIL image from HF row (Image column or remote URL)."""
    raw = row.get("image")
    if raw is not None:
        # HF datasets typically decodes to a PIL image, but depending on features/decoding
        # it can also be a proxy object or a dict. Try a few safe coercions before HTTP.
        if isinstance(raw, Image.Image):
            return raw.convert("RGB")
        if hasattr(raw, "convert"):
            try:
                return cast(Any, raw).convert("RGB")
            except Exception:
                pass
        if hasattr(raw, "to_pil"):
            try:
                return cast(Any, raw).to_pil().convert("RGB")
            except Exception:
                pass
        if isinstance(raw, dict):
            if raw.get("bytes"):
                return Image.open(BytesIO(raw["bytes"])).convert("RGB")
            path = raw.get("path")
            if path:
                return Image.open(path).convert("RGB")

    url = row.get("coco_url")
    if not url:
        raise ValueError("Row has no decodable image and no coco_url.")

    import urllib.error
    import urllib.request

    req = urllib.request.Request(str(url), headers={"User-Agent": "hf-image-edit-pipeline/1.0"})
    last_err: Exception | None = None
    for attempt in range(max(1, int(url_retries))):
        try:
            logger.info("Downloading coco_url (attempt %s/%s): %s", attempt + 1, max(1, int(url_retries)), url)
            start = time.monotonic()
            hard_cap = max(1, int(url_total_timeout_s))
            per_io_timeout = max(1, int(url_timeout_s))
            chunks: list[bytes] = []
            total = 0
            with urllib.request.urlopen(req, timeout=per_io_timeout) as resp:
                while True:
                    if time.monotonic() - start > hard_cap:
                        raise TimeoutError(f"coco_url download exceeded {hard_cap}s")
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
                    if total and total % (1024 * 1024 * 5) < len(chunk):
                        logger.info("...downloaded %.1f MB from coco_url", total / (1024 * 1024))
            data = b"".join(chunks)
            return Image.open(BytesIO(data)).convert("RGB")
        except (TimeoutError, urllib.error.URLError, OSError) as e:
            last_err = e
            if attempt < max(1, int(url_retries)) - 1:
                logger.warning(
                    "Failed to download coco_url (attempt %s/%s): %s",
                    attempt + 1,
                    max(1, int(url_retries)),
                    url,
                )
                continue
            break
    raise RuntimeError(f"Failed to download image from {url!r}") from last_err


def _relative_input_path(image_id: str) -> str:
    return (config.INPUT_DIR / f"{image_id}.jpg").as_posix()


def _manifest_index_by_image_id(rows: Any) -> dict[str, InputManifestRecord]:
    out: dict[str, InputManifestRecord] = {}
    if not isinstance(rows, list):
        return out
    for item in rows:
        if not isinstance(item, dict):
            continue
        iid = str(item.get("image_id", ""))
        if iid:
            out[iid] = cast(InputManifestRecord, item)
    return out


def _should_skip_write(
    dest: Path,
    force: bool,
    image_id: str,
    dataset_index: int,
    prev_by_id: dict[str, InputManifestRecord],
) -> bool:
    if force or not dest.is_file():
        return False
    prev = prev_by_id.get(image_id)
    if prev is not None and int(prev.get("dataset_index", -1)) != dataset_index:
        logger.warning(
            "Existing file %s was produced for a different dataset_index; "
            "manifest will follow current selection. Use --force to replace bytes.",
            dest,
        )
    return True


def run(
    count: int,
    seed: int,
    force: bool,
    *,
    url_timeout_s: int,
    url_retries: int,
    url_total_timeout_s: int,
) -> None:
    """Download ``count`` images with fixed ``seed`` and write ``input_manifest.json``."""
    if count < 1:
        raise SystemExit("--count must be >= 1")

    root = config.PROJECT_ROOT
    ensure_dir(root / config.INPUT_DIR)
    ensure_dir(root / config.RESULTS_DIR)
    manifest_path = root / config.INPUT_MANIFEST_PATH

    prev_rows = load_json(manifest_path)
    prev_by_id = _manifest_index_by_image_id(prev_rows)

    full = _load_combined_dataset()
    total = len(full)

    # Robust mode: one bad URL must not kill the whole run.
    # Keep deterministic behavior by using a local RNG seeded with `seed`.
    rng = random.Random(seed)
    chosen = _select_indices(total, count, seed)
    used: set[int] = set()

    manifest: list[InputManifestRecord] = []
    failures = 0
    max_attempts = min(total, max(count, 1) * 10)
    attempts = 0

    def _next_index() -> int | None:
        nonlocal chosen
        while chosen:
            idx = chosen.pop(0)
            if idx not in used:
                return idx
        # Fallback: draw new indices until we find an unused one.
        for _ in range(total):
            idx = rng.randrange(total)
            if idx not in used:
                return idx
        return None

    while len(manifest) < count and attempts < max_attempts:
        dataset_index = _next_index()
        if dataset_index is None:
            break
        attempts += 1
        used.add(dataset_index)

        slot = len(manifest)
        image_id = make_image_id(slot + 1)
        rel_path = _relative_input_path(image_id)
        dest = root / Path(rel_path)
        try:
            row = full[dataset_index]
            file_name_field = row.get("file_name")
            original_name = Path(str(file_name_field)).name if file_name_field else f"{dataset_index}.jpg"

            skip_write = _should_skip_write(dest, force, image_id, dataset_index, prev_by_id)

            if not skip_write:
                pil = _pil_from_row(
                    row,
                    url_timeout_s=url_timeout_s,
                    url_retries=url_retries,
                    url_total_timeout_s=url_total_timeout_s,
                )
                dest.parent.mkdir(parents=True, exist_ok=True)
                pil.save(dest, format="JPEG", quality=95, optimize=True)
                logger.info("Saved %s (dataset_index=%s)", rel_path, dataset_index)
            else:
                logger.info("Skip save (exists, no --force): %s", rel_path)

            rec: InputManifestRecord = {
                "image_id": image_id,
                "dataset_name": config.DATASET_NAME,
                "dataset_index": int(dataset_index),
                "original_file_name": original_name,
                "local_path": rel_path,
            }
            manifest.append(rec)
        except Exception as e:
            failures += 1
            logger.warning("Failed on dataset_index=%s (%s). Will try another image.", dataset_index, e)
            continue

    if len(manifest) < count:
        logger.warning(
            "Only downloaded %s/%s images (%s failures). Consider --url-timeout/--url-retries or setting HF_TOKEN.",
            len(manifest),
            count,
            failures,
        )

    save_json(manifest_path, manifest)
    logger.info("Wrote manifest with %s entries to %s", len(manifest), manifest_path.relative_to(root))


def main() -> None:
    args = parse_args()
    setup_logging()
    run(
        count=args.count,
        seed=args.seed,
        force=args.force,
        url_timeout_s=args.url_timeout,
        url_retries=args.url_retries,
        url_total_timeout_s=args.url_total_timeout,
    )


if __name__ == "__main__":
    main()
