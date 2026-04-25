"""Step 5: merge manifests into final_results.json (no ML models)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, cast

from src import config
from src.config import EditPromptRecord, FinalResultRecord, ImageAnalysisRecord, InputManifestRecord
from src.utils import load_json, make_edit_image_name, save_json, setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build merged final_results.json.")
    p.add_argument(
        "--force",
        action="store_true",
        help="Log when overwriting an existing final_results.json (merge always runs).",
    )
    return p.parse_args()


def _as_manifest_rows(raw: Any) -> list[InputManifestRecord]:
    if not isinstance(raw, list):
        return []
    out: list[InputManifestRecord] = []
    for item in raw:
        if isinstance(item, dict) and item.get("image_id"):
            out.append(cast(InputManifestRecord, dict(item)))
    return out


def _by_image_id_analysis(raw: Any) -> dict[str, ImageAnalysisRecord]:
    if not isinstance(raw, list):
        return {}
    m: dict[str, ImageAnalysisRecord] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        iid = str(item.get("image_id", ""))
        if iid:
            m[iid] = cast(ImageAnalysisRecord, dict(item))
    return m


def _by_image_id_prompts(raw: Any) -> dict[str, EditPromptRecord]:
    if not isinstance(raw, list):
        return {}
    m: dict[str, EditPromptRecord] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        iid = str(item.get("image_id", ""))
        if iid:
            m[iid] = cast(EditPromptRecord, dict(item))
    return m


def _objects_as_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(x) for x in value if str(x).strip()]


def build_records(root: Path) -> list[FinalResultRecord]:
    inputs = _as_manifest_rows(load_json(root / config.INPUT_MANIFEST_PATH))
    if not inputs:
        logger.warning("input_manifest.json is missing or empty; final_results.json will be empty.")

    analysis_by_id = _by_image_id_analysis(load_json(root / config.IMAGE_ANALYSIS_PATH))
    prompts_by_id = _by_image_id_prompts(load_json(root / config.EDIT_PROMPTS_PATH))

    results: list[FinalResultRecord] = []
    for inp in inputs:
        image_id = str(inp["image_id"])
        src_rel = str(inp.get("local_path") or "").replace("\\", "/").strip()
        if not src_rel:
            logger.warning("Missing local_path for %s", image_id)
            continue

        analysis = analysis_by_id.get(image_id, cast(ImageAnalysisRecord, {}))
        prompts = prompts_by_id.get(image_id, cast(EditPromptRecord, {}))

        file_name = str(analysis.get("file_name") or Path(src_rel).name or f"{image_id}.jpg")
        caption = str(analysis.get("caption") or prompts.get("caption") or "")
        raw_objects = analysis.get("objects")
        if raw_objects is None:
            raw_objects = prompts.get("objects")
        objects = _objects_as_str_list(raw_objects)
        edit_type = str(prompts.get("edit_type") or "")
        edit_prompt = str(prompts.get("edit_prompt") or "")

        edited_rel = (config.EDITED_DIR / make_edit_image_name(image_id)).as_posix()
        edited_abs = (root / Path(edited_rel)).resolve()
        if edited_abs.is_file():
            status: FinalResultRecord["status"] = "success"
            edited_out: str | None = edited_rel
        else:
            status = "failed"
            edited_out = None
            logger.warning("Edited image missing for %s (%s)", image_id, edited_rel)

        rec: FinalResultRecord = {
            "image_id": image_id,
            "file_name": file_name,
            "source_image": src_rel,
            "caption": caption,
            "objects": objects,
            "edit_type": edit_type,
            "edit_prompt": edit_prompt,
            "edited_image": edited_out,
            "status": status,
        }
        results.append(rec)

    return results


def run(force: bool) -> None:
    root = config.PROJECT_ROOT
    out_path = root / config.FINAL_RESULTS_PATH
    if force and out_path.is_file():
        logger.info("Regenerating existing %s (--force).", out_path.name)

    records = build_records(root)
    save_json(out_path, records)
    ok = sum(1 for r in records if r.get("status") == "success")
    logger.info(
        "Wrote %s records to %s (%s success, %s failed).",
        len(records),
        out_path.relative_to(root),
        ok,
        len(records) - ok,
    )


def main() -> None:
    args = parse_args()
    setup_logging()
    run(force=args.force)


if __name__ == "__main__":
    main()
