"""Step 2: BLIP-2 image analysis (caption + objects)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, cast

from PIL import Image
from tqdm import tqdm
from transformers import Blip2ForConditionalGeneration, Blip2Processor

from src import config
from src.config import ImageAnalysisRecord, InputManifestRecord
from src.torch_device import (
    CUDA_INSTALL_HINT,
    default_cli_device,
    dtype_for_torch_device,
    log_torch_runtime,
    resolve_torch_device,
    warn_if_nvidia_visible_but_torch_has_no_cuda,
)
from src.utils import (
    append_or_update_record,
    blip_objects_answer_to_list,
    load_json,
    polish_blip_caption,
    save_json,
    setup_logging,
)

logger = logging.getLogger(__name__)


def _downscale_for_blip2(image: Image.Image, max_edge: int) -> Image.Image:
    """Shrink large photos before the processor to cut CPU/GPU work."""
    w, h = image.size
    if max(w, h) <= max_edge:
        return image
    out = image.copy()
    out.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return out


class Blip2VisionAnalyzer:
    """Thin wrapper around BLIP-2 for vision-conditioned text (Question / Answer style)."""

    def __init__(self, model_id: str, device_choice: str = "auto", require_cuda: bool = False) -> None:
        import torch

        self._torch = torch
        log_torch_runtime(torch, logger)
        if require_cuda and not torch.cuda.is_available():
            warn_if_nvidia_visible_but_torch_has_no_cuda(torch, logger)
            raise RuntimeError(
                "--require-cuda was set but torch.cuda.is_available() is False. "
                + CUDA_INSTALL_HINT
            )
        self._device = resolve_torch_device(
            torch, device_choice, require_cuda, log=logger, label="BLIP-2"
        )
        self._dtype = dtype_for_torch_device(torch, self._device)

        if self._device.type == "cpu":
            warn_if_nvidia_visible_but_torch_has_no_cuda(torch, logger)
            logger.warning("BLIP-2 is running on CPU; expect long runtimes and high RAM use.")

        if self._device.type == "cuda":
            try:
                torch.cuda.init()
                torch.zeros(1, device=self._device, dtype=torch.float16)
            except Exception:
                logger.exception("CUDA probe failed; install matching driver/CUDA or use --device cpu")
                raise
            if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available():
                torch.backends.cudnn.benchmark = True

        logger.info("Loading BLIP-2 processor: %s", model_id)
        self._processor = Blip2Processor.from_pretrained(model_id)

        logger.info("Loading BLIP-2 weights: %s (dtype=%s)", model_id, self._dtype)
        # On Windows, loading large sharded checkpoints can temporarily require a lot of
        # virtual memory. Prefer low-cpu-mem loading and (when possible) materialize
        # tensors directly on the target device to reduce peak RAM/pagefile pressure.
        load_kw: dict[str, Any] = {
            "torch_dtype": self._dtype,
            "low_cpu_mem_usage": True,
        }
        if self._device.type == "cuda":
            # Requires accelerate (already in deps). Keeps weights from staging fully on CPU.
            load_kw["device_map"] = {"": str(self._device)}
        self._model = Blip2ForConditionalGeneration.from_pretrained(model_id, **load_kw).to(self._device)
        self._model.eval()

        p0 = next(self._model.parameters())
        if self._device.type == "cuda" and p0.device.type != "cuda":
            logger.error(
                "Model weights ended up on %s instead of CUDA — inference may still hit CPU.",
                p0.device,
            )
        elif self._device.type != "cpu":
            logger.info("First parameter device: %s", p0.device)

    @property
    def device(self) -> str:
        return str(self._device)

    def _decode_new_tokens(self, model_inputs: dict[str, Any], output_ids: Any) -> str:
        """Decode only generated tokens; fall back to full-string prefix strip if needed."""
        tok = self._processor.tokenizer
        inp = model_inputs["input_ids"][0]
        out = output_ids[0]
        in_len = int(inp.shape[0])
        out_len = int(out.shape[0])
        if out_len > in_len:
            tail = out[in_len:]
            decoded = tok.decode(tail, skip_special_tokens=True).strip()
            if decoded:
                return decoded
        full = tok.decode(out, skip_special_tokens=True).strip()
        prefix = tok.decode(inp, skip_special_tokens=True).strip()
        if prefix and full.startswith(prefix):
            rest = full[len(prefix) :].strip()
            if rest:
                return rest
        return full

    def generate_answer(self, image: Image.Image, prompt: str, *, max_new_tokens: int | None = None) -> str:
        """Run vision-conditioned generation for one Question/Answer-style ``prompt``."""
        torch = self._torch
        inputs = self._processor(images=image, text=prompt, return_tensors="pt")
        model_inputs: dict[str, Any] = {}
        for key, value in inputs.items():
            value = value.to(self._device)
            if key == "pixel_values":
                value = value.to(dtype=self._dtype)
            model_inputs[key] = value

        if max_new_tokens is not None:
            max_new = int(max_new_tokens)
        else:
            max_new = int(getattr(config, "BLIP2_CAPTION_MAX_NEW_TOKENS", 56))
        tok = self._processor.tokenizer
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        eos_id = tok.eos_token_id
        gen_kw: dict[str, Any] = {
            **model_inputs,
            "max_new_tokens": max_new,
            "do_sample": False,
            "pad_token_id": pad_id,
        }
        if eos_id is not None:
            gen_kw["eos_token_id"] = eos_id
        with torch.inference_mode():
            output_ids = self._model.generate(**gen_kw)

        text = self._decode_new_tokens(model_inputs, output_ids)
        if not text:
            logger.warning(
                "BLIP-2 produced an empty decode (in_len=%s out_len=%s); try GPU or lower load.",
                int(model_inputs["input_ids"].shape[1]),
                int(output_ids.shape[1]),
            )
        return text


def _load_manifest(path: Path) -> list[InputManifestRecord]:
    raw = load_json(path)
    if not isinstance(raw, list) or not raw:
        return []
    out: list[InputManifestRecord] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        if not item.get("image_id") or not item.get("local_path"):
            logger.warning("Skipping malformed manifest row: %s", item)
            continue
        out.append(cast(InputManifestRecord, item))
    return out


def _load_analysis_records(path: Path) -> list[ImageAnalysisRecord]:
    raw = load_json(path)
    if not isinstance(raw, list):
        return []
    return [cast(ImageAnalysisRecord, dict(x)) for x in raw if isinstance(x, dict)]


def _resolve_image_path(local_path: str) -> Path:
    return (config.PROJECT_ROOT / Path(local_path)).resolve()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze images with BLIP-2.")
    p.add_argument("--force", action="store_true", help="Re-run analysis for existing image_ids.")
    p.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default=default_cli_device(),
        help=(
            "Inference device. Default: cuda on Windows/Linux, auto on macOS. "
            "Override with env BLIP2_DEVICE when passing --device auto."
        ),
    )
    p.add_argument(
        "--require-cuda",
        action="store_true",
        help="Exit with an error if CUDA is requested but not available (no silent CPU fallback).",
    )
    return p.parse_args()


def run(force: bool, device: str, require_cuda: bool) -> None:
    """Load manifest, run BLIP-2 per image, persist ``image_analysis.json`` incrementally."""
    manifest_path = config.PROJECT_ROOT / config.INPUT_MANIFEST_PATH
    analysis_path = config.PROJECT_ROOT / config.IMAGE_ANALYSIS_PATH

    manifest = _load_manifest(manifest_path)
    if not manifest:
        logger.error("No entries in %s; run download_dataset first.", manifest_path)
        return

    records = _load_analysis_records(analysis_path)
    done_ids: set[str] = set()
    if not force:
        done_ids = {str(r["image_id"]) for r in records if r.get("image_id")}

    wanted_ids = {str(e["image_id"]) for e in manifest}
    if not force and wanted_ids <= done_ids:
        logger.info("All manifest images already analyzed; use --force to re-run.")
        return

    analyzer = Blip2VisionAnalyzer(
        config.BLIP2_MODEL_ID,
        device_choice=device,
        require_cuda=require_cuda,
    )

    for entry in tqdm(manifest, desc="analyze_images"):
        image_id = str(entry["image_id"])
        if not force and image_id in done_ids:
            logger.info("Skip existing analysis: %s", image_id)
            continue

        rel_source = str(entry["local_path"]).replace("\\", "/")
        img_path = _resolve_image_path(rel_source)
        file_name = Path(rel_source).name

        try:
            if not img_path.is_file():
                raise FileNotFoundError(f"Image not found: {img_path}")

            with Image.open(img_path) as pil:
                pil_rgb = pil.convert("RGB")
            pil_rgb = _downscale_for_blip2(pil_rgb, int(config.BLIP2_IMAGE_MAX_EDGE))

            cap_raw = analyzer.generate_answer(
                pil_rgb,
                config.BLIP2_CAPTION_PROMPT,
                max_new_tokens=int(getattr(config, "BLIP2_CAPTION_MAX_NEW_TOKENS", 56)),
            )
            obj_raw = analyzer.generate_answer(
                pil_rgb,
                config.BLIP2_OBJECTS_PROMPT,
                max_new_tokens=int(getattr(config, "BLIP2_OBJECTS_MAX_NEW_TOKENS", 112)),
            )
            caption = polish_blip_caption(cap_raw) or "(no caption)"
            objects = blip_objects_answer_to_list(
                obj_raw,
                max_items=int(getattr(config, "BLIP2_MAX_OBJECT_ITEMS", 20)),
            )
            raw_response = f"[caption]\n{cap_raw}\n\n[objects]\n{obj_raw}"

            record: ImageAnalysisRecord = {
                "image_id": image_id,
                "file_name": file_name,
                "source_path": rel_source,
                "caption": caption,
                "objects": objects,
                "raw_response": raw_response,
            }
        except Exception:
            logger.exception("Analysis failed for %s", image_id)
            continue

        append_or_update_record(records, "image_id", image_id, record)
        save_json(analysis_path, records)
        done_ids.add(image_id)
        logger.info("Saved analysis for %s", image_id)


def main() -> None:
    args = parse_args()
    setup_logging()
    run(force=args.force, device=args.device, require_cuda=args.require_cuda)


if __name__ == "__main__":
    main()
