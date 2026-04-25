"""Step 3: generate edit prompts from captions/objects via instruction model."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, cast

from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src import config
from src.config import EditPromptRecord, ImageAnalysisRecord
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
    load_json,
    parse_prompt_model_response,
    save_json,
    setup_logging,
)

logger = logging.getLogger(__name__)

_MAX_NEW_TOKENS = 256


class QwenEditPromptGenerator:
    """Minimal wrapper around Qwen2.5 Instruct for one-shot edit prompt text (parsing in ``utils``)."""

    def __init__(
        self,
        model_id: str,
        system_prompt: str,
        *,
        device_choice: str = "auto",
        require_cuda: bool = False,
    ) -> None:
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
            torch, device_choice, require_cuda, log=logger, label="Qwen"
        )
        self._dtype = dtype_for_torch_device(torch, self._device)
        self._system_prompt = system_prompt

        if self._device.type == "cpu":
            warn_if_nvidia_visible_but_torch_has_no_cuda(torch, logger)
            logger.warning("Qwen is running on CPU; expect slow prompt generation.")

        logger.info("Loading tokenizer: %s", model_id)
        self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        logger.info("Loading model: %s (dtype=%s)", model_id, self._dtype)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=self._dtype,
            trust_remote_code=True,
        ).to(self._device)
        self._model.eval()

    def generate_raw_response(self, caption: str, objects: list[str]) -> str:
        """Return decoded assistant continuation (trimmed)."""
        torch = self._torch
        obj_text = ", ".join(objects) if objects else "(none listed)"
        user_content = (
            f"Caption: {caption}\n"
            f"Objects: {obj_text}\n\n"
            "Reply with exactly two lines in the required format (EditType, then Prompt)."
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": user_content},
        ]
        prompt_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        model_inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.inference_mode():
            output_ids = self._model.generate(
                **model_inputs,
                max_new_tokens=_MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
            )

        input_len = int(model_inputs["input_ids"].shape[1])
        new_tokens = output_ids[:, input_len:]
        return self._tokenizer.decode(new_tokens[0], skip_special_tokens=True).strip()


def _objects_as_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(x) for x in value if str(x).strip()]


def _load_image_analysis(path: Path) -> list[ImageAnalysisRecord]:
    raw = load_json(path)
    if not isinstance(raw, list) or not raw:
        return []
    out: list[ImageAnalysisRecord] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        if not item.get("image_id"):
            logger.warning("Skipping analysis row without image_id: %s", item)
            continue
        out.append(cast(ImageAnalysisRecord, dict(item)))
    return out


def _load_prompt_records(path: Path) -> list[EditPromptRecord]:
    raw = load_json(path)
    if not isinstance(raw, list):
        return []
    return [cast(EditPromptRecord, dict(x)) for x in raw if isinstance(x, dict)]


def _canonical_edit_type(value: str | None) -> str | None:
    if not value:
        return None
    v = value.strip().lower().replace("-", "_").replace(" ", "_")
    for allowed in config.ALLOWED_EDIT_TYPES:
        if v == allowed:
            return allowed
    return None


def _validate_or_fallback(
    edit_type: str | None,
    edit_prompt: str | None,
    raw_model_text: str,
) -> tuple[str, str, str]:
    """
    Return (edit_type, edit_prompt, raw_response for JSON).

    ``raw_response`` is always the model output string passed in as ``raw_model_text``.
    """
    raw_response = raw_model_text.strip()
    et = _canonical_edit_type(edit_type)
    pr = (edit_prompt or "").strip()
    if not pr:
        pr = None
    if et is None or pr is None:
        logger.warning(
            "Invalid model output; using fallback. parsed_type=%r parsed_prompt=%r raw=%r",
            edit_type,
            edit_prompt,
            raw_response[:500] if raw_response else "",
        )
        return (
            str(config.FALLBACK_EDIT_TYPE),
            str(config.FALLBACK_EDIT_PROMPT),
            raw_response,
        )
    if len(pr) > config.MAX_EDIT_PROMPT_LENGTH:
        pr = pr[: config.MAX_EDIT_PROMPT_LENGTH].rstrip()
        if not pr:
            return (
                str(config.FALLBACK_EDIT_TYPE),
                str(config.FALLBACK_EDIT_PROMPT),
                raw_response,
            )
    return et, pr, raw_response


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate edit prompts with Qwen Instruct.")
    p.add_argument("--force", action="store_true", help="Regenerate prompts for existing image_ids.")
    p.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default=default_cli_device(),
        help="Inference device (same as analyze_images).",
    )
    p.add_argument(
        "--require-cuda",
        action="store_true",
        help="Exit if CUDA is required but not available.",
    )
    return p.parse_args()


def run(force: bool, device: str, require_cuda: bool) -> None:
    """Read ``image_analysis.json``, call Qwen, write ``edit_prompts.json`` incrementally."""
    root = config.PROJECT_ROOT
    analysis_path = root / config.IMAGE_ANALYSIS_PATH
    prompts_path = root / config.EDIT_PROMPTS_PATH

    analysis_rows = _load_image_analysis(analysis_path)
    if not analysis_rows:
        logger.error("No rows in %s; run analyze_images first.", analysis_path)
        return

    records = _load_prompt_records(prompts_path)
    done_ids: set[str] = set()
    if not force:
        done_ids = {str(r["image_id"]) for r in records if r.get("image_id")}

    wanted_ids = {str(r["image_id"]) for r in analysis_rows}
    if not force and wanted_ids <= done_ids:
        logger.info("All analysis images already have edit prompts; use --force to regenerate.")
        return

    generator = QwenEditPromptGenerator(
        config.PROMPT_MODEL_ID,
        config.PROMPT_MODEL_SYSTEM_PROMPT,
        device_choice=device,
        require_cuda=require_cuda,
    )

    for row in tqdm(analysis_rows, desc="generate_prompts"):
        image_id = str(row["image_id"])
        if not force and image_id in done_ids:
            logger.info("Skip existing prompt record: %s", image_id)
            continue

        caption = str(row.get("caption") or "").strip()
        objects = _objects_as_list(row.get("objects"))
        file_name = str(row.get("file_name") or f"{image_id}.jpg")

        try:
            raw_text = generator.generate_raw_response(caption, objects)
            parsed_type, parsed_prompt, _ = parse_prompt_model_response(raw_text)
            edit_type, edit_prompt, raw_response = _validate_or_fallback(
                parsed_type,
                parsed_prompt,
                raw_text,
            )

            rec: EditPromptRecord = {
                "image_id": image_id,
                "file_name": file_name,
                "caption": caption,
                "objects": objects,
                "edit_type": edit_type,
                "edit_prompt": edit_prompt,
                "raw_response": raw_response,
            }
        except Exception:
            logger.exception("Prompt generation failed for %s", image_id)
            continue

        append_or_update_record(records, "image_id", image_id, rec)
        save_json(prompts_path, records)
        done_ids.add(image_id)
        logger.info("Saved edit prompt for %s", image_id)


def main() -> None:
    args = parse_args()
    setup_logging()
    run(force=args.force, device=args.device, require_cuda=args.require_cuda)


if __name__ == "__main__":
    main()
