"""Run all pipeline stages in order (orchestration, no subprocess)."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from src import config
from src.analyze_images import run as run_analyze
from src.build_final_manifest import run as run_build_final
from src.build_gallery_page import run as run_build_gallery
from src.download_dataset import run as run_download
from src.edit_images_comfyui import run as run_edit
from src.generate_prompts import run as run_generate_prompts
from src.torch_device import default_cli_device
from src.utils import setup_logging

logger = logging.getLogger(__name__)


class _Stage(NamedTuple):
    name: str
    fn: Callable[[], None]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the full HF image pipeline: download → analyze → prompts → edit → manifest.",
    )
    p.add_argument(
        "--count",
        type=int,
        default=config.DEFAULT_IMAGE_COUNT,
        help="Number of images to download (passed to download_dataset only).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=config.DEFAULT_SEED,
        help="Random seed for dataset selection (download_dataset only).",
    )
    p.add_argument(
        "--url-timeout",
        type=int,
        default=300,
        help="Timeout (seconds) for coco_url download (download_dataset only).",
    )
    p.add_argument(
        "--url-retries",
        type=int,
        default=3,
        help="Retries for coco_url download (download_dataset only).",
    )
    p.add_argument(
        "--url-total-timeout",
        type=int,
        default=240,
        help="Hard cap (seconds) per single coco_url download (download_dataset only).",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Passed through to every stage that supports it.",
    )
    p.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default=default_cli_device(),
        help="BLIP-2 device for the analyze_images stage (same semantics as python -m src.analyze_images).",
    )
    p.add_argument(
        "--require-cuda",
        action="store_true",
        help="Require CUDA for analyze_images (same as python -m src.analyze_images --require-cuda).",
    )
    p.add_argument(
        "--comfyui-server",
        default="http://127.0.0.1:8000",
        help="ComfyUI server URL (used by edit_images_comfyui stage).",
    )
    p.add_argument(
        "--comfyui-workflow",
        default="workflows/comfyui_qwen_image_edit.api.json",
        help="Path to ComfyUI workflow in API format (used by edit_images_comfyui stage).",
    )
    ns = p.parse_args()
    if ns.count < 1:
        p.error("--count must be >= 1")
    return ns


def run(
    count: int,
    seed: int,
    url_timeout: int,
    url_retries: int,
    url_total_timeout: int,
    force: bool,
    device: str,
    require_cuda: bool,
    *,
    comfyui_server: str,
    comfyui_workflow: str,
) -> None:
    """Execute pipeline stages in order; each stage is a direct Python call."""
    logger.info(
        "Pipeline start (count=%s, seed=%s, force=%s, device=%s, require_cuda=%s, comfyui_server=%s)",
        count,
        seed,
        force,
        device,
        require_cuda,
        comfyui_server,
    )

    stages: tuple[_Stage, ...] = (
        _Stage(
            "download_dataset",
            lambda: run_download(
                count=count,
                seed=seed,
                force=force,
                url_timeout_s=int(url_timeout),
                url_retries=int(url_retries),
                url_total_timeout_s=int(url_total_timeout),
            ),
        ),
        _Stage(
            "analyze_images",
            lambda: run_analyze(force=force, device=device, require_cuda=require_cuda),
        ),
        _Stage(
            "generate_prompts",
            lambda: run_generate_prompts(
                force=force, device=device, require_cuda=require_cuda
            ),
        ),
        _Stage(
            "edit_images_comfyui",
            lambda: run_edit(
                server=comfyui_server,
                workflow_path=Path(comfyui_workflow),
                force=force,
            ),
        ),
        _Stage("build_final_manifest", lambda: run_build_final(force=force)),
        _Stage(
            "build_gallery_page",
            lambda: run_build_gallery(
                in_path=str(Path(config.RESULTS_DIR) / "final_results.json"),
                out_path=str(Path(config.RESULTS_DIR) / "gallery.html"),
                title="Image edit gallery",
                only_success=False,
                limit=0,
            ),
        ),
    )

    for stage in stages:
        logger.info("Stage: %s", stage.name)
        stage.fn()

    logger.info("Pipeline finished.")


def main() -> None:
    args = parse_args()
    setup_logging()
    run(
        count=args.count,
        seed=args.seed,
        url_timeout=int(args.url_timeout),
        url_retries=int(args.url_retries),
        url_total_timeout=int(args.url_total_timeout),
        force=args.force,
        device=args.device,
        require_cuda=args.require_cuda,
        comfyui_server=args.comfyui_server,
        comfyui_workflow=args.comfyui_workflow,
    )


if __name__ == "__main__":
    main()
