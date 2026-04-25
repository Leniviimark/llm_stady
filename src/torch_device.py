"""Shared PyTorch device selection (CUDA / MPS / CPU) for all inference stages."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from typing import Any

from src import config

CUDA_INSTALL_HINT = (
    "Install a CUDA-enabled PyTorch build: https://pytorch.org/get-started/locally/ — "
    "with uv: run `uv sync` from the project root (torch is resolved from the CUDA wheel index). "
    "With pip: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`"
)


def default_cli_device() -> str:
    """Prefer explicit CUDA on Windows/Linux; keep ``auto`` on macOS (MPS from PyPI)."""
    if sys.platform == "darwin":
        return "auto"
    return "cuda"


def log_torch_runtime(torch: Any, log: logging.Logger) -> None:
    cuda_built = getattr(torch.version, "cuda", None)
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    log.info(
        "Torch: %s | executable=%s | torch.version.cuda=%r | cuda.is_available=%s | "
        "device_count=%s | CUDA_VISIBLE_DEVICES=%r",
        torch.__version__,
        sys.executable,
        cuda_built,
        torch.cuda.is_available(),
        n_gpu,
        os.environ.get("CUDA_VISIBLE_DEVICES"),
    )


def warn_if_nvidia_visible_but_torch_has_no_cuda(torch: Any, log: logging.Logger) -> None:
    if torch.cuda.is_available():
        return
    if getattr(torch.version, "cuda", None) is not None:
        log.error(
            "PyTorch includes CUDA %s but torch.cuda.is_available() is False — "
            "check NVIDIA driver, CUDA runtime, and CUDA_VISIBLE_DEVICES.",
            torch.version.cuda,
        )
        return
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return
    run_kw: dict[str, Any] = {"capture_output": True, "text": True, "timeout": 5}
    if sys.platform == "win32":
        run_kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        r = subprocess.run([nvidia_smi, "-L"], **run_kw)
    except (OSError, subprocess.SubprocessError):
        return
    if r.returncode != 0 or not (r.stdout or "").strip():
        return
    log.error(
        "nvidia-smi lists a GPU, but this PyTorch build has no CUDA (torch.version.cuda is None). "
        "Use `uv sync` in this project or reinstall torch with CUDA for:\n  %s\n%s",
        sys.executable,
        CUDA_INSTALL_HINT,
    )


def resolve_torch_device(
    torch: Any,
    cli_device: str,
    require_cuda: bool,
    *,
    log: logging.Logger,
    label: str,
) -> Any:
    """Pick ``torch.device``: CLI > env ``BLIP2_DEVICE`` > ``config.BLIP2_DEVICE`` > auto."""
    pref = cli_device.strip().lower()
    if pref == "auto":
        env = os.environ.get("BLIP2_DEVICE", "").strip().lower()
        if env in ("cuda", "mps", "cpu"):
            pref = env
        else:
            pref = str(getattr(config, "BLIP2_DEVICE", "auto")).lower()

    if pref == "auto":
        if torch.cuda.is_available():
            log.info("%s device: CUDA (%s)", label, torch.cuda.get_device_name(0))
            return torch.device("cuda")
        mps_b = getattr(torch.backends, "mps", None)
        if mps_b is not None and mps_b.is_available():
            log.info("%s device: MPS (Apple GPU)", label)
            return torch.device("mps")
        log.warning("%s device: CPU (no CUDA/MPS). %s", label, CUDA_INSTALL_HINT)
        return torch.device("cpu")

    if pref == "cuda":
        if torch.cuda.is_available():
            log.info("%s device: CUDA (%s)", label, torch.cuda.get_device_name(0))
            return torch.device("cuda")
        msg = "CUDA was requested but torch.cuda.is_available() is False. " + CUDA_INSTALL_HINT
        if require_cuda:
            raise RuntimeError(msg)
        log.error("%s %s Falling back to CPU.", label, msg)
        return torch.device("cpu")

    if pref == "mps":
        mps_b = getattr(torch.backends, "mps", None)
        if mps_b is not None and mps_b.is_available():
            log.info("%s device: MPS", label)
            return torch.device("mps")
        log.warning("%s: MPS requested but not available; using CPU.", label)
        return torch.device("cpu")

    log.info("%s device: CPU (forced)", label)
    return torch.device("cpu")


def dtype_for_torch_device(torch: Any, device: Any) -> Any:
    """FP16 on NVIDIA GPU; FP32 on MPS and CPU (more stable for MPS/diffusers)."""
    if device.type == "cuda":
        return torch.float16
    return torch.float32
