"""Project-wide constants and path configuration."""

from __future__ import annotations

import os

# Load `.env` early so HF_TOKEN/HF_HOME are visible
from pathlib import Path

# --- Directory layout (relative to project root) ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except Exception:
    # Optional dependency; keep working without .env
    pass

# Hugging Face cache (models, hub). We do NOT hardcode a machine-specific path here.
# If you want to move the cache off the system drive, set HF_HOME in the environment
# or in `.env` (see `.env.example`).
HF_HOME_DEFAULT: str | None = None
if HF_HOME_DEFAULT:
    os.environ.setdefault("HF_HOME", HF_HOME_DEFAULT)

# Windows: safetensors uses memory-mapped IO by default; on some setups this can
# crash the process with "fatal exception: access violation" while loading
# checkpoint shards. Disabling mmap is slower but much more robust.
if os.name == "nt":
    os.environ.setdefault("SAFETENSORS_DISABLE_MMAP", "1")
    os.environ.setdefault("SAFETENSORS_FAST_GPU", "0")
    # hf-xet backend has had stability issues on Windows; disable it to force
    # standard HTTP downloads.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    # Reduce noisy warning; caching still works without symlinks.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from typing import Literal, TypedDict

# --- Hugging Face identifiers ---
DATASET_NAME = "phiyodr/coco2017"
BLIP2_MODEL_ID = "Salesforce/blip2-opt-2.7b"
PROMPT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# --- Defaults ---
DEFAULT_IMAGE_COUNT = 24
DEFAULT_SEED = 42
TARGET_SIZE = 512

INPUT_DIR = Path("data/input")
EDITED_DIR = Path("data/edited")
RESULTS_DIR = Path("results")

INPUT_MANIFEST_PATH = RESULTS_DIR / "input_manifest.json"
IMAGE_ANALYSIS_PATH = RESULTS_DIR / "image_analysis.json"
EDIT_PROMPTS_PATH = RESULTS_DIR / "edit_prompts.json"
FINAL_RESULTS_PATH = RESULTS_DIR / "final_results.json"

ALLOWED_EDIT_TYPES: tuple[str, ...] = (
    "background_change",
    "weather_atmosphere",
    "color_style",
    "simple_object_addition",
)

EditTypeLiteral = Literal[
    "background_change",
    "weather_atmosphere",
    "color_style",
    "simple_object_addition",
]

# BLIP-2: keep questions short so the model echoes less; two passes (caption vs objects).
BLIP2_CAPTION_PROMPT = "Question: Describe this photo in one English sentence. Answer:"
BLIP2_OBJECTS_PROMPT = (
    "Question: List visible things as nouns only, separated by commas "
    "(example: person, dog, tree, sky). Aim for 8–15 items; short nouns, no full sentences. Answer:"
)

# Vision encoder cost scales with pixels; cap before the processor for speed.
BLIP2_IMAGE_MAX_EDGE = 384
BLIP2_CAPTION_MAX_NEW_TOKENS = 56
BLIP2_OBJECTS_MAX_NEW_TOKENS = 112

# Used when CLI passes ``--device auto`` and env BLIP2_DEVICE is unset: "auto" = CUDA then MPS then CPU.
# On Windows/Linux the script default is ``--device cuda`` (see analyze_images.parse_args).
BLIP2_DEVICE = "auto"

# Cap how many object tags we keep after filtering junk / long phrases.
BLIP2_MAX_OBJECT_ITEMS = 28

PROMPT_MODEL_SYSTEM_PROMPT = (
    "You generate a single short image-edit instruction in English. "
    "The edit must be realistic, one clear change, not remove the main subject, "
    "and must not be unsafe, NSFW, violent, graphic, or political. "
    "Do not radically rebuild the whole scene. "
    "Respond exactly in this format:\n"
    "EditType: <one of: background_change, weather_atmosphere, color_style, "
    "simple_object_addition>\n"
    "Prompt: <short edit prompt>"
)

FALLBACK_EDIT_TYPE: EditTypeLiteral = "color_style"
FALLBACK_EDIT_PROMPT = "make the lighting warm and cinematic"


MAX_EDIT_PROMPT_LENGTH = 200


# --- JSON record shapes (for typing and documentation) ---


class InputManifestRecord(TypedDict):
    image_id: str
    dataset_name: str
    dataset_index: int
    original_file_name: str
    local_path: str


class ImageAnalysisRecord(TypedDict):
    image_id: str
    file_name: str
    source_path: str
    caption: str
    objects: list[str]
    raw_response: str


class EditPromptRecord(TypedDict):
    image_id: str
    file_name: str
    caption: str
    objects: list[str]
    edit_type: str
    edit_prompt: str
    raw_response: str


class FinalResultRecord(TypedDict):
    image_id: str
    file_name: str
    source_image: str
    caption: str
    objects: list[str]
    edit_type: str
    edit_prompt: str
    edited_image: str | None
    status: Literal["success", "failed"]
