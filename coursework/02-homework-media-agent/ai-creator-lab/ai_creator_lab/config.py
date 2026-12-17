"""Configuration constants, validation, and worker request builders."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .prompts import SCENES

SANA_MODEL = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
WORKER_IMAGE = "docker.io/mnrozhkov/santa-worker:v0.1.0"

WIDTH = 512
HEIGHT = 512
NUM_INFERENCE_STEPS = 20
GUIDANCE_SCALE = 4.5
NEGATIVE_PROMPT = ""

SEED_START = 7
RETRY_SEED_OFFSET = 100

GPU = "h100"
PRICING = "spot"
JOB_TIMEOUT = "1h"
JOB_DISK = "500Gi"

MAX_IMAGES_PER_JOB = 4
MAX_RETRIES_PER_SCENE = 1

# The 2.4 experiment found GLM-5.3-Flash and Nemotron correct on all three
# reference images. MiniMax returned HTTP 404, so it is not selected as judge.
JUDGE_MODEL_NAME = "zai-org/GLM-5.3-Flash"
SPOT_RATE_USD_PER_HOUR = 2.07

DEFAULT_SCENE_IDS: tuple[int, ...] = (1, 2, 3, 5, 7)
DEFAULT_CONFIRM_GPU_RUN = False
DEFAULT_CONFIRM_JUDGE_RUN = False


def validate_scene_selection(
    scene_ids: Sequence[int],
    scenes: Mapping[int, object] = SCENES,
) -> list[int]:
    """Validate that scene_ids is a non-empty sequence of unique known integer IDs."""
    ids = list(scene_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Scene selection must be non-empty and contain no duplicates.")
    if any(type(scene_id) is not int or scene_id not in scenes for scene_id in ids):
        raise ValueError("Scene selection contains an unknown scene ID.")
    return ids


@dataclass(frozen=True)
class RunConfig:
    """Immutable run configuration for AI Creator Lab batch execution."""

    sana_model: str = SANA_MODEL
    worker_image: str = WORKER_IMAGE
    width: int = WIDTH
    height: int = HEIGHT
    num_inference_steps: int = NUM_INFERENCE_STEPS
    guidance_scale: float = GUIDANCE_SCALE
    negative_prompt: str = NEGATIVE_PROMPT
    seed_start: int = SEED_START
    retry_seed_offset: int = RETRY_SEED_OFFSET
    gpu: str = GPU
    pricing: str = PRICING
    job_timeout: str = JOB_TIMEOUT
    job_disk: str = JOB_DISK
    max_images_per_job: int = MAX_IMAGES_PER_JOB
    max_retries_per_scene: int = MAX_RETRIES_PER_SCENE
    judge_model_name: str = JUDGE_MODEL_NAME
    spot_rate_usd_per_hour: float = SPOT_RATE_USD_PER_HOUR
    scene_ids: tuple[int, ...] = DEFAULT_SCENE_IDS
    confirm_gpu_run: bool = DEFAULT_CONFIRM_GPU_RUN
    confirm_judge_run: bool = DEFAULT_CONFIRM_JUDGE_RUN

    def __post_init__(self) -> None:
        validated_scenes = validate_scene_selection(self.scene_ids)
        object.__setattr__(self, "scene_ids", tuple(validated_scenes))
        for field_name in ("width", "height", "num_inference_steps", "max_images_per_job"):
            value = getattr(self, field_name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer.")
        if type(self.max_retries_per_scene) is not int or self.max_retries_per_scene < 0:
            raise ValueError("max_retries_per_scene must be a non-negative integer.")
        for field_name in ("seed_start", "retry_seed_offset"):
            if type(getattr(self, field_name)) is not int:
                raise ValueError(f"{field_name} must be an integer.")
        for field_name in ("guidance_scale", "spot_rate_usd_per_hour"):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{field_name} must be a finite non-negative number.")

    def build_worker_request(self, items: Sequence[Mapping[str, Any]], out: str) -> dict[str, Any]:
        """Build the request.json payload consumed by job_gen_hw2.py."""
        if not items:
            raise ValueError("Worker request items must be non-empty.")
        if not isinstance(out, str) or not out.strip():
            raise ValueError("Worker output directory must be a non-empty string.")
        return {
            "kind": "images",
            "prompts": [item["prompt"] for item in items],
            "seeds": [int(item["seed"]) for item in items],
            "width": self.width,
            "height": self.height,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "negative_prompt": self.negative_prompt,
            "out": out,
        }

    def to_manifest_config(self) -> dict[str, Any]:
        """Return the serializable configuration summary for run_manifest.json."""
        return {
            "width": self.width,
            "height": self.height,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "negative_prompt": self.negative_prompt,
            "initial_seeds": f"{self.seed_start}–{self.seed_start + len(SCENES) - 1}, scene-specific",
            "retry_seed_offset": self.retry_seed_offset,
            "max_retries_per_scene": self.max_retries_per_scene,
            "spot_rate_usd_per_hour": self.spot_rate_usd_per_hour,
        }
