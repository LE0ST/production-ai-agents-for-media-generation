"""Unit tests for ai_creator_lab.config."""

import math

import pytest
from ai_creator_lab import (
    DEFAULT_CONFIRM_GPU_RUN,
    DEFAULT_CONFIRM_JUDGE_RUN,
    DEFAULT_SCENE_IDS,
    SPOT_RATE_USD_PER_HOUR,
    RunConfig,
    validate_scene_selection,
)


def test_run_config_defaults_and_list_coercion() -> None:
    cfg = RunConfig(scene_ids=[1, 2, 3])  # type: ignore[arg-type]
    assert isinstance(cfg.scene_ids, tuple)
    assert cfg.scene_ids == (1, 2, 3)

    default_cfg = RunConfig()
    assert default_cfg.scene_ids == DEFAULT_SCENE_IDS == (1, 2, 3, 5, 7)
    assert default_cfg.confirm_gpu_run is DEFAULT_CONFIRM_GPU_RUN is False
    assert default_cfg.confirm_judge_run is DEFAULT_CONFIRM_JUDGE_RUN is False
    assert default_cfg.spot_rate_usd_per_hour == SPOT_RATE_USD_PER_HOUR == 2.07


def test_build_worker_request_and_manifest_config() -> None:
    cfg = RunConfig(spot_rate_usd_per_hour=2.5)
    payload = cfg.build_worker_request(
        [{"prompt": "a red fox", "seed": 7}, {"prompt": "another", "seed": 8}],
        out="/data/jobs/job-01",
    )
    assert payload == {
        "kind": "images",
        "prompts": ["a red fox", "another"],
        "seeds": [7, 8],
        "width": 512,
        "height": 512,
        "num_inference_steps": 20,
        "guidance_scale": 4.5,
        "negative_prompt": "",
        "out": "/data/jobs/job-01",
    }

    manifest_cfg = cfg.to_manifest_config()
    assert manifest_cfg["spot_rate_usd_per_hour"] == 2.5
    assert manifest_cfg["retry_seed_offset"] == 100
    assert manifest_cfg["max_retries_per_scene"] == 1


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"width": 0},
        {"width": -512},
        {"height": True},
        {"num_inference_steps": 0},
        {"max_images_per_job": 0},
        {"max_retries_per_scene": -1},
        {"max_retries_per_scene": True},
        {"seed_start": True},
        {"retry_seed_offset": True},
        {"guidance_scale": -0.5},
        {"guidance_scale": True},
        {"guidance_scale": math.nan},
        {"spot_rate_usd_per_hour": -1.0},
        {"spot_rate_usd_per_hour": math.inf},
        {"scene_ids": ()},
        {"scene_ids": (1, 1)},
        {"scene_ids": (99,)},
    ],
)
def test_run_config_rejects_invalid_fields(bad_kwargs: dict) -> None:
    with pytest.raises(ValueError):
        RunConfig(**bad_kwargs)


def test_build_worker_request_rejects_empty_inputs() -> None:
    cfg = RunConfig()
    with pytest.raises(ValueError):
        cfg.build_worker_request([], out="/data/jobs/x")
    with pytest.raises(ValueError):
        cfg.build_worker_request([{"prompt": "p", "seed": 7}], out="   ")


@pytest.mark.parametrize("bad_selection", [[], [1, 1], [0], [11], [True], ["1"]])
def test_validate_scene_selection_rejects_invalid(bad_selection: list) -> None:
    with pytest.raises(ValueError):
        validate_scene_selection(bad_selection)


def test_validate_scene_selection_accepts_full_range() -> None:
    assert validate_scene_selection(range(1, 11)) == list(range(1, 11))
