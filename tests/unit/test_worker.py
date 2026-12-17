"""Unit tests for standalone Nebius worker job_gen_hw2.py."""

import ast
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

VALID_WORKER_REQUEST = {
    "kind": "images",
    "prompts": ["a small red fox"],
    "seeds": [7],
    "width": 512,
    "height": 512,
    "num_inference_steps": 20,
    "guidance_scale": 4.5,
    "negative_prompt": "",
    "out": "/data/jobs/test-job",
}


def test_worker_has_zero_local_package_imports(ai_creator_lab_dir: Path) -> None:
    worker_text = (ai_creator_lab_dir / "job_gen_hw2.py").read_text(encoding="utf-8")
    tree = ast.parse(worker_text)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "ai_creator_lab" not in imported
    assert "hw2_storage" not in imported
    assert worker_text.index("    diagnose_cuda(torch)") < worker_text.index(
        "    pipe = load_pipeline(spec)"
    )


@pytest.mark.parametrize(
    ("env_val", "expected"),
    [("1", True), ("true", True), ("0", False), ("FALSE", False)],
    ids=["1", "true", "0", "FALSE"],
)
def test_prefer_no_cudnn_env_parsing(worker_module, env_val: str, expected: bool) -> None:
    with patch.dict(os.environ, {worker_module.PREFER_NO_CUDNN_ENV: env_val}):
        assert worker_module.prefer_no_cudnn_from_env() is expected


def test_prefer_no_cudnn_default_and_invalid(worker_module) -> None:
    with patch.dict(os.environ, {}, clear=True):
        assert worker_module.prefer_no_cudnn_from_env() is True
    with patch.dict(os.environ, {worker_module.PREFER_NO_CUDNN_ENV: "maybe"}):
        with pytest.raises(ValueError, match="AI_CREATOR_PREFER_NO_CUDNN"):
            worker_module.prefer_no_cudnn_from_env()


@pytest.mark.parametrize(
    ("passes", "prefer_no_cudnn", "expected"),
    [
        ({True: True, False: True}, True, False),
        ({True: True, False: True}, False, True),
        ({True: True, False: False}, True, True),
        ({True: False, False: True}, False, False),
    ],
    ids=[
        "prefer_no_both_pass",
        "prefer_yes_both_pass",
        "fallback_to_cudnn",
        "fallback_to_no_cudnn",
    ],
)
def test_diagnose_cuda_policy_and_fallback(
    worker_module, make_fake_torch, passes: dict[bool, bool], prefer_no_cudnn: bool, expected: bool
) -> None:
    fake_torch = make_fake_torch(passes)
    selected = worker_module.diagnose_cuda(fake_torch, prefer_no_cudnn=prefer_no_cudnn)
    assert selected is expected
    assert fake_torch.backends.cudnn.enabled is expected


@pytest.mark.parametrize("env_value", [None, "1", "true"], ids=["unset", "1", "true"])
def test_diagnose_cuda_env_fallback_when_prefer_no_cudnn_enabled(
    worker_module, make_fake_torch, env_value: str | None
) -> None:
    """Deferred edge case #3: with prefer_no_cudnn enabled via env, fallback to cuDNN=True when cuDNN=False fails."""
    fake_torch = make_fake_torch({True: True, False: False})
    env = {} if env_value is None else {worker_module.PREFER_NO_CUDNN_ENV: env_value}
    with patch.dict(os.environ, env, clear=True):
        selected = worker_module.diagnose_cuda(fake_torch)
    assert selected is True
    assert fake_torch.backends.cudnn.enabled is True


def test_diagnose_cuda_failures(worker_module, make_fake_torch) -> None:
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        worker_module.diagnose_cuda(
            make_fake_torch({True: True, False: True}, cuda_available=False)
        )
    with pytest.raises(RuntimeError, match="with and without cuDNN"):
        worker_module.diagnose_cuda(make_fake_torch({True: False, False: False}))


def test_validate_request_valid(worker_module) -> None:
    normalized = worker_module.validate_request(VALID_WORKER_REQUEST)
    assert normalized["guidance_scale"] == 4.5


@pytest.mark.parametrize(
    "bad_request",
    [
        "not-a-dict",
        {**VALID_WORKER_REQUEST, "kind": "videos"},
        {**VALID_WORKER_REQUEST, "prompts": []},
        {**VALID_WORKER_REQUEST, "prompts": ["ok", 123]},
        {**VALID_WORKER_REQUEST, "prompts": ["   "]},
        {**VALID_WORKER_REQUEST, "seeds": [True]},
        {**VALID_WORKER_REQUEST, "seeds": [7, 8]},
        {**VALID_WORKER_REQUEST, "width": True},
        {**VALID_WORKER_REQUEST, "height": 0},
        {**VALID_WORKER_REQUEST, "num_inference_steps": -5},
        {**VALID_WORKER_REQUEST, "guidance_scale": -0.1},
        {**VALID_WORKER_REQUEST, "guidance_scale": float("nan")},
        {**VALID_WORKER_REQUEST, "guidance_scale": float("inf")},
        {**VALID_WORKER_REQUEST, "negative_prompt": 123},
        {**VALID_WORKER_REQUEST, "out": " "},
    ],
    ids=[
        "non_dict",
        "bad_kind",
        "empty_prompts",
        "non_str_prompt",
        "blank_prompt",
        "bool_seed",
        "seed_length_mismatch",
        "bool_width",
        "zero_height",
        "negative_steps",
        "negative_guidance",
        "nan_guidance",
        "inf_guidance",
        "non_str_negative_prompt",
        "blank_out",
    ],
)
def test_validate_request_rejects_invalid(worker_module, bad_request: object) -> None:
    with pytest.raises(ValueError):
        worker_module.validate_request(bad_request)


def test_worker_main_writes_validated_metrics_and_rejects_bad_latencies(
    worker_module, tmp_path: Path
) -> None:
    out_dir = tmp_path / "job_out"
    req_path = tmp_path / "request.json"
    req_path.write_text(
        json.dumps(
            {
                **VALID_WORKER_REQUEST,
                "prompts": ["fox 1", "fox 2"],
                "seeds": [7, 8],
                "out": str(out_dir),
            }
        ),
        encoding="utf-8",
    )

    with patch.object(worker_module, "make_images", return_value=(4.25, [1.2, 1.3])):
        worker_module.main(str(req_path))

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["seeds"] == [7, 8]
    assert metrics["load_s"] == 4.25
    assert metrics["latency_s"] == [1.2, 1.3]
    assert metrics["total_generation_s"] == 2.5

    with patch.object(worker_module, "make_images", return_value=(float("nan"), [1.0, 1.0])):
        with pytest.raises(ValueError, match="load_s"):
            worker_module.main(str(req_path))

    with patch.object(worker_module, "make_images", return_value=(1.0, [1.0])):
        with pytest.raises(ValueError, match="latency_s"):
            worker_module.main(str(req_path))
