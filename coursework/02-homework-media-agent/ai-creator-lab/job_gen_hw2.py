"""AI Creator Lab Homework 2 worker.

Injected into the Module 1 Nebius worker image at /job/job_gen.py.
The image already contains /app/common.py and /app/models.py.
This script must remain standalone with zero local package imports.
"""

import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, "/app")

DEFAULT_PREFER_NO_CUDNN = True
PREFER_NO_CUDNN_ENV = "AI_CREATOR_PREFER_NO_CUDNN"


def now() -> str:
    return datetime.now(UTC).isoformat()


def log(message: str) -> None:
    print(f"{now()} {message}", flush=True)


def prefer_no_cudnn_from_env() -> bool:
    """Resolve the explicit cuDNN workaround preference from environment config."""
    raw = os.environ.get(PREFER_NO_CUDNN_ENV)
    if raw is None:
        return DEFAULT_PREFER_NO_CUDNN
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid {PREFER_NO_CUDNN_ENV} value: {raw!r}")


def validate_request(request: object) -> dict:
    """Validate and normalize the worker request payload before GPU execution."""
    if not isinstance(request, dict):
        raise ValueError("Worker request must be a JSON object.")
    if request.get("kind") != "images":
        raise ValueError(f"Unknown job kind: {request.get('kind')}")

    prompts = request.get("prompts")
    seeds = request.get("seeds")
    if (
        not isinstance(prompts, list)
        or not prompts
        or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts)
    ):
        raise ValueError("prompts must be a non-empty list of non-empty strings.")
    if (
        not isinstance(seeds, list)
        or len(seeds) != len(prompts)
        or any(type(seed) is not int for seed in seeds)
    ):
        raise ValueError("prompts and integer seeds must have the same non-zero length.")

    width = request.get("width")
    height = request.get("height")
    steps = request.get("num_inference_steps")
    for name, value in (("width", width), ("height", height), ("num_inference_steps", steps)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    guidance_scale = request.get("guidance_scale")
    if (
        isinstance(guidance_scale, bool)
        or not isinstance(guidance_scale, int | float)
        or not math.isfinite(guidance_scale)
        or guidance_scale < 0
    ):
        raise ValueError("guidance_scale must be a finite non-negative number.")

    negative_prompt = request.get("negative_prompt", "")
    if not isinstance(negative_prompt, str):
        raise ValueError("negative_prompt must be a string.")

    out = request.get("out")
    if not isinstance(out, str) or not out.strip():
        raise ValueError("out must be a non-empty string.")

    return {
        "kind": "images",
        "prompts": prompts,
        "seeds": seeds,
        "width": width,
        "height": height,
        "num_inference_steps": steps,
        "guidance_scale": float(guidance_scale),
        "negative_prompt": negative_prompt,
        "out": out,
    }


def diagnose_cuda(torch, *, prefer_no_cudnn: bool | None = None) -> bool:
    """Select a backend only after its CUDA convolution self-test passes."""
    if prefer_no_cudnn is None:
        prefer_no_cudnn = prefer_no_cudnn_from_env()

    log(f"PyTorch version: {torch.__version__}")
    log(f"CUDA runtime: {torch.version.cuda}")
    log(f"cuDNN version: {torch.backends.cudnn.version()}")
    log(f"LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH', '<unset>')}")
    log(f"cuDNN policy: prefer_no_cudnn={prefer_no_cudnn}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to load Sana.")
    log(f"GPU: {torch.cuda.get_device_name(0)}")

    results: dict[bool, bool] = {}
    for enabled in (True, False):
        torch.backends.cudnn.enabled = enabled
        try:
            x = torch.randn((1, 64, 64, 64), device="cuda", dtype=torch.float32)
            conv = torch.nn.Conv2d(64, 64, kernel_size=3, padding=1).to("cuda")
            with torch.inference_mode():
                y = conv(x)
            torch.cuda.synchronize()
            log(f"Conv2d test (cuDNN={enabled}): PASS, shape={tuple(y.shape)}")
            results[enabled] = True
        except Exception as exc:
            log(f"Conv2d test (cuDNN={enabled}): FAIL: {type(exc).__name__}: {exc}")
            results[enabled] = False
        finally:
            torch.cuda.empty_cache()

    preference_order = (False, True) if prefer_no_cudnn else (True, False)
    for candidate in preference_order:
        if results[candidate]:
            selected = candidate
            break
    else:
        raise RuntimeError("CUDA Conv2d failed with and without cuDNN; refusing to load Sana.")

    torch.backends.cudnn.enabled = selected
    log(f"Selected cuDNN={selected} (prefer_no_cudnn={prefer_no_cudnn}) before loading Sana.")
    return selected


def make_images(
    prompts: list[str],
    out: Path,
    width: int,
    height: int,
    seeds: list[int],
    num_inference_steps: int,
    guidance_scale: float,
    negative_prompt: str,
) -> tuple[float, list[float]]:
    import torch

    diagnose_cuda(torch)

    from common import load_pipeline
    from models import SANA

    spec = SANA.with_overrides(
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        negative_prompt=negative_prompt,
    )

    started = time.monotonic()
    pipe = load_pipeline(spec)
    load_s = time.monotonic() - started
    log(f"Sana loaded in {load_s:.1f}s")

    def log_vae_conv_input(module, inputs):
        tensor = inputs[0]
        log(
            f"VAE conv_out input: "
            f"shape={tuple(tensor.shape)}, "
            f"dtype={tensor.dtype}, "
            f"device={tensor.device}, "
            f"weight_dtype={module.weight.dtype}"
        )

    pipe.vae.decoder.conv_out.register_forward_pre_hook(log_vae_conv_input)

    latencies: list[float] = []
    for i, prompt in enumerate(prompts):
        started = time.monotonic()
        generator = torch.Generator(device="cuda").manual_seed(int(seeds[i]))
        image = pipe(
            prompt=prompt,
            **spec.params,
            generator=generator,
        ).images[0]
        latency = time.monotonic() - started
        latencies.append(latency)

        image.save(out / f"image-{i}.png")
        log(f"image-{i}.png seed={seeds[i]} in {latency:.1f}s")

    return load_s, latencies


def main(request_path: str) -> None:
    raw_request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    validated = validate_request(raw_request)

    out = Path(validated["out"])
    out.mkdir(parents=True, exist_ok=True)

    started_at = now()
    prompts = validated["prompts"]
    log(f"Generating {len(prompts)} AI Creator Lab image(s)")
    load_s, latency_s = make_images(
        prompts=prompts,
        out=out,
        width=validated["width"],
        height=validated["height"],
        seeds=validated["seeds"],
        num_inference_steps=validated["num_inference_steps"],
        guidance_scale=validated["guidance_scale"],
        negative_prompt=validated["negative_prompt"],
    )

    if not math.isfinite(load_s) or load_s < 0:
        raise ValueError(f"Invalid load_s metric: {load_s}")
    if len(latency_s) != len(prompts) or any(not math.isfinite(v) or v < 0 for v in latency_s):
        raise ValueError("Invalid latency_s metrics returned by make_images.")

    metrics = {
        "kind": "images",
        "started_at": started_at,
        "finished_at": now(),
        "model": "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
        "width": validated["width"],
        "height": validated["height"],
        "num_inference_steps": validated["num_inference_steps"],
        "guidance_scale": validated["guidance_scale"],
        "negative_prompt": validated["negative_prompt"],
        "seeds": validated["seeds"],
        "load_s": round(load_s, 3),
        "latency_s": [round(value, 3) for value in latency_s],
        "total_generation_s": round(sum(latency_s), 3),
    }
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    log(f"Completed: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
