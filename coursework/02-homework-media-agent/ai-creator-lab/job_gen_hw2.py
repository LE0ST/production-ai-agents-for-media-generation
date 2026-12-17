"""AI Creator Lab Homework 2 worker.

Injected into the Module 1 Nebius worker image at /job/job_gen.py.
The image already contains /app/common.py and /app/models.py.
"""
import json
import sys
import os
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/app")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    print(f"{now()} {message}", flush=True)


def diagnose_cuda(torch) -> bool:
    """Select a backend only after its CUDA convolution has passed."""
    log(f"PyTorch version: {torch.__version__}")
    log(f"CUDA runtime: {torch.version.cuda}")
    log(f"cuDNN version: {torch.backends.cudnn.version()}")
    log(f"LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH', '<unset>')}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to load Sana.")
    log(f"GPU: {torch.cuda.get_device_name(0)}")
    results = {}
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
    if results[False]:
        selected = False
    elif results[True]:
        selected = True
    else:
        raise RuntimeError("CUDA Conv2d failed with and without cuDNN; refusing to load Sana.")
    torch.backends.cudnn.enabled = selected
    log(f"Selected cuDNN={selected} before loading Sana.")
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

    pipe.vae.decoder.conv_out.register_forward_pre_hook(
        log_vae_conv_input
    )


    latencies = []

    for i, prompt in enumerate(prompts):
        started = time.monotonic()

        generator = torch.Generator(
            device="cuda"
        ).manual_seed(int(seeds[i]))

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
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    if request.get("kind") != "images":
        raise ValueError(f"Unknown job kind: {request.get('kind')}")

    prompts = request["prompts"]
    seeds = request["seeds"]
    if not prompts or len(prompts) != len(seeds):
        raise ValueError("prompts and seeds must have the same non-zero length")

    out = Path(request["out"])
    out.mkdir(parents=True, exist_ok=True)

    started_at = now()
    log(f"Generating {len(prompts)} AI Creator Lab image(s)")
    load_s, latency_s = make_images(
        prompts=prompts,
        out=out,
        width=int(request["width"]),
        height=int(request["height"]),
        seeds=[int(seed) for seed in seeds],
        num_inference_steps=int(request["num_inference_steps"]),
        guidance_scale=float(request["guidance_scale"]),
        negative_prompt=str(request.get("negative_prompt", "")),
    )

    metrics = {
        "kind": "images",
        "started_at": started_at,
        "finished_at": now(),
        "model": "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
        "width": int(request["width"]),
        "height": int(request["height"]),
        "num_inference_steps": int(request["num_inference_steps"]),
        "guidance_scale": float(request["guidance_scale"]),
        "negative_prompt": str(request.get("negative_prompt", "")),
        "seeds": [int(seed) for seed in seeds],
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
