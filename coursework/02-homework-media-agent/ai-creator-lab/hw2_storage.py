"""Verified S3 download and storage helpers extracted from Module 2 Homework 2."""
import os
import subprocess

S3_ENDPOINT = os.getenv("S3_ENDPOINT_URL", "https://storage.eu-north1.nebius.cloud")


def s3(*args: str) -> None:
    """Run an `aws s3` command against Nebius Object Storage."""
    try:
        subprocess.run(
            ["aws", "s3", *args, "--endpoint-url", S3_ENDPOINT],
            check=True, capture_output=True, text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"AWS S3 command failed (exit {exc.returncode}): {exc.stderr.strip()}") from exc





def download_verified_job(bucket, job_name, items, width, height, job_dir, images_dir):
    """Download and verify a complete job before publishing local results."""
    import json
    import math
    import shutil
    import tempfile
    from pathlib import Path
    from PIL import Image

    job_dir, images_dir = Path(job_dir), Path(images_dir)
    job_dir.parent.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    if job_dir.exists():
        raise FileExistsError(f"Job output already exists: {job_dir}")
    names = [f"image-{i}.png" for i in range(len(items))] + ["metrics.json"]
    destinations = [images_dir / f"scene-{item['scene_id']:02d}-attempt-{item['attempt']:02d}.png" for item in items]
    if len(set(destinations)) != len(destinations) or any(p.exists() for p in destinations):
        raise FileExistsError("Image destination exists or is duplicated.")
    # The system temporary directory is outside the mounted output tree in WSL.
    if str(Path(tempfile.gettempdir()).resolve()).startswith('/mnt/'):
        raise RuntimeError("Set TMPDIR to a local filesystem outside /mnt before downloading.")
    created = []
    published_job = False
    with tempfile.TemporaryDirectory(prefix="ai-creator-download-") as temporary, tempfile.TemporaryDirectory(prefix=".job-stage-", dir=job_dir.parent) as staging:
        temp, stage = Path(temporary), Path(staging)
        for name in names:
            target = temp / name
            try:
                s3("cp", f"s3://{bucket}/jobs/{job_name}/{name}", str(target))
            except Exception as exc:
                raise RuntimeError(f"S3 download failed for {name}: {exc}") from exc
            if not target.is_file() or target.stat().st_size == 0:
                raise ValueError(f"Missing or empty download: {name}")
        for name in names[:-1]:
            with Image.open(temp / name) as image:
                if image.format != "PNG" or image.size != (width, height):
                    raise ValueError(f"Invalid PNG format or dimensions: {name}")
                image.verify()
        metrics = json.loads((temp / "metrics.json").read_text(encoding="utf-8"))
        if not isinstance(metrics, dict) or metrics.get("seeds") != [int(item['seed']) for item in items]:
            raise ValueError("Metrics seeds do not match the request.")
        latencies = metrics.get("latency_s")
        if not isinstance(latencies, list) or len(latencies) != len(items) or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in latencies):
            raise ValueError("Metrics latencies do not match the request.")
        if metrics.get("width") != width or metrics.get("height") != height:
            raise ValueError("Metrics dimensions do not match the request.")
        payload = stage / "payload"
        payload.mkdir()
        for name in names:
            shutil.copyfile(temp / name, payload / name)
        try:
            # Rename a validated complete directory on the destination filesystem.
            payload.rename(job_dir)
            published_job = True
            for index, destination in enumerate(destinations):
                with destination.open("xb") as output, (job_dir / f"image-{index}.png").open("rb") as source:
                    created.append(destination)
                    shutil.copyfileobj(source, output)
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            if published_job:
                shutil.rmtree(job_dir)
            raise
    return metrics
