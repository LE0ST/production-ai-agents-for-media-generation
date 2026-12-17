"""Hardened S3 download, PNG verification, and atomic publishing helpers."""

import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_S3_ENDPOINT = "https://storage.eu-north1.nebius.cloud"
DEFAULT_S3_TIMEOUT_SECONDS = 120
PNG_IEND_TRAILER = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"

_SENSITIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"s3://[^/\s'\"]+", re.IGNORECASE), "s3://<redacted>"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "<redacted-key-id>"),
    (
        re.compile(
            r"(?i)\b(aws_access_key_id|aws_secret_access_key|aws_session_token|x-amz-signature|"
            r"x-amz-credential|x-amz-security-token)\s*[:=]\s*([^\s,'\";]+)"
        ),
        r"\1=<redacted>",
    ),
    (re.compile(r"(?i)(authorization\s*:\s*bearer\s+)([^\s,'\";]+)"), r"\1<redacted>"),
)


def get_s3_endpoint() -> str:
    """Resolve the S3 endpoint URL dynamically from the environment."""
    endpoint = os.getenv("S3_ENDPOINT_URL", DEFAULT_S3_ENDPOINT).strip()
    return endpoint or DEFAULT_S3_ENDPOINT


def redact_error_text(text: str, max_length: int = 500) -> str:
    """Redact bucket names and credential-like tokens before surfacing CLI errors."""
    if max_length <= 0:
        return ""
    cleaned = text.strip()
    for pattern, replacement in _SENSITIVE_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    if len(cleaned) > max_length:
        if max_length <= 3:
            return cleaned[:max_length]
        return cleaned[: max_length - 3] + "..."
    return cleaned


def s3(
    *args: str,
    timeout: float = DEFAULT_S3_TIMEOUT_SECONDS,
    endpoint_url: str | None = None,
) -> None:
    """Run an `aws s3` command against Nebius Object Storage with timeout and redaction."""
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, int | float)
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("S3 timeout must be a positive finite number.")

    endpoint = endpoint_url.strip() if endpoint_url is not None else ""
    if not endpoint:
        endpoint = get_s3_endpoint()
    try:
        subprocess.run(
            ["aws", "s3", *args, "--endpoint-url", endpoint],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"AWS S3 command timed out after {timeout}s.") from exc
    except subprocess.CalledProcessError as exc:
        stderr = redact_error_text(exc.stderr or "")
        detail = f": {stderr}" if stderr else ""
        raise RuntimeError(f"AWS S3 command failed (exit {exc.returncode}){detail}") from exc


def validate_png_file(path: Path, width: int, height: int) -> None:
    """Verify non-empty file, PNG IEND trailer, header dimensions, and full pixel decode."""
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty PNG file: {path.name}")

    with path.open("rb") as handle:
        size = path.stat().st_size
        if size < len(PNG_IEND_TRAILER):
            raise ValueError(f"Truncated PNG missing IEND trailer: {path.name}")
        handle.seek(-len(PNG_IEND_TRAILER), os.SEEK_END)
        if handle.read(len(PNG_IEND_TRAILER)) != PNG_IEND_TRAILER:
            raise ValueError(f"Truncated PNG missing IEND trailer: {path.name}")

    with Image.open(path) as image:
        if image.format != "PNG" or image.size != (width, height):
            raise ValueError(f"Invalid PNG format or dimensions: {path.name}")
        image.verify()

    with Image.open(path) as decoded:
        decoded.load()


def download_verified_job(
    bucket: str,
    job_name: str,
    items: Sequence[Mapping[str, Any]],
    width: int,
    height: int,
    job_dir: str | Path,
    images_dir: str | Path,
    *,
    s3_fn: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Download, verify, and atomically publish a completed GPU job's outputs."""
    if not isinstance(bucket, str) or not bucket.strip():
        raise ValueError("Bucket name must be a non-empty string.")
    if not isinstance(job_name, str) or not job_name.strip():
        raise ValueError("Job name must be a non-empty string.")
    if not items:
        raise ValueError("Items list must be non-empty.")
    if type(width) is not int or width <= 0 or type(height) is not int or height <= 0:
        raise ValueError("Width and height must be positive integers.")

    job_dir_path = Path(job_dir)
    images_dir_path = Path(images_dir)
    job_dir_path.parent.mkdir(parents=True, exist_ok=True)
    images_dir_path.mkdir(parents=True, exist_ok=True)
    if job_dir_path.exists():
        raise FileExistsError(f"Job output already exists: {job_dir_path}")

    names = [f"image-{i}.png" for i in range(len(items))] + ["metrics.json"]
    destinations = [
        images_dir_path
        / f"scene-{int(item['scene_id']):02d}-attempt-{int(item['attempt']):02d}.png"
        for item in items
    ]
    if len(set(destinations)) != len(destinations) or any(path.exists() for path in destinations):
        raise FileExistsError("Image destination exists or is duplicated.")

    # The system temporary directory must live outside the mounted Windows/WSL tree.
    if Path(tempfile.gettempdir()).resolve().as_posix().startswith("/mnt/"):
        raise RuntimeError("Set TMPDIR to a local filesystem outside /mnt before downloading.")

    runner = s3 if s3_fn is None else s3_fn
    created: list[Path] = []
    published_job = False

    with (
        tempfile.TemporaryDirectory(prefix="ai-creator-download-") as temporary,
        tempfile.TemporaryDirectory(prefix=".job-stage-", dir=job_dir_path.parent) as staging,
    ):
        temp = Path(temporary)
        stage = Path(staging)

        for name in names:
            target = temp / name
            try:
                runner("cp", f"s3://{bucket}/jobs/{job_name}/{name}", str(target))
            except Exception as exc:
                raise RuntimeError(
                    f"S3 download failed for {name}: {redact_error_text(str(exc))}"
                ) from exc
            if not target.is_file() or target.stat().st_size == 0:
                raise ValueError(f"Missing or empty download: {name}")

        for name in names[:-1]:
            validate_png_file(temp / name, width, height)

        metrics = json.loads((temp / "metrics.json").read_text(encoding="utf-8"))
        if not isinstance(metrics, dict) or metrics.get("seeds") != [
            int(item["seed"]) for item in items
        ]:
            raise ValueError("Metrics seeds do not match the request.")

        latencies = metrics.get("latency_s")
        if (
            not isinstance(latencies, list)
            or len(latencies) != len(items)
            or any(
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or value < 0
                for value in latencies
            )
        ):
            raise ValueError("Metrics latencies do not match the request.")

        if metrics.get("width") != width or metrics.get("height") != height:
            raise ValueError("Metrics dimensions do not match the request.")

        payload = stage / "payload"
        payload.mkdir()
        for name in names:
            shutil.copyfile(temp / name, payload / name)

        try:
            # Rename a validated directory atomically on the destination filesystem.
            payload.rename(job_dir_path)
            published_job = True
            for index, destination in enumerate(destinations):
                with (
                    (job_dir_path / f"image-{index}.png").open("rb") as source,
                    destination.open("xb") as output,
                ):
                    created.append(destination)
                    shutil.copyfileobj(source, output)
        except Exception:
            for path in created:
                try:
                    path.unlink(missing_ok=True)
                except OSError as cleanup_exc:
                    logger.warning(
                        "Failed to remove partial file %s during rollback: %s", path, cleanup_exc
                    )
            if published_job:
                try:
                    shutil.rmtree(job_dir_path)
                except OSError as cleanup_exc:
                    logger.warning(
                        "Failed to remove staged directory %s during rollback: %s",
                        job_dir_path,
                        cleanup_exc,
                    )
            raise

    return metrics
