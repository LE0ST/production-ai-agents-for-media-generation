"""Backward-compatible storage shim delegating to `ai_creator_lab.storage`."""

from ai_creator_lab.storage import (
    DEFAULT_S3_ENDPOINT,
    DEFAULT_S3_TIMEOUT_SECONDS,
    PNG_IEND_TRAILER,
    get_s3_endpoint,
    redact_error_text,
    s3,
    validate_png_file,
)
from ai_creator_lab.storage import (
    download_verified_job as _download_verified_job,
)

__all__ = [
    "DEFAULT_S3_ENDPOINT",
    "DEFAULT_S3_TIMEOUT_SECONDS",
    "PNG_IEND_TRAILER",
    "download_verified_job",
    "get_s3_endpoint",
    "redact_error_text",
    "s3",
    "validate_png_file",
]


def download_verified_job(*args, s3_fn=None, **kwargs):
    """Download and verify a complete job via `ai_creator_lab.storage`."""
    runner = s3 if s3_fn is None else s3_fn
    return _download_verified_job(*args, s3_fn=runner, **kwargs)


def __getattr__(name: str):
    if name == "S3_ENDPOINT":
        return get_s3_endpoint()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
