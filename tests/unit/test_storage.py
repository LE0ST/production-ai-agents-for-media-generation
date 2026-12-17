"""Unit tests for ai_creator_lab.storage and hw2_storage shim."""

import math
import os
import struct
import subprocess
import zlib
from pathlib import Path
from unittest.mock import patch

import hw2_storage
import pytest
from ai_creator_lab import (
    DEFAULT_S3_ENDPOINT,
    PNG_IEND_TRAILER,
    get_s3_endpoint,
    redact_error_text,
    s3,
    validate_png_file,
)
from PIL import Image


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, DEFAULT_S3_ENDPOINT),
        ({"S3_ENDPOINT_URL": "   "}, DEFAULT_S3_ENDPOINT),
        ({"S3_ENDPOINT_URL": "  https://custom-s3.example  "}, "https://custom-s3.example"),
    ],
    ids=["unset", "whitespace", "custom"],
)
def test_dynamic_endpoint_and_shim_getattr(env: dict[str, str], expected: str) -> None:
    with patch.dict(os.environ, env, clear=True):
        assert get_s3_endpoint() == expected
        assert hw2_storage.S3_ENDPOINT == expected


def test_shim_unknown_attribute_raises() -> None:
    with pytest.raises(AttributeError):
        _ = hw2_storage.DOES_NOT_EXIST


def test_redact_error_text_and_length_bounds() -> None:
    raw = (
        "fatal: s3://private-bucket/jobs/123 AKIAIOSFODNN7EXAMPLE ASIAIOSFODNN7EXAMPLE "
        "aws_access_key_id=key123 aws_secret_access_key=secret123 aws_session_token=sess123 "
        "x-amz-credential=cred123 x-amz-security-token=st123 x-amz-signature=sig999 "
        "Authorization: Bearer tok999"
    )
    redacted = redact_error_text(raw)
    for leaked in (
        "private-bucket",
        "AKIAIOSFODNN7EXAMPLE",
        "ASIAIOSFODNN7EXAMPLE",
        "key123",
        "secret123",
        "sess123",
        "cred123",
        "st123",
        "sig999",
        "tok999",
    ):
        assert leaked not in redacted
    assert "s3://<redacted>" in redacted

    assert redact_error_text("abcdef", max_length=0) == ""
    assert redact_error_text("abcdef", max_length=2) == "ab"
    assert redact_error_text("abcdef", max_length=5) == "ab..."


@pytest.mark.parametrize(
    "bad_timeout", [0, -1, True, math.inf, math.nan], ids=["zero", "neg", "bool", "inf", "nan"]
)
def test_s3_rejects_invalid_timeout(bad_timeout: float) -> None:
    with pytest.raises(ValueError):
        s3("ls", timeout=bad_timeout)


def test_s3_whitespace_endpoint_fallback_and_failures() -> None:
    with (
        patch("ai_creator_lab.storage.subprocess.run") as mock_run,
        patch.dict(os.environ, {"S3_ENDPOINT_URL": "https://env-endpoint.example"}),
    ):
        s3("ls", endpoint_url="   ")
        cmd = mock_run.call_args.args[0]
        assert cmd[-2:] == ["--endpoint-url", "https://env-endpoint.example"]
        assert mock_run.call_args.kwargs["timeout"] == 120

    with patch("ai_creator_lab.storage.subprocess.run") as mock_run:
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="aws", timeout=5)
        with pytest.raises(RuntimeError, match="timed out after 5s"):
            s3("cp", "a", "b", timeout=5)

    with patch("ai_creator_lab.storage.subprocess.run") as mock_run:
        mock_run.side_effect = subprocess.CalledProcessError(
            returncode=1,
            cmd="aws",
            stderr="access denied on s3://my-secret-bucket/key with AKIAIOSFODNN7EXAMPLE",
        )
        with pytest.raises(RuntimeError) as exc_info:
            s3("cp", "a", "b")
        assert "my-secret-bucket" not in str(exc_info.value)
        assert "AKIAIOSFODNN7EXAMPLE" not in str(exc_info.value)


def test_validate_png_file_valid(tmp_path: Path, valid_png_bytes: bytes) -> None:
    valid_path = tmp_path / "valid.png"
    valid_path.write_bytes(valid_png_bytes)
    assert valid_png_bytes.endswith(PNG_IEND_TRAILER)
    validate_png_file(valid_path, 16, 16)


def test_validate_png_file_rejects_malformed_inputs(tmp_path: Path, valid_png_bytes: bytes) -> None:
    missing_path = tmp_path / "missing.png"
    with pytest.raises(ValueError, match="Missing or empty"):
        validate_png_file(missing_path, 16, 16)

    empty_path = tmp_path / "empty.png"
    empty_path.write_bytes(b"")
    with pytest.raises(ValueError, match="Missing or empty"):
        validate_png_file(empty_path, 16, 16)

    truncated_path = tmp_path / "truncated.png"
    truncated_path.write_bytes(b"tiny")
    with pytest.raises(ValueError, match="IEND trailer"):
        validate_png_file(truncated_path, 16, 16)

    bad_trailer = tmp_path / "bad_trailer.png"
    bad_trailer.write_bytes(valid_png_bytes[:-4] + b"XXXX")
    with pytest.raises(ValueError, match="IEND trailer"):
        validate_png_file(bad_trailer, 16, 16)

    wrong_size = tmp_path / "wrong_size.png"
    Image.new("RGB", (4, 4), "blue").save(wrong_size)
    with pytest.raises(ValueError, match="Invalid PNG format or dimensions"):
        validate_png_file(wrong_size, 16, 16)

    # Valid PNG chunk CRC around corrupt zlib stream so Image.verify() passes and Image.load() fails.
    idat_pos = valid_png_bytes.index(b"IDAT")
    chunk_len = int.from_bytes(valid_png_bytes[idat_pos - 4 : idat_pos], "big")
    bad_payload = b"\x78\x9c\xff\xff\x00\x00"
    new_chunk = (
        struct.pack(">I", len(bad_payload))
        + b"IDAT"
        + bad_payload
        + struct.pack(">I", zlib.crc32(b"IDAT" + bad_payload) & 0xFFFFFFFF)
    )
    corrupt_idat = tmp_path / "corrupt_idat.png"
    corrupt_idat.write_bytes(
        valid_png_bytes[: idat_pos - 4]
        + new_chunk
        + valid_png_bytes[idat_pos + 4 + chunk_len + 4 :]
    )
    with pytest.raises((OSError, zlib.error)):
        validate_png_file(corrupt_idat, 16, 16)
