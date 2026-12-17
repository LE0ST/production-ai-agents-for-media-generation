"""Integration tests for atomic S3 job download, validation, collisions, and rollback."""

import json
import logging
import shutil
import struct
import zlib
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from unittest.mock import patch

import hw2_storage
import pytest
from ai_creator_lab import PNG_IEND_TRAILER, download_verified_job
from PIL import Image

BASE_METRICS = {"width": 16, "height": 16, "seeds": [7], "latency_s": [1.0]}
DEFAULT_ITEMS = [{"seed": 7, "scene_id": 4, "attempt": 1}]


def _corrupt_idat_with_valid_crc(good_png: bytes) -> bytes:
    idat_pos = good_png.index(b"IDAT")
    chunk_len = int.from_bytes(good_png[idat_pos - 4 : idat_pos], "big")
    bad_payload = b"\x78\x9c\xff\xff\x00\x00"
    new_chunk = (
        struct.pack(">I", len(bad_payload))
        + b"IDAT"
        + bad_payload
        + struct.pack(">I", zlib.crc32(b"IDAT" + bad_payload) & 0xFFFFFFFF)
    )
    corrupted = good_png[: idat_pos - 4] + new_chunk + good_png[idat_pos + 4 + chunk_len + 4 :]
    assert corrupted.endswith(PNG_IEND_TRAILER)
    return corrupted


def _write_metrics(fixture: Path, **overrides: object) -> None:
    (fixture / "metrics.json").write_text(
        json.dumps({**BASE_METRICS, **overrides}), encoding="utf-8"
    )


PNG_FAILURE_CASES: dict[str, tuple[Callable[[Path], None], type[Exception] | tuple]] = {
    "empty_png": (lambda f: (f / "image-0.png").write_bytes(b""), ValueError),
    "corrupt_header": (
        lambda f: (f / "image-0.png").write_bytes(b"bad"),
        (ValueError, OSError, SyntaxError),
    ),
    "missing_trailer": (
        lambda f: (f / "image-0.png").write_bytes((f / "image-0.png").read_bytes()[:-4] + b"XXXX"),
        ValueError,
    ),
    "corrupt_idat": (
        lambda f: (f / "image-0.png").write_bytes(
            _corrupt_idat_with_valid_crc((f / "image-0.png").read_bytes())
        ),
        (OSError, ValueError, zlib.error),
    ),
    "wrong_dimensions": (lambda f: Image.new("RGB", (2, 2)).save(f / "image-0.png"), ValueError),
    "bad_json": (
        lambda f: (f / "metrics.json").write_text("{", encoding="utf-8"),
        json.JSONDecodeError,
    ),
    "empty_latencies": (lambda f: _write_metrics(f, latency_s=[]), ValueError),
    "bool_latency": (lambda f: _write_metrics(f, latency_s=[True]), ValueError),
    "negative_latency": (lambda f: _write_metrics(f, latency_s=[-0.5]), ValueError),
    "nan_latency": (lambda f: _write_metrics(f, latency_s=[float("nan")]), ValueError),
    "mismatched_seeds": (lambda f: _write_metrics(f, seeds=[999]), ValueError),
    "mismatched_width": (lambda f: _write_metrics(f, width=32), ValueError),
}


@pytest.mark.parametrize("use_shim", [False, True], ids=["package", "hw2_storage_shim"])
def test_download_verified_job_success(
    tmp_path: Path, job_fixture_dir: Path, use_shim: bool
) -> None:
    out = tmp_path / "jobs" / "job"
    images = tmp_path / "images"

    def fake_s3(*args) -> None:
        shutil.copyfile(job_fixture_dir / Path(args[-1]).name, args[-1])

    if use_shim:
        with patch.object(hw2_storage, "s3", side_effect=fake_s3):
            result = hw2_storage.download_verified_job(
                "bucket", "job", DEFAULT_ITEMS, 16, 16, out, images
            )
    else:
        result = download_verified_job(
            "bucket", "job", DEFAULT_ITEMS, 16, 16, out, images, s3_fn=fake_s3
        )

    assert result["seeds"] == [7]
    assert (out / "image-0.png").is_file()
    assert (out / "metrics.json").is_file()
    assert (images / "scene-04-attempt-01.png").is_file()


@pytest.mark.parametrize("case_name", list(PNG_FAILURE_CASES))
def test_download_verified_job_rejects_corrupt_payloads(
    tmp_path: Path, job_fixture_dir: Path, case_name: str
) -> None:
    mutate, expected_exc = PNG_FAILURE_CASES[case_name]
    mutate(job_fixture_dir)

    out = tmp_path / "jobs" / "job"
    images = tmp_path / "images"

    def fake_s3(*args) -> None:
        shutil.copyfile(job_fixture_dir / Path(args[-1]).name, args[-1])

    with pytest.raises(expected_exc):
        download_verified_job("bucket", "job", DEFAULT_ITEMS, 16, 16, out, images, s3_fn=fake_s3)

    assert not out.exists()
    assert not any(images.glob("*.png"))
    assert not any((tmp_path / "jobs").glob(".job-stage-*"))


@pytest.mark.parametrize("use_shim", [False, True], ids=["package", "hw2_storage_shim"])
def test_download_verified_job_s3_missing_and_network_errors_clean_staging(
    tmp_path: Path, job_fixture_dir: Path, use_shim: bool
) -> None:
    out = tmp_path / "jobs" / "job"
    images = tmp_path / "images"

    def missing_s3(*args) -> None:
        name = Path(args[-1]).name
        if not name.endswith(".png"):
            shutil.copyfile(job_fixture_dir / name, args[-1])

    def failing_s3(*args) -> None:
        name = Path(args[-1]).name
        if name == "metrics.json":
            raise RuntimeError("network mock")
        shutil.copyfile(job_fixture_dir / name, args[-1])

    for runner, expected_exc in ((missing_s3, ValueError), (failing_s3, RuntimeError)):
        with pytest.raises(expected_exc):
            if use_shim:
                with patch.object(hw2_storage, "s3", side_effect=runner):
                    hw2_storage.download_verified_job(
                        "bucket", "job", DEFAULT_ITEMS, 16, 16, out, images
                    )
            else:
                download_verified_job(
                    "bucket", "job", DEFAULT_ITEMS, 16, 16, out, images, s3_fn=runner
                )
        assert not out.exists()
        assert not any(images.glob("*.png"))
        assert not any((tmp_path / "jobs").glob(".job-stage-*"))


@pytest.mark.parametrize("use_shim", [False, True], ids=["package", "hw2_storage_shim"])
def test_download_verified_job_publish_failure_triggers_rollback(
    tmp_path: Path, job_fixture_dir: Path, use_shim: bool
) -> None:
    out = tmp_path / "jobs" / "job"
    images = tmp_path / "images"

    def fake_s3(*args) -> None:
        shutil.copyfile(job_fixture_dir / Path(args[-1]).name, args[-1])

    with (
        patch("shutil.copyfileobj", side_effect=OSError("publish failure")),
        pytest.raises(OSError, match="publish failure"),
    ):
        if use_shim:
            with patch.object(hw2_storage, "s3", side_effect=fake_s3):
                hw2_storage.download_verified_job(
                    "bucket", "job", DEFAULT_ITEMS, 16, 16, out, images
                )
        else:
            download_verified_job(
                "bucket", "job", DEFAULT_ITEMS, 16, 16, out, images, s3_fn=fake_s3
            )

    assert not out.exists()
    assert not any(images.glob("*.png"))
    assert not any((tmp_path / "jobs").glob(".job-stage-*"))


def test_download_verified_job_rollback_does_not_mask_root_error(
    tmp_path: Path, job_fixture_dir: Path, caplog
) -> None:
    out = tmp_path / "jobs" / "job"
    images = tmp_path / "images"
    real_rmtree = shutil.rmtree

    def flaky_rmtree(target, *args, **kwargs):
        if Path(target) == out:
            raise PermissionError("locked file")
        return real_rmtree(target, *args, **kwargs)

    def fake_s3(*args) -> None:
        shutil.copyfile(job_fixture_dir / Path(args[-1]).name, args[-1])

    with (
        caplog.at_level(logging.WARNING, logger="ai_creator_lab.storage"),
        patch("shutil.copyfileobj", side_effect=OSError("publish failure")),
        patch("ai_creator_lab.storage.Path.unlink", side_effect=OSError("unlink denied")),
        patch("ai_creator_lab.storage.shutil.rmtree", side_effect=flaky_rmtree),
        pytest.raises(OSError, match="publish failure"),
    ):
        download_verified_job("bucket", "job", DEFAULT_ITEMS, 16, 16, out, images, s3_fn=fake_s3)

    warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("locked file" in r.getMessage() for r in warning_records)
    assert any("unlink denied" in r.getMessage() for r in warning_records)


def test_download_verified_job_collisions_preserve_existing(
    tmp_path: Path, job_fixture_dir: Path
) -> None:
    def fake_s3(*args) -> None:
        shutil.copyfile(job_fixture_dir / Path(args[-1]).name, args[-1])

    existing_job = tmp_path / "jobs_exists" / "job"
    existing_job.mkdir(parents=True)
    with pytest.raises(FileExistsError, match="Job output already exists"):
        download_verified_job(
            "bucket",
            "job",
            DEFAULT_ITEMS,
            16,
            16,
            existing_job,
            tmp_path / "images_1",
            s3_fn=fake_s3,
        )

    images_dest = tmp_path / "images_2"
    images_dest.mkdir()
    existing_png = images_dest / "scene-04-attempt-01.png"
    existing_png.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="Image destination exists"):
        download_verified_job(
            "bucket",
            "job",
            DEFAULT_ITEMS,
            16,
            16,
            tmp_path / "jobs_2" / "job",
            images_dest,
            s3_fn=fake_s3,
        )
    assert existing_png.read_bytes() == b"existing"

    with pytest.raises(FileExistsError, match="duplicated"):
        download_verified_job(
            "bucket",
            "job",
            [{"seed": 7, "scene_id": 4, "attempt": 1}, {"seed": 8, "scene_id": 4, "attempt": 1}],
            16,
            16,
            tmp_path / "jobs_3" / "job",
            tmp_path / "images_3",
            s3_fn=fake_s3,
        )


def test_download_verified_job_wsl_guard(tmp_path: Path, job_fixture_dir: Path) -> None:
    with (
        patch("ai_creator_lab.storage.tempfile.gettempdir", return_value="/mnt/c/temp"),
        patch("ai_creator_lab.storage.Path.resolve", return_value=PurePosixPath("/mnt/c/temp")),
        pytest.raises(RuntimeError, match="/mnt"),
    ):
        download_verified_job(
            "bucket",
            "job",
            DEFAULT_ITEMS,
            16,
            16,
            tmp_path / "jobs_wsl" / "job",
            tmp_path / "images_wsl",
            s3_fn=lambda *a: None,
        )


@pytest.mark.parametrize(
    "bad_args",
    [
        ("", "job", DEFAULT_ITEMS, 16, 16),
        ("bucket", "  ", DEFAULT_ITEMS, 16, 16),
        ("bucket", "job", [], 16, 16),
        ("bucket", "job", DEFAULT_ITEMS, True, 16),
    ],
    ids=["empty_bucket", "blank_job", "empty_items", "bool_width"],
)
def test_download_verified_job_rejects_invalid_arguments(tmp_path: Path, bad_args: tuple) -> None:
    with pytest.raises(ValueError):
        download_verified_job(
            *bad_args, tmp_path / "bad_j" / "job", tmp_path / "bad_i", s3_fn=lambda *a: None
        )
