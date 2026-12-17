"""Shared pytest configuration and offline fixtures for AI Creator Lab."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
AI_CREATOR_LAB_DIR = REPO_ROOT / "coursework" / "02-homework-media-agent" / "ai-creator-lab"
if str(AI_CREATOR_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(AI_CREATOR_LAB_DIR))

import job_gen_hw2  # noqa: E402
from ai_creator_lab import Review, StoryboardChecks  # noqa: E402


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository root path."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def ai_creator_lab_dir() -> Path:
    """Return the AI Creator Lab workspace directory."""
    return AI_CREATOR_LAB_DIR


@pytest.fixture(scope="session")
def notebook_path(ai_creator_lab_dir: Path) -> Path:
    """Return the HW2 AI Creator Lab notebook path."""
    return ai_creator_lab_dir / "hw2-ai-creator-lab.ipynb"


@pytest.fixture(scope="session")
def notebook_data(notebook_path: Path) -> dict:
    """Load the HW2 notebook JSON payload once per session."""
    return json.loads(notebook_path.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def worker_module():
    """Return the standalone Nebius GPU worker module cleanly."""
    return job_gen_hw2


@pytest.fixture
def make_review():
    """Factory returning valid or overridden Review instances."""
    base_fields = {
        key: True
        for key in Review.model_fields
        if key not in {"scene_id", "scene4", "verdict", "problems", "fix"}
    }
    board_fields = dict.fromkeys(StoryboardChecks.model_fields, True)

    def _build(scene: int = 4, verdict: str = "PASS", **overrides) -> Review:
        data = dict(
            base_fields,
            scene_id=scene,
            scene4=dict(board_fields) if scene == 4 else None,
            verdict=verdict,
            problems=[] if verdict == "PASS" else ["Visible defect"],
            fix="" if verdict == "PASS" else "Correct the visible defect",
        )
        data.update(overrides)
        return Review(**data)

    return _build


@pytest.fixture
def make_fake_torch():
    """Factory building a lightweight fake torch object for CUDA policy tests."""

    def _build(passes: dict[bool, bool], *, cuda_available: bool = True):
        class FakeTorch:
            __version__ = "test"
            float32 = "float32"
            version = SimpleNamespace(cuda="mock")

            def __init__(self) -> None:
                self.backends = SimpleNamespace(
                    cudnn=SimpleNamespace(enabled=True, version=lambda: "mock")
                )
                self.cuda = SimpleNamespace(
                    is_available=lambda: cuda_available,
                    get_device_name=lambda _: "mock",
                    synchronize=lambda: None,
                    empty_cache=lambda: None,
                )
                self.nn = SimpleNamespace(
                    Conv2d=lambda *args, **kwargs: SimpleNamespace(to=lambda device: self.conv)
                )
                self.passes = passes

            def randn(self, *args, **kwargs):
                return object()

            def conv(self, x):
                if not self.passes[self.backends.cudnn.enabled]:
                    raise RuntimeError("mock failure")
                return SimpleNamespace(shape=(1, 64, 64, 64))

            def inference_mode(self):
                return nullcontext()

        return FakeTorch()

    return _build


@pytest.fixture
def valid_png_bytes(tmp_path: Path) -> bytes:
    """Create a valid 16x16 PNG image byte sequence."""
    sample = tmp_path / "sample.png"
    Image.new("RGB", (16, 16), "red").save(sample)
    return sample.read_bytes()


@pytest.fixture
def job_fixture_dir(tmp_path: Path, valid_png_bytes: bytes) -> Path:
    """Create a temporary directory holding valid mock job outputs."""
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "image-0.png").write_bytes(valid_png_bytes)
    metrics = {"width": 16, "height": 16, "seeds": [7], "latency_s": [1.0]}
    (fixture / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return fixture
