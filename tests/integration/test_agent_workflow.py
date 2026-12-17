"""Integration tests for AI Creator Lab workflow, notebook tools, and safety guards."""

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from ai_creator_lab import (
    SCENES,
    CreatorState,
    RunConfig,
    ScenePrompt,
    build_judge_prompt,
    build_run_manifest,
    prepare_initial_batch,
    prepare_retry_batch,
    validate_run_state,
)
from pydantic_ai import BinaryContent, ModelRetry, RunContext


def _load_notebook_cell_namespace(notebook_data: dict, marker: str, env: dict) -> dict:
    """Compile a specific code cell from hw2-ai-creator-lab.ipynb into an isolated namespace."""
    cell_source = next(
        "".join(cell["source"])
        for cell in notebook_data["cells"]
        if cell["cell_type"] == "code" and marker in "".join(cell["source"])
    )
    exec(compile(cell_source, f"<notebook:{marker}>", "exec"), env)
    return env


def _load_notebook_tool_namespace(notebook_data: dict, *, run_gpu_batch, judge_image) -> dict:
    """Compile Cell 15 agent tools from hw2-ai-creator-lab.ipynb in an isolated namespace."""
    return _load_notebook_cell_namespace(
        notebook_data,
        "async def generate_batch",
        {
            "asyncio": asyncio,
            "Path": Path,
            "SCENES": SCENES,
            "CONFIG": RunConfig(scene_ids=(1, 4)),
            "SCENE_IDS_TO_RUN": [1, 4],
            "CreatorState": CreatorState,
            "ScenePrompt": ScenePrompt,
            "ModelRetry": ModelRetry,
            "RunContext": RunContext,
            "prepare_initial_batch": prepare_initial_batch,
            "prepare_retry_batch": prepare_retry_batch,
            "run_gpu_batch": run_gpu_batch,
            "judge_image": judge_image,
        },
    )


def _dummy_ctx(state: CreatorState) -> SimpleNamespace:
    return SimpleNamespace(deps=state, usage=None)


def test_judge_image_mismatch_and_review_asset_caching(
    notebook_data: dict, tmp_path: Path, make_review
) -> None:
    """Deferred edge case #1: judge_image rejects wrong scene_id and review_asset caches valid verdicts."""
    img4 = tmp_path / "scene-04-attempt-01.png"
    img4.write_bytes(b"img4")

    judge_calls: list[int] = []
    mock_agent = MagicMock()

    async def fake_agent_run(request, usage=None):
        judge_calls.append(4)
        returned_scene = 9 if len(judge_calls) == 1 else 4
        return SimpleNamespace(output=make_review(returned_scene, verdict="PASS"))

    mock_agent.run = fake_agent_run

    judge_ns = _load_notebook_cell_namespace(
        notebook_data,
        "async def judge_image",
        {
            "Agent": lambda **kwargs: mock_agent,
            "BinaryContent": BinaryContent,
            "CONFIG": RunConfig(),
            "JUDGE_INSTRUCTIONS": "judge",
            "Path": Path,
            "Review": type(make_review()),
            "build_judge_prompt": build_judge_prompt,
            "token_factory_model": lambda name: name,
        },
    )

    tools_ns = _load_notebook_tool_namespace(
        notebook_data,
        run_gpu_batch=lambda items: [],
        judge_image=judge_ns["judge_image"],
    )
    review_asset = tools_ns["review_asset"]

    state = CreatorState()
    with pytest.raises(ModelRetry, match="no generated image yet"):
        asyncio.run(review_asset(_dummy_ctx(state), 4))

    state.records[4] = [{"attempt": 1, "seed": 10, "prompt": "p4", "path": str(img4)}]
    with pytest.raises(ValueError, match="wrong scene"):
        asyncio.run(review_asset(_dummy_ctx(state), 4))
    assert str(img4) not in state.reviews

    first = asyncio.run(review_asset(_dummy_ctx(state), 4))
    second = asyncio.run(review_asset(_dummy_ctx(state), 4))
    assert first == second
    assert first["review"]["verdict"] == "PASS"
    assert judge_calls == [4, 4]


def test_end_to_end_agent_tools_retry_and_manifest(
    notebook_data: dict, tmp_path: Path, make_review
) -> None:
    """End-to-end mocked loop: generate -> review RETRY -> regenerate -> review PASS -> manifest."""

    def fake_run_gpu_batch(prepared: list[dict]) -> list[dict]:
        out = []
        for item in prepared:
            img_path = tmp_path / f"scene-{item['scene_id']:02d}-attempt-{item['attempt']:02d}.png"
            img_path.write_bytes(f"scene-{item['scene_id']}-a{item['attempt']}".encode())
            out.append({**item, "path": str(img_path), "latency_s": 2.0})
        return out

    async def fake_judge_image(path: Path, scene_id: int, prompt: str, usage=None):
        if scene_id == 4 and "attempt-01" in path.name:
            return SimpleNamespace(
                output=make_review(4, verdict="RETRY", single_fox=False, fix="Keep exactly one fox")
            )
        return SimpleNamespace(output=make_review(scene_id, verdict="PASS"))

    ns = _load_notebook_tool_namespace(
        notebook_data,
        run_gpu_batch=fake_run_gpu_batch,
        judge_image=fake_judge_image,
    )
    state = CreatorState()
    ctx = _dummy_ctx(state)

    initial_out = asyncio.run(
        ns["generate_batch"](
            ctx,
            [
                ScenePrompt(scene_id=1, visual_details="warm wooden desk"),
                ScenePrompt(scene_id=4, visual_details="45 degree storyboard grid"),
            ],
        )
    )
    assert [row["scene_id"] for row in initial_out] == [1, 4]

    r1 = asyncio.run(ns["review_asset"](ctx, 1))
    r4_first = asyncio.run(ns["review_asset"](ctx, 4))
    assert r1["review"]["verdict"] == "PASS"
    assert r4_first["review"]["verdict"] == "RETRY"

    with pytest.raises(ModelRetry, match="did not receive RETRY"):
        asyncio.run(ns["regenerate_batch"](ctx, [ScenePrompt(scene_id=1, visual_details="retry")]))

    retry_out = asyncio.run(
        ns["regenerate_batch"](ctx, [ScenePrompt(scene_id=4, visual_details="clear grid")])
    )
    assert retry_out[0]["attempt"] == 2
    assert retry_out[0]["seed"] == 110

    r4_second = asyncio.run(ns["review_asset"](ctx, 4))
    assert r4_second["review"]["verdict"] == "PASS"

    validation = validate_run_state(state, [1, 4], 1)
    assert validation["valid"] is True
    assert all(row["status"] == "PASS" for row in validation["scenes"])

    manifest, gallery = build_run_manifest(
        state=state,
        selected_ids=[1, 4],
        config=RunConfig(scene_ids=(1, 4)),
        job_summaries=[{"job_id": "job-1"}, {"job_id": "job-2"}],
        job_elapsed_seconds=[120.0, 60.0],
    )
    assert manifest["summary"]["total_generations"] == 3
    assert manifest["summary"]["accepted_assets"] == 2
    assert manifest["summary"]["estimated_gpu_cost_usd"] == pytest.approx(180.0 / 3600.0 * 2.07)
    assert len(gallery) == 2


def test_notebook_nbformat_valid(notebook_path: Path) -> None:
    nbformat = pytest.importorskip("nbformat")
    nbformat.validate(nbformat.read(notebook_path, as_version=4))


def test_notebook_compilation_guards_and_portability(
    notebook_data: dict, repo_root: Path, ai_creator_lab_dir: Path
) -> None:
    assert notebook_data["nbformat"] == 4

    sources = ["".join(cell["source"]) for cell in notebook_data["cells"]]
    for index, cell in enumerate(notebook_data["cells"]):
        if cell["cell_type"] == "code":
            compile(sources[index], f"cell {index}", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            assert cell.get("outputs", []) == []
            assert cell.get("execution_count") is None

    bootstrap = next(s for s in sources if "from ai_creator_lab import" in s)
    for leaked in ('print("HW2_DIR:"', 'print("CODE:"', 'print("BUCKET:"'):
        assert leaked not in bootstrap

    config_cell = next(s for s in sources if "CONFIRM_GPU_RUN = False" in s)
    assert "CONFIRM_JUDGE_RUN = False" in config_cell
    assert "if not CONFIRM_GPU_RUN:" in next(s for s in sources if "def run_gpu_batch" in s)
    assert "if not CONFIRM_JUDGE_RUN:" in next(
        s for s in sources if "await judge_image" in s and "REFERENCE_CASES" in s
    )
    assert "if not CONFIRM_GPU_RUN:" in next(s for s in sources if "state = CreatorState()" in s)

    for cwd_sim in (repo_root, ai_creator_lab_dir):
        candidates = [
            cwd_sim,
            cwd_sim / "coursework" / "02-homework-media-agent" / "ai-creator-lab",
        ]
        found = [
            p
            for p in candidates
            if (p / "ai_creator_lab" / "__init__.py").is_file() and (p / "job_gen_hw2.py").is_file()
        ]
        assert len(found) == 1
