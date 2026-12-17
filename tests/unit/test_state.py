"""Unit tests for ai_creator_lab.state."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from ai_creator_lab import (
    CreatorState,
    RunConfig,
    ScenePrompt,
    build_run_manifest,
    is_preempted,
    prepare_initial_batch,
    prepare_retry_batch,
    sha256_file,
    validate_batch_ids,
    validate_run_state,
)


@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_validate_batch_ids_accepts_valid_sizes(size: int) -> None:
    validate_batch_ids(list(range(size)), 4)


@pytest.mark.parametrize(
    "bad_ids",
    [[], [1, 2, 3, 4, 5], [1, 1], [True]],
    ids=["empty", "over_max", "duplicate", "bool"],
)
def test_validate_batch_ids_rejects_invalid(bad_ids: list) -> None:
    with pytest.raises(ValueError):
        validate_batch_ids(bad_ids, 4)


def test_prepare_initial_batch_success_and_guards() -> None:
    state = CreatorState()
    initial = prepare_initial_batch(
        state,
        [ScenePrompt(scene_id=1, visual_details="wooden table")],
        selected_ids=[1, 4],
    )
    assert initial[0]["attempt"] == 1
    assert initial[0]["seed"] == 7

    with pytest.raises(ValueError, match="not in this run"):
        prepare_initial_batch(
            state, [ScenePrompt(scene_id=9, visual_details="x")], selected_ids=[1, 4]
        )

    state.records[1] = [{"attempt": 1, "seed": 7, "prompt": "p", "path": "x.png"}]
    with pytest.raises(ValueError, match="already has an initial image"):
        prepare_initial_batch(
            state, [ScenePrompt(scene_id=1, visual_details="dup")], selected_ids=[1, 4]
        )


def test_prepare_retry_batch_eligibility_and_limits(tmp_path: Path, make_review) -> None:
    state = CreatorState()
    with pytest.raises(ValueError, match="not been generated"):
        prepare_retry_batch(state, [ScenePrompt(scene_id=4, visual_details="x")])

    img_path = tmp_path / "scene-04-attempt-01.png"
    img_path.write_bytes(b"png-bytes")
    state.records[4] = [{"attempt": 1, "seed": 10, "prompt": "p1", "path": str(img_path)}]
    with pytest.raises(ValueError, match="Review scene 4"):
        prepare_retry_batch(state, [ScenePrompt(scene_id=4, visual_details="x")])

    state.reviews[str(img_path)] = make_review(4, verdict="PASS")
    with pytest.raises(ValueError, match="did not receive RETRY"):
        prepare_retry_batch(state, [ScenePrompt(scene_id=4, visual_details="x")])

    state.reviews[str(img_path)] = make_review(
        4, verdict="RETRY", single_fox=False, fix="Show one fox"
    )
    retried = prepare_retry_batch(state, [ScenePrompt(scene_id=4, visual_details="clear grid")])
    assert retried[0]["attempt"] == 2
    assert retried[0]["seed"] == 110
    assert "Show one fox" in retried[0]["prompt"]

    img_retry = tmp_path / "scene-04-attempt-02.png"
    img_retry.write_bytes(b"retry-bytes")
    state.records[4].append(
        {"attempt": 2, "seed": 110, "prompt": retried[0]["prompt"], "path": str(img_retry)}
    )
    state.reviews[str(img_retry)] = make_review(4, verdict="RETRY", single_fox=False)
    with pytest.raises(ValueError, match="retry limit"):
        prepare_retry_batch(state, [ScenePrompt(scene_id=4, visual_details="third attempt")])


def test_build_run_manifest_handles_unreviewed_pending_scene(tmp_path: Path, make_review) -> None:
    """Deferred edge case #2: unreviewed PENDING scene stays PENDING with null final_verdict."""
    img1 = tmp_path / "scene-01-attempt-01.png"
    img4 = tmp_path / "scene-04-attempt-01.png"
    img1.write_bytes(b"scene-1-data")
    img4.write_bytes(b"scene-4-data")

    state = CreatorState(
        records={
            1: [{"attempt": 1, "seed": 7, "prompt": "p1", "path": str(img1)}],
            4: [{"attempt": 1, "seed": 10, "prompt": "p4", "path": str(img4)}],
        },
        reviews={str(img1): make_review(1, verdict="PASS")},
    )
    cfg = RunConfig(scene_ids=(1, 4), spot_rate_usd_per_hour=3.6)
    manifest, gallery = build_run_manifest(
        state=state,
        selected_ids=[1, 4],
        config=cfg,
        job_summaries=[{"job_id": "job-1"}],
        job_elapsed_seconds=[100.0],
    )

    assert manifest["validation"]["valid"] is False
    assert manifest["scenes"]["1"]["status"] == "PENDING"
    assert manifest["scenes"]["4"]["status"] == "PENDING"
    assert manifest["scenes"]["4"]["final_verdict"] is None
    assert manifest["scenes"]["4"]["attempts"][0]["review"] is None
    assert manifest["scenes"]["4"]["attempts"][0]["sha256"] == sha256_file(img4)
    assert manifest["summary"]["accepted_assets"] == 0
    assert manifest["summary"]["estimated_gpu_cost_usd"] == pytest.approx(0.1)
    assert manifest["summary"]["estimated_cost_per_accepted_asset_usd"] is None
    assert gallery[1][1].endswith("UNREVIEWED")


def test_validate_run_state_valid_and_pending(make_review) -> None:
    passing = make_review()
    retry = make_review(verdict="RETRY", single_fox=False)

    valid_state = SimpleNamespace(
        records={4: [{"attempt": 1, "path": "a"}]}, reviews={"a": passing}
    )
    assert validate_run_state(valid_state, [4], 1)["valid"] is True

    pending_state = SimpleNamespace(
        records={4: [{"attempt": 1, "path": "a"}, {"attempt": 2, "path": "b"}]},
        reviews={"a": retry, "b": retry},
    )
    pending = validate_run_state(pending_state, [4], 1)
    assert pending["valid"] is True
    assert pending["scenes"][0]["status"] == "PENDING"


@pytest.mark.parametrize(
    ("records_fn", "reviews_fn"),
    [
        (lambda r: {}, lambda r, mk: {}),
        (lambda r: {4: [{"attempt": 1, "path": "a"}]}, lambda r, mk: {}),
        (
            lambda r: {4: [{"attempt": 1, "path": "a"}, {"attempt": 1, "path": "b"}]},
            lambda r, mk: {"a": r, "b": r},
        ),
        (
            lambda r: {4: [{"attempt": 1, "path": "a"}, {"attempt": 2, "path": "b"}]},
            lambda r, mk: {"a": mk(4, verdict="PASS"), "b": r},
        ),
        (
            lambda r: {4: [{"attempt": 1, "path": "a"}, {"attempt": 2, "path": "b"}]},
            lambda r, mk: {"a": r},
        ),
        (
            lambda r: {4: [{"attempt": 1, "path": "a"}], 7: [{"attempt": 1, "path": "c"}]},
            lambda r, mk: {"a": mk(4, verdict="PASS"), "c": mk(7)},
        ),
        (lambda r: {4: [{"attempt": 1, "path": ""}]}, lambda r, mk: {}),
        (lambda r: {4: [{"attempt": 1, "path": "a"}]}, lambda r, mk: {"a": mk(7)}),
        (
            lambda r: {4: [{"attempt": 1, "path": "a"}, {"attempt": 2, "path": "b"}]},
            lambda r, mk: {"a": mk(7), "b": r},
        ),
    ],
    ids=[
        "missing_records",
        "unreviewed_attempt",
        "duplicate_attempt_number",
        "retry_after_pass",
        "retry_missing_second_review",
        "unexpected_extra_scene",
        "empty_path",
        "review_scene_id_mismatch",
        "retry_prior_mismatch",
    ],
)
def test_validate_run_state_rejects_invalid(make_review, records_fn, reviews_fn) -> None:
    retry = make_review(verdict="RETRY", single_fox=False)
    out = validate_run_state(
        SimpleNamespace(records=records_fn(retry), reviews=reviews_fn(retry, make_review)),
        [4],
        1,
    )
    assert out["valid"] is False


@pytest.mark.parametrize(
    ("status", "record", "expected"),
    [
        ("ERROR", {"status": {"state_details": {"code": "Preempted"}}}, True),
        ("FAILED", {"status": {"state_details": {"code": "Preempted"}}}, True),
        ("FAILED", {"status": {"state_details": {"code": "ContainerFailed"}}}, False),
        ("COMPLETED", {"status": {"state_details": {"code": "Preempted"}}}, False),
        ("ERROR", None, False),
        ("ERROR", "not-a-dict", False),
        ("ERROR", {"status": None}, False),
        ("ERROR", {"status": "not-a-dict"}, False),
        ("ERROR", {"status": {"state_details": "bad"}}, False),
    ],
)
def test_is_preempted(status: str, record: object, expected: bool) -> None:
    assert is_preempted(SimpleNamespace(status=status, record=record)) is expected
