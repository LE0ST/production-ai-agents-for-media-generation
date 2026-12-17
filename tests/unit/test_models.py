"""Unit tests for ai_creator_lab.models."""

import pytest
from ai_creator_lab import CreatorState, ScenePrompt, StoryboardChecks
from pydantic import ValidationError

BOARD_ALL_TRUE = dict.fromkeys(StoryboardChecks.model_fields, True)

INVALID_REVIEW_CASES = [
    ("scene4_missing_for_scene4", 4, {"scene4": None}),
    ("pass_with_failed_check", 4, {"single_fox": False}),
    (
        "pass_with_failed_storyboard_check",
        4,
        {"scene4": {**BOARD_ALL_TRUE, "sheet_is_flat": False}},
    ),
    (
        "missing_storyboard_field",
        4,
        {"scene4": {k: v for k, v in BOARD_ALL_TRUE.items() if k != "sheet_is_flat"}},
    ),
    ("none_strict_bool", 4, {"single_fox": None}),
    ("string_strict_bool", 4, {"single_fox": "true"}),
    ("retry_without_failed_check", 4, {"verdict": "RETRY", "problems": ["bad"], "fix": "fix"}),
    (
        "retry_blank_problems",
        4,
        {"verdict": "RETRY", "single_fox": False, "problems": [" "], "fix": "fix"},
    ),
    (
        "retry_blank_fix",
        4,
        {"verdict": "RETRY", "single_fox": False, "problems": ["bad"], "fix": " "},
    ),
    ("non_scene4_with_storyboard", 1, {"scene4": BOARD_ALL_TRUE}),
]


def test_review_valid_cases(make_review) -> None:
    assert make_review(4, verdict="PASS").verdict == "PASS"
    assert make_review(1, verdict="PASS").scene4 is None
    assert make_review(4, verdict="RETRY", single_fox=False).verdict == "RETRY"


@pytest.mark.parametrize(
    ("scene_id", "overrides"),
    [(scene, overrides) for _, scene, overrides in INVALID_REVIEW_CASES],
    ids=[case_id for case_id, _, _ in INVALID_REVIEW_CASES],
)
def test_review_rejects_invalid_combinations(make_review, scene_id: int, overrides: dict) -> None:
    with pytest.raises(ValidationError):
        make_review(scene_id, **overrides)


def test_scene_prompt_and_creator_state_latest() -> None:
    prompt_item = ScenePrompt(scene_id=2, visual_details="warm window light")
    assert prompt_item.scene_id == 2

    state = CreatorState()
    assert state.latest(2) is None
    state.records[2] = [{"attempt": 1, "path": "a.png"}, {"attempt": 2, "path": "b.png"}]
    assert state.latest(2) == {"attempt": 2, "path": "b.png"}
