"""Unit tests for ai_creator_lab.prompts."""

import pytest
from ai_creator_lab import (
    CHARACTER_STYLE,
    JUDGE_INSTRUCTIONS,
    PROJECT_NAME,
    RECOVERY_GUIDANCE,
    SCENES,
    build_judge_prompt,
    build_media_instructions,
    build_prompt,
)


def test_scene_catalog_and_guidance_completeness() -> None:
    assert PROJECT_NAME == "AI Creator Lab"
    assert set(SCENES) == set(range(1, 11))
    assert set(RECOVERY_GUIDANCE) == set(range(1, 11))
    assert "PASS" in JUDGE_INSTRUCTIONS and "RETRY" in JUDGE_INSTRUCTIONS


@pytest.mark.parametrize("scene_id", range(1, 11))
def test_build_prompt_contains_style_guidance_and_fix(scene_id: int) -> None:
    prompt = build_prompt(scene_id, "soft morning light", "Add metallic brass rim")
    assert CHARACTER_STYLE in prompt
    assert SCENES[scene_id]["reference"] in prompt
    assert RECOVERY_GUIDANCE[scene_id] in prompt
    assert "soft morning light" in prompt
    assert "Judge correction to apply: Add metallic brass rim" in prompt


@pytest.mark.parametrize("scene_id", [1, 2, 3, 5, 6, 7, 8, 9, 10])
def test_non_storyboard_scenes_exclude_scene4_block(scene_id: int) -> None:
    assert "SCENE 4 — STORYBOARDING" not in build_prompt(scene_id, "details")


def test_build_prompt_supports_custom_scenes() -> None:
    custom_scenes = {99: {"name": "Custom", "reference": "Custom scene reference."}}
    prompt = build_prompt(99, "props", scenes=custom_scenes)
    assert "Custom scene reference." in prompt


@pytest.mark.parametrize("bad_id", [11, True, "4"], ids=["unknown", "bool", "str"])
def test_build_prompt_rejects_invalid_scene_ids(bad_id: object) -> None:
    with pytest.raises(ValueError):
        build_prompt(bad_id, "detail")  # type: ignore[arg-type]


def test_build_judge_prompt_and_media_instructions() -> None:
    judge_text = build_judge_prompt(4, "full prompt text")
    assert "Scene ID: 4" in judge_text
    assert f"Scene name: {SCENES[4]['name']}" in judge_text
    assert "Full generation prompt: full prompt text" in judge_text

    with pytest.raises(ValueError):
        build_judge_prompt(True, "prompt")

    instructions = build_media_instructions([1, 5])
    assert "[1, 5]" in instructions
    assert '"5"' in instructions
    assert '"8"' not in instructions
