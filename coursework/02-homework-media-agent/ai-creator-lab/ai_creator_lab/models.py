"""Pydantic review schemas and run-state dataclasses for AI Creator Lab."""

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, StrictBool, model_validator


class StoryboardChecks(BaseModel):
    """Scene 4 storyboard checks required alongside base visual criteria."""

    one_fox: StrictBool
    both_eyes_visible_and_symmetrical_centered_pupils: StrictBool
    complete_body_torso_front_legs_paws_uncropped: StrictBool
    white_chest_below_scarf: StrictBool
    one_wooden_desk: StrictBool
    one_large_storyboard_sheet: StrictBool
    sheet_is_flat: StrictBool
    metallic_brass_spectacles: StrictBool
    green_knitted_scarf: StrictBool
    six_distinct_recognizable_illustrations: StrictBool
    two_columns_three_rows_no_empty_panels: StrictBool
    one_pencil_held_tip_touching_paper: StrictBool
    elevated_45_degree_perspective: StrictBool
    no_split_screen_or_collage: StrictBool


class Review(BaseModel):
    """Structured VLM judge review enforcing consistency between checks and verdict."""

    scene_id: int
    natural_symmetrical_eyes: StrictBool
    coherent_visible_anatomy: StrictBool
    single_fox: StrictBool
    scene4: StoryboardChecks | None
    watercolor_paper_grain_soft_edges: StrictBool
    warm_natural_colors_no_glossy_3d_or_vector: StrictBool

    verdict: Literal["PASS", "RETRY"]
    red_fox_visible: StrictBool
    white_chest: StrictBool
    brass_spectacles: StrictBool
    green_knitted_scarf: StrictBool
    scene_matches: StrictBool
    watercolor_storybook_style: StrictBool
    no_text_logos_watermarks: StrictBool
    no_major_visual_artifacts: StrictBool
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def validate_verdict(self) -> "Review":
        checks = [
            self.watercolor_paper_grain_soft_edges,
            self.warm_natural_colors_no_glossy_3d_or_vector,
            self.natural_symmetrical_eyes,
            self.coherent_visible_anatomy,
            self.single_fox,
            self.red_fox_visible,
            self.white_chest,
            self.brass_spectacles,
            self.green_knitted_scarf,
            self.scene_matches,
            self.watercolor_storybook_style,
            self.no_text_logos_watermarks,
            self.no_major_visual_artifacts,
        ]

        if self.scene_id == 4:
            if self.scene4 is None:
                raise ValueError("Scene 4 requires all storyboard checks.")
            checks.extend(self.scene4.model_dump().values())
        elif self.scene4 is not None:
            raise ValueError("Storyboard checks apply only to scene 4.")

        if self.verdict == "PASS" and not all(checks):
            raise ValueError("PASS requires every visual criterion to pass.")

        if self.verdict == "RETRY" and not (
            any(problem.strip() for problem in self.problems) and self.fix.strip()
        ):
            raise ValueError("RETRY requires at least one problem and a concrete fix.")

        if self.verdict == "RETRY" and all(checks):
            raise ValueError("RETRY requires at least one failed visual criterion.")

        return self


class ScenePrompt(BaseModel):
    """Agent tool input item pairing a scene ID with scene-specific visual direction."""

    scene_id: int
    visual_details: str


@dataclass
class CreatorState:
    """In-memory ledger of generated attempts and judge reviews for one run."""

    records: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    reviews: dict[str, Review] = field(default_factory=dict)

    def latest(self, scene_id: int) -> dict[str, Any] | None:
        """Return the latest generation record for scene_id, or None if ungenerated."""
        versions = self.records.get(scene_id, [])
        return versions[-1] if versions else None
