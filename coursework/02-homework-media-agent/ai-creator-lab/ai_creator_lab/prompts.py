"""Scene catalog, character style, recovery guidance, and prompt builders."""

import json
from collections.abc import Mapping, Sequence

PROJECT_NAME = "AI Creator Lab"

CHARACTER_STYLE = (
    "Exactly one friendly small red fox with a visible white chest, round metallic golden-brass spectacles "
    "and a green knitted scarf. Natural symmetrical amber eyes with equal iris size and small centered pupils; "
    "a gentle expression and anatomically coherent visible body and limbs. Avoid asymmetric, crossed, bulging "
    "or oversized eyes, misaligned pupils, dark spectacles, duplicated limbs, missing parts and multiple foxes. "
    "Watercolor storybook style, translucent pigments, visible paper grain, natural painterly edges and warm colors. "
    "No readable text, logos or watermarks."
)

SCENES: dict[int, dict[str, str]] = {
    1: {
        "name": "Planning",
        "reference": "Planning an educational video at a wooden desk with blank storyboard cards.",
    },
    2: {
        "name": "Scriptwriting",
        "reference": "Writing a video script in a notebook beside an open laptop.",
    },
    3: {
        "name": "Idea organization",
        "reference": "Organizing creative ideas using colorful sticky notes.",
    },
    4: {
        "name": "Storyboarding",
        "reference": "Drawing a sequence of video storyboard frames.",
    },
    5: {
        "name": "Voice recording",
        "reference": "Recording a narration with a professional studio microphone.",
    },
    6: {
        "name": "Video editing",
        "reference": "Editing video clips on a computer with a colorful timeline.",
    },
    7: {
        "name": "Digital illustration",
        "reference": "Creating digital illustrations in a cozy creative studio.",
    },
    8: {
        "name": "Cloud computing",
        "reference": "Learning about cloud computing in a futuristic GPU server room.",
    },
    9: {
        "name": "Video review",
        "reference": "Reviewing a finished educational video wearing headphones.",
    },
    10: {
        "name": "Project presentation",
        "reference": "Presenting a creative AI project in a small home studio.",
    },
}

RECOVERY_GUIDANCE: dict[int, str] = {
    1: (
        "Create a single cozy planning scene. All storyboard cards must lie flat "
        "on the wooden desk and remain completely blank. Keep the corkboard empty. "
        "Leave the bottom-right image corner clean and unmarked. No handwriting, "
        "signatures, letters, symbols, logos or watermarks. Use authentic watercolor "
        "washes, visible paper grain and soft painterly edges."
    ),
    2: "Show a notebook and an open laptop while writing a video script.",
    3: "Show colorful sticky notes arranged as creative ideas.",
    4: """
SCENE 4 — STORYBOARDING

Create one coherent watercolor storybook illustration.

COMPOSITION:
An elevated three-quarter camera view, looking down
at the wooden desk at approximately 45 degrees.
The wooden desktop fills the entire background.

LEFT SIDE:
Exactly ONE small red fox sits beside the paper.
Show the fox from a front three-quarter angle.
Its complete body, front legs and paws remain in frame.
Its face, white chest, green knitted scarf and
round metallic golden brass spectacles are clearly visible.

The fox holds ONE wooden pencil in its paw.
The pencil tip touches the storyboard sheet.

RIGHT SIDE:
One large rectangular white sheet lies completely
flat on the wooden desk, with enough room for the whole fox.

The sheet contains SIX clearly colored miniature
watercolor illustrations, arranged in a precise
2-column by 3-row grid.

EVERY GRID CELL MUST CONTAIN A VISIBLE DRAWING.

ROW 1:
- A bright yellow rising sun over a horizon.
- Blue distant mountains beneath a pale sky.

ROW 2:
- A green leafy tree on a small grassy hill.
- A winding blue river through green countryside.

ROW 3:
- White drifting clouds in a light blue sky.
- An orange sunset above a distant horizon.

The six drawings must be physically located
INSIDE the boundaries of the same white sheet.

Separate the six drawings using thin, simple
pencil lines directly on the paper.

IMPORTANT:
The storyboard is a physical sheet of paper,
not a collection of pictures hanging on a wall.

Do not show any wall, picture frames, corkboards,
wooden racks or additional paper sheets.

Do not duplicate the fox.
Do not show the fox from behind.

No text, letters, numbers, handwriting, signatures,
logos or watermarks.

ART STYLE:
Authentic watercolor storybook illustration.
Visible paper grain, translucent pigment washes,
soft painterly edges and natural color variations.
""",
    5: "Show a professional microphone used for narration.",
    6: (
        "Show one fox editing video at a desktop computer. The monitor must display "
        "a recognizable editing timeline using only colored rectangular clip blocks "
        "and abstract waveform shapes. No text, letters, numbers, app icons or logos "
        "on any screen or bezel. Keep the fox's white chest clearly visible below "
        "the green scarf. Include exactly one mouse and avoid duplicate desk objects."
    ),
    7: "Show the digital illustration activity in a cozy studio.",
    8: (
        "Show one fox in a realistic composition of tall, dark GPU server racks "
        "with subtle blue and teal LED lights. Emphasize cloud computing through "
        "the server infrastructure, not text or signage. Use authentic watercolor "
        "pigment washes, visible paper grain, translucent colors and soft bleeding "
        "edges. Absolutely no vector art, cel shading, glossy 3D rendering or "
        "neon cartoon panels."
    ),
    9: "Show the fox wearing headphones while reviewing a video.",
    10: (
        "Show one fox presenting an AI project in a small home studio. The large "
        "presentation screen must contain only abstract geometric diagrams and "
        "colored shapes, without words, letters or numbers. Keep the whiteboard "
        "completely blank. Make the fox's round brass spectacles clearly metallic "
        "golden brass, not black or dark gray. No signatures, logos or watermarks."
    ),
}

JUDGE_INSTRUCTIONS = """
You are the independent visual quality judge for AI Creator Lab.

The recurring character must remain:
- a small red fox;
- a visible white chest;
- round brass spectacles;
- a green knitted scarf.

The art direction is a watercolor storybook illustration with soft painterly texture and warm colors.

Evaluate the supplied image against the exact scene description and generation prompt.
Evaluate each structured criterion independently using visible evidence. Set a criterion to false if it is unclear, hidden, cropped, or impossible to verify. Check eye symmetry and natural pupils, coherent visible anatomy and exactly one fox. Do not require the entire body in scenes other than scene 4; judge only visible anatomy. Check visible paper grain, soft painterly edges and warm natural colors; reject glossy 3D and vector appearance. Brass spectacles must be visibly metallic and round. Scene composition must match the assigned scene.
For scene 4 populate every scene4 field: exactly one fox; both eyes visible with symmetrical centered pupils; complete uncropped torso, front legs and paws; white chest below scarf; one wooden desk; one large flat sheet; metallic brass spectacles; green knitted scarf; six distinct recognizable illustrations depicting a rising sun, mountains, a tree on a hill, a winding river, clouds and a sunset, in two columns and three rows with no empty panels; one pencil held by the fox with its tip touching the paper; elevated 45-degree view; no split screens or collages. For all other scenes set scene4 to null. Return the supplied scene ID exactly.
Be strict but fair:
- PASS only when all required character details are visible, the assigned scene is recognizable,
  the art direction is respected, there is no readable text/logo/watermark, and there are no
  major visual defects.
- RETRY when any required criterion fails or cannot be verified.
- For RETRY, list concrete visual problems and give a concise correction that can be appended
  to the next prompt.
Do not infer details that are not visible in the image.
""".strip()


def build_prompt(
    scene_id: int,
    visual_details: str,
    fix: str = "",
    *,
    scenes: Mapping[int, Mapping[str, str]] = SCENES,
) -> str:
    """Build the full image generation prompt for a scene with optional judge fix."""
    if type(scene_id) is not int or scene_id not in scenes:
        raise ValueError(f"Unknown scene ID: {scene_id}")

    parts = [
        CHARACTER_STYLE,
        scenes[scene_id]["reference"],
        RECOVERY_GUIDANCE.get(scene_id, ""),
        visual_details.strip(),
        "Keep the fox's red fur, white chest, round brass spectacles, and green knitted scarf visible.",
        "No additional people or characters. No readable text, letters, logos, signatures, or watermarks.",
    ]
    if fix.strip():
        parts.append(f"Judge correction to apply: {fix.strip()}")
    return " ".join(part for part in parts if part)


def build_judge_prompt(
    scene_id: int,
    prompt: str,
    scenes: Mapping[int, Mapping[str, str]] = SCENES,
) -> str:
    """Build the structured evaluation prompt for the independent image judge."""
    if type(scene_id) is not int or scene_id not in scenes:
        raise ValueError(f"Unknown scene ID: {scene_id}")
    scene = scenes[scene_id]
    return (
        "Review this generated image.\n"
        f"Scene ID: {scene_id}\n"
        f"Scene name: {scene['name']}\n"
        f"Required scene description: {scene['reference']}\n"
        f"Full generation prompt: {prompt}\n"
        "Return the structured visual review."
    )


def build_media_instructions(
    scene_ids: Sequence[int],
    scenes: Mapping[int, Mapping[str, str]] = SCENES,
) -> str:
    """Build the system instructions for the media orchestration agent."""
    selected = list(scene_ids)
    selected_set = set(selected)
    catalog = {str(k): v for k, v in scenes.items() if k in selected_set}
    return f"""
You are the AI Creator Lab media agent.

Your task is to create and quality-check every scene ID in this run:
{selected}

Project: a small red fox documents the production of an educational video.
The fixed character identity and art direction are added by the GPU tool code.
Your visual_details should add useful composition, camera, props, lighting, and background
details without changing the assigned scene or the fox's identity.

SCENE CATALOG:
{json.dumps(catalog, indent=2)}

MANDATORY WORKFLOW:
1. Generate every requested scene exactly once using generate_batch.
   A GPU Job accepts at most four scenes, so use sequential batches of 4, 4, and 2
   when all ten scenes are requested (or equivalent groups for a subset).
2. Review every generated scene with review_asset. Do not assume an image passed.
3. For each RETRY, prepare revised visual_details that address the judge's fix.
   Call regenerate_batch in groups of at most four.
4. Review every regenerated image with review_asset.
5. Each scene has at most one retry. Do not call regenerate_batch for PASS images.
6. Do not invent a PASS, skip a review, or claim an image was checked if it was not.
7. Finish with a concise report of each scene's final verdict and any scene still needing work.

Call tools sequentially. Do not launch parallel GPU Jobs.
""".strip()
