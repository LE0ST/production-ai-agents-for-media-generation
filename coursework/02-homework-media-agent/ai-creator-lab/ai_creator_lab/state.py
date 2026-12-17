"""Deterministic batch preparation, state validation, preemption, and manifest helpers."""

import hashlib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import (
    MAX_IMAGES_PER_JOB,
    MAX_RETRIES_PER_SCENE,
    RETRY_SEED_OFFSET,
    SEED_START,
    RunConfig,
    validate_scene_selection,
)
from .models import CreatorState, ScenePrompt
from .prompts import PROJECT_NAME, SCENES, build_prompt


def validate_batch_ids(scene_ids: Sequence[int], max_size: int) -> None:
    """Validate batch size, integer IDs, and uniqueness."""
    ids = list(scene_ids)
    if not 1 <= len(ids) <= max_size:
        raise ValueError(f"Batch size must be between 1 and {max_size}.")
    if any(type(scene_id) is not int for scene_id in ids):
        raise ValueError("Batch scene IDs must be integers.")
    if len(ids) != len(set(ids)):
        raise ValueError("A batch cannot contain duplicate scene IDs.")


def prepare_initial_batch(
    state: CreatorState,
    items: Sequence[ScenePrompt],
    selected_ids: Sequence[int],
    *,
    max_images_per_job: int = MAX_IMAGES_PER_JOB,
    seed_start: int = SEED_START,
    scenes: Mapping[int, Mapping[str, str]] = SCENES,
) -> list[dict[str, Any]]:
    """Validate and prepare initial generation items for an orchestration batch."""
    scene_ids = [item.scene_id for item in items]
    validate_batch_ids(scene_ids, max_images_per_job)

    allowed = set(selected_ids)
    prepared: list[dict[str, Any]] = []
    for item in items:
        if item.scene_id not in allowed:
            raise ValueError(f"Scene {item.scene_id} is not in this run.")
        if state.records.get(item.scene_id):
            raise ValueError(
                f"Scene {item.scene_id} already has an initial image. "
                "Use regenerate_batch only after a RETRY."
            )
        prepared.append(
            {
                "scene_id": item.scene_id,
                "scene_name": scenes[item.scene_id]["name"],
                "attempt": 1,
                "seed": seed_start + item.scene_id - 1,
                "prompt": build_prompt(item.scene_id, item.visual_details, scenes=scenes),
            }
        )
    return prepared


def prepare_retry_batch(
    state: CreatorState,
    items: Sequence[ScenePrompt],
    *,
    max_images_per_job: int = MAX_IMAGES_PER_JOB,
    max_retries_per_scene: int = MAX_RETRIES_PER_SCENE,
    seed_start: int = SEED_START,
    retry_seed_offset: int = RETRY_SEED_OFFSET,
    scenes: Mapping[int, Mapping[str, str]] = SCENES,
) -> list[dict[str, Any]]:
    """Validate retry eligibility and prepare regeneration items with judge fixes."""
    scene_ids = [item.scene_id for item in items]
    validate_batch_ids(scene_ids, max_images_per_job)

    prepared: list[dict[str, Any]] = []
    for item in items:
        latest = state.latest(item.scene_id)
        if latest is None:
            raise ValueError(f"Scene {item.scene_id} has not been generated.")

        previous_review = state.reviews.get(latest["path"])
        if previous_review is None:
            raise ValueError(f"Review scene {item.scene_id} before regenerating it.")
        if previous_review.verdict != "RETRY":
            raise ValueError(f"Scene {item.scene_id} did not receive RETRY.")
        if latest["attempt"] >= 1 + max_retries_per_scene:
            raise ValueError(f"Scene {item.scene_id} has reached its retry limit.")

        attempt = latest["attempt"] + 1
        seed = seed_start + item.scene_id - 1 + retry_seed_offset
        prompt = build_prompt(
            item.scene_id,
            item.visual_details,
            fix=previous_review.fix,
            scenes=scenes,
        )
        prepared.append(
            {
                "scene_id": item.scene_id,
                "scene_name": scenes[item.scene_id]["name"],
                "attempt": attempt,
                "seed": seed,
                "prompt": prompt,
            }
        )
    return prepared


def validate_run_state(
    state: CreatorState,
    selected_ids: Sequence[int],
    max_retries: int,
) -> dict[str, Any]:
    """Return deterministic status derived from records and saved reviews."""
    validate_scene_selection(selected_ids)
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for scene_id in selected_ids:
        versions = state.records.get(scene_id, [])
        attempts = [item.get("attempt") for item in versions]
        if not versions:
            errors.append(f"Scene {scene_id}: not generated")
        if attempts != list(range(1, len(versions) + 1)):
            errors.append(f"Scene {scene_id}: duplicate or out-of-order attempts")
        if len(versions) > 1 + max_retries:
            errors.append(f"Scene {scene_id}: retry limit exceeded")
        for index, version in enumerate(versions):
            path = version.get("path")
            if not path or path in seen_paths:
                errors.append(f"Scene {scene_id}: missing or duplicate image path")
            seen_paths.add(path)
            review = state.reviews.get(path)
            if review is None:
                errors.append(f"Scene {scene_id}: attempt {version.get('attempt')} is unreviewed")
            elif review.scene_id != scene_id:
                errors.append(f"Scene {scene_id}: review scene ID mismatch")
            if index and (
                state.reviews.get(versions[index - 1].get("path")) is None
                or state.reviews[versions[index - 1]["path"]].verdict != "RETRY"
            ):
                errors.append(f"Scene {scene_id}: regeneration without prior RETRY")
        latest = versions[-1] if versions else None
        review = state.reviews.get(latest.get("path")) if latest else None
        verdict = (
            review.verdict
            if review and review.scene_id == scene_id
            else ("UNREVIEWED" if latest else "NOT GENERATED")
        )
        rows.append(
            {
                "scene_id": scene_id,
                "attempts": len(versions),
                "verdict": verdict,
                "status": "PASS" if verdict == "PASS" else "PENDING",
            }
        )
    unknown = set(state.records) - set(selected_ids)
    if unknown:
        errors.append(f"Unexpected scene records: {sorted(unknown)}")
    if errors:
        for row in rows:
            row["status"] = "PENDING"
    return {"valid": not errors, "errors": errors, "scenes": rows}


def is_preempted(job: Any) -> bool:
    """Return True when a Nebius job failed specifically due to Spot preemption."""
    record = getattr(job, "record", None) or {}
    if not isinstance(record, Mapping):
        return False
    status = record.get("status") or {}
    if not isinstance(status, Mapping):
        return False
    details = status.get("state_details") or {}
    if not isinstance(details, Mapping):
        return False
    return (
        getattr(job, "status", None) in {"ERROR", "FAILED"} and details.get("code") == "Preempted"
    )


def sha256_file(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_run_manifest(
    *,
    state: CreatorState,
    selected_ids: Sequence[int],
    config: RunConfig,
    job_summaries: Sequence[Mapping[str, Any]],
    job_elapsed_seconds: Sequence[float],
    project_name: str = PROJECT_NAME,
    scenes: Mapping[int, Mapping[str, str]] = SCENES,
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Build run_manifest.json data and caption pairs for gallery display."""
    validation = validate_run_state(state, selected_ids, config.max_retries_per_scene)
    manifest_scenes: dict[str, Any] = {}
    gallery_items: list[tuple[str, str]] = []

    for scene_id in sorted(state.records):
        versions = state.records[scene_id]
        latest = versions[-1]
        review = state.reviews.get(latest["path"])

        manifest_versions = []
        for version in versions:
            version_review = state.reviews.get(version["path"])
            manifest_versions.append(
                {
                    **version,
                    "sha256": sha256_file(version["path"]),
                    "review": None if version_review is None else version_review.model_dump(),
                }
            )

        manifest_scenes[str(scene_id)] = {
            "scene": scenes[scene_id]["name"],
            "attempts": manifest_versions,
            "final_verdict": None if review is None or not validation["valid"] else review.verdict,
            "status": next(
                (row["status"] for row in validation["scenes"] if row["scene_id"] == scene_id),
                "PENDING",
            ),
        }

        caption = (
            f"{scene_id:02d} — {scenes[scene_id]['name']} | "
            f"attempt {latest['attempt']} | "
            f"{'UNREVIEWED' if review is None else review.verdict}"
        )
        gallery_items.append((latest["path"], caption))

    accepted = sum(row["status"] == "PASS" for row in validation["scenes"])
    generations = sum(len(versions) for versions in state.records.values())
    elapsed = sum(job_elapsed_seconds)
    cost = elapsed / 3600 * config.spot_rate_usd_per_hour
    summary = {
        "total_generations": generations,
        "accepted_assets": accepted,
        "pass_rate_per_generation": accepted / generations if generations else None,
        "job_elapsed_seconds_including_startup": elapsed,
        "estimated_gpu_cost_usd": cost,
        "estimated_cost_per_accepted_asset_usd": cost / accepted if accepted else None,
    }
    manifest = {
        "summary": summary,
        "validation": validation,
        "project": project_name,
        "created_at": datetime.now(UTC).isoformat(),
        "model": config.sana_model,
        "gpu": config.gpu,
        "execution": "Nebius Serverless Job",
        "worker_image": config.worker_image,
        "config": config.to_manifest_config(),
        "judge_model": config.judge_model_name,
        "jobs": list(job_summaries),
        "scenes": manifest_scenes,
    }
    return manifest, gallery_items
