# Coursework Index — Personal Implementations & Benchmarks

[← Back to Repository Root](../README.md)

This directory isolates my personal coursework implementations, recorded experiments, offline test suites, and technical reports from the official [DataTalksClub/production-ai-agents-for-media-generation](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) curriculum materials.

> **Why this separation exists:** Keeping official course directories (`01-*`–`04-*`, `cohorts/`, `examples/`, `projects/`) unmodified preserves upstream sync compatibility and cross-module imports (such as Module 3 importing Module 2's `agent_utils.py`). The only personal directory intentionally left inside an official module folder is [`01-consistent-media-generation-on-serverless-gpus/assets/homework-1-ai-creator-lab/`](../01-consistent-media-generation-on-serverless-gpus/assets/homework-1-ai-creator-lab/README.md) to preserve its already-submitted and graded URL on `courses.datatalks.club`.

---

## Modules & Deliverables

| Folder | Module | Status | Key Contents |
|---|---|---|---|
| [`01-homework-ai-creator-lab/`](01-homework-ai-creator-lab/README.md) | Module 1 — Consistent Media Generation on Serverless GPUs | Completed (Graded) | Pointer README + extracted [`hw1-ai-creator-lab.ipynb`](01-homework-ai-creator-lab/hw1-ai-creator-lab.ipynb); links to preserved HW1 report, 10 SHA-256 verified PNGs, `metrics.json`, and `startup-logs.txt` |
| [`02-homework-media-agent/`](02-homework-media-agent/README.md) | Module 2 — Multi-Agent Media Workflows | Completed (Modularized, Offline-Tested) | [Module 2 report](02-homework-media-agent/README.md), sanitized [`official-lessons/`](02-homework-media-agent/official-lessons/03-gpu-tools-recorded.ipynb), [`ai-creator-lab/`](02-homework-media-agent/ai-creator-lab/README.md) (`ai_creator_lab/` package, standalone worker, 8 curated gallery PNGs, `14/14` legacy checks), and [`tests/`](../tests/conftest.py) (`167` pytest tests, `95.56%` coverage) |
| [`03-homework-batch-scale/`](03-homework-batch-scale/README.md) | Module 3 — Batch Media Generation at Scale | Planned | Placeholder for upcoming Spot batch & interruption recovery homework |
| [`capstone/`](capstone/README.md) | Capstone Project | Planned | Placeholder for final end-to-end multimodal media agent project |

---

## Offline Verification (Zero Cloud Cost)

Module 2's custom configuration, Pydantic `StrictBool` schemas, state-machine invariants, CUDA diagnostic probe, S3 download/rollback validation, and notebook execution guards can be verified locally from the repository root with zero GPU or Token Factory spend:

```bash
uv sync --frozen --extra dev
COVERAGE_FILE=/tmp/.coverage-ai-creator-lab uv run --no-sync --with pytest-cov --with nbformat pytest --cov=ai_creator_lab --cov=hw2_storage --cov=job_gen_hw2 --cov-report=term-missing --cov-fail-under=90
uv run --no-sync --with nbformat python -B coursework/02-homework-media-agent/ai-creator-lab/validate_hw2_offline.py
```

For full architecture notes and engineering trade-offs, see [`ai-creator-lab/README.md`](02-homework-media-agent/ai-creator-lab/README.md).
