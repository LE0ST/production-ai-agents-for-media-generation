# Production AI Agents for Generative Media — Coursework & Engineering Portfolio

Personal coursework, serverless GPU benchmarks, and multi-agent reliability experiments by **Leonardo Yactayo** ([@LE0ST](https://github.com/LE0ST), Electronics Engineering student at UNMSM, Peru), completed in the 2026 cohort of [DataTalks.Club × Nebius: Production AI Agents for Generative Media](https://github.com/DataTalksClub/production-ai-agents-for-media-generation).

> **Fork & Scope Notice:** Forked from [DataTalksClub/production-ai-agents-for-media-generation](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) (MIT License). Official course modules, starter code, and cohort specs (`01-*`–`04-*`, `cohorts/`, `examples/`, `projects/`) remain attributed to **DataTalks.Club** and **Nebius**. My implementations, measurements, and offline tests are indexed below and organized under [`coursework/`](coursework/README.md) (with Homework 1 preserved at its submitted path). All results are educational coursework experiments on Nebius Serverless AI, not production deployments.

---

## Coursework & Projects Index

| Module | Scope & My Contribution | Status | Primary Links |
|---|---|---|---|
| **Module 1 — Serverless GPUs** | 10-asset character-story pipeline on a preemptible L40S Endpoint (`Sana 1.6B`), cold-start & latency profiling, itemized Nebius billing vs. `N=1000` projection | Completed (Graded) | [HW1 Report](01-consistent-media-generation-on-serverless-gpus/assets/homework-1-ai-creator-lab/README.md) · [Metrics JSON](01-consistent-media-generation-on-serverless-gpus/assets/homework-1-ai-creator-lab/metrics.json) · [HW1 Notebook](coursework/01-homework-ai-creator-lab/hw1-ai-creator-lab.ipynb) |
| **Module 2 — Multi-Agent Media Workflows** | PydanticAI GPU tools (Endpoints + Spot H100 Jobs), structured VLM judge & video gate, plus modular *AI Creator Lab* (`ai_creator_lab/`, standalone worker, verified S3 ingestion, `167` pytest tests + `14` legacy checks) | Completed (Modularized, Offline-Tested) | [Module 2 Report](coursework/02-homework-media-agent/README.md) · [AI Creator Lab Docs](coursework/02-homework-media-agent/ai-creator-lab/README.md) · [Recorded Lessons 2.3–2.4](coursework/02-homework-media-agent/official-lessons/03-gpu-tools-recorded.ipynb) |
| **Module 3 — Batch Scale & Spot Recovery** | Parallel Spot Jobs, interruption recovery, cost-per-usable-output optimization | Planned | [Coursework Folder](coursework/03-homework-batch-scale/README.md) · [Official Module 3](03-batch-media-generation-at-scale/README.md) |
| **Module 4 — Evals, Tracing & Production** | Golden sets, MLflow tracing, SLOs & readiness review | Planned | [Official Module 4](04-evaluation-observability-production/README.md) |
| **Capstone Project** | End-to-end multimodal agent (2+ GPU models, evals, tracing, SLO, cost report) | Planned | [Capstone Folder](coursework/capstone/README.md) · [Official Spec](projects/README.md) |

---

## Verified Experimental Highlights

### 1. AI Creator Lab — 10-Asset Serverless L40S Benchmark (Module 1)
- **Setup:** `Efficient-Large-Model/Sana_1600M_1024px_diffusers` (Sana 1.6B) on Nebius Serverless AI Preemptible Endpoint (`eu-north1`, 1× NVIDIA L40S, 8 vCPUs, 32 GiB RAM, `512×512`, 20 steps, guidance `4.5`, seeds `7–16`).
- **Latency (`10/10` succeeded):** Median **`3.0744 s`**, mean `11.04179 s` (retaining two outliers: `40.0476 s` and `45.9292 s`), total generation `110.4179 s`.
- **Cold start ([`startup-logs.txt`](01-consistent-media-generation-on-serverless-gpus/assets/homework-1-ai-creator-lab/startup-logs.txt)):** `137.283 s` provisioning-to-server + `48.083 s` server-to-ready = **`185.366 s`** total.
- **Billing vs. Unit-Economics Projection:**
  - Actual Nebius Billing: **`$0.24`** total (`$0.19` GPU for `0.30` rounded GPU-h, `$0.01` CPU, `$0.02` RAM, `$0.02` SSD) → `~$0.024/asset` observed over 10 assets.
  - Course-style GPU-only projection at `N = 1000` (inferred `$0.633333/GPU-h`, `exact_compute_rate_verified: false`, non-GPU charges excluded): **`$0.00057348/asset`**.
- **Integrity:** All 10 PNGs verified via SHA-256 in [`metrics.json`](01-consistent-media-generation-on-serverless-gpus/assets/homework-1-ai-creator-lab/metrics.json).

### 2. Multi-Agent GPU Control, VLM Judge & Reliability Engineering (Module 2)
- **Serverless GPU Tools & VLM Judge ([`03-gpu-tools-recorded.ipynb`](coursework/02-homework-media-agent/official-lessons/03-gpu-tools-recorded.ipynb), [`04-judge-loop-recorded.ipynb`](coursework/02-homework-media-agent/official-lessons/04-judge-loop-recorded.ipynb)):**
  - Endpoint agent executed 3 tool calls (`start_endpoint` → `generate_image` → `stop_endpoint`; `RUNNING` in `149.2 s`, `STOPPED` in `43 s`).
  - Spot H100 batch Jobs (`santa-worker:v0.1.0`, S3 `/data` mount, `MAX_OPTIONS = 4` cap) generated 4 `832×480` keyframes: saved Cell 31 run completed in `196.2 s` (`240 s` wall-clock); later Q3 run (`185.9 s` `COMPLETED`, `196.6 s` elapsed incl. startup, `225 s` wall-clock) gives a **GPU-only estimate** of **`$0.1130` total / `$0.0283` per image** at `$2.07/GPU-h` (excluding storage, CPU, RAM, and LLM tokens).
  - Separate VLM judge behind deterministic `gate()`: `zai-org/GLM-5.3-Flash` (`3/3`, `4,671` tokens) and `nvidia/Nemotron-3.5-Super-VL` (`3/3`, `5,062` tokens); `MiniMaxAI/MiniMax-M3.1-Flash` returned HTTP `404`. Fresh replay verified **`15/15`** complete-brief consistency (`5/5` per fixture) and `Card(max_batches=1)` one-batch guardrail (`Batches: 1`, `Clips: None`).
- **AI Creator Lab Modular Package & Custom Agent ([`ai-creator-lab/`](coursework/02-homework-media-agent/ai-creator-lab/README.md)):**
  - Refactored domain logic out of [`hw2-ai-creator-lab.ipynb`](coursework/02-homework-media-agent/ai-creator-lab/hw2-ai-creator-lab.ipynb) into [`ai_creator_lab/`](coursework/02-homework-media-agent/ai-creator-lab/ai_creator_lab/__init__.py) (`config`, `models`, `prompts`, `state`, `storage`) with a standalone Nebius worker ([`job_gen_hw2.py`](coursework/02-homework-media-agent/ai-creator-lab/job_gen_hw2.py)), explicit `CONFIRM_GPU_RUN = False` / `CONFIRM_JUDGE_RUN = False` guards, hardened S3 ingestion/rollback, and [8 curated gallery PNGs](coursework/02-homework-media-agent/README.md#curated-visual-gallery-ai-creator-labartifactsgallery) (from pre-v2.1 H100 runs) including an honest Scene 4 failure study.
  - Verified locally offline with **`180` passing pytest tests** (`167` personal in [`tests/`](tests/conftest.py) + `13` upstream Mediafactory checks) at **`95.56%` coverage** on personal modules, **`14/14` legacy checks** ([`validate_hw2_offline.py`](coursework/02-homework-media-agent/ai-creator-lab/validate_hw2_offline.py)), clean Ruff lint/format, and a local [GitHub Actions workflow](.github/workflows/ci.yml) *(pending remote CI execution and live H100 v2.1 rehearsal)*.

---

## Technologies Used
- **Cloud & Serverless GPU:** Nebius Serverless AI (Preemptible L40S Endpoints, Spot H100 Jobs), `nebius-serverless` SDK, Nebius CLI, S3-compatible Object Storage (`aws s3` / `boto3`)
- **Models:** Sana 1.6B (`Efficient-Large-Model/Sana_1600M_1024px_diffusers`), Nebius Token Factory VLMs (`zai-org/GLM-5.3-Flash`, `nvidia/Nemotron-3.5-Super-VL`)
- **Engineering Stack:** Python 3.12 (`uv`), PydanticAI, Pydantic v2, Pillow, Docker, JupyterLab, `pytest`, `ruff`, GitHub Actions (local workflow `.github/workflows/ci.yml`, pending remote run)

---

## Running Safely
- Copy each module's `.env.example` to `.env` locally; never commit credentials or bucket keys.
- GPU Endpoint, Spot Job, and Token Factory cells incur real charges — execute cells deliberately rather than using **Run All**, and verify teardown with `nebius ai endpoint list` and `nebius ai job list`.
- Run the offline test suite and linters from the repository root at `$0` cloud cost (see [AI Creator Lab Documentation](coursework/02-homework-media-agent/ai-creator-lab/README.md) for PowerShell syntax and full details):
  ```bash
  uv sync --frozen --extra dev
  uv run --no-sync ruff check coursework/02-homework-media-agent/ai-creator-lab tests
  COVERAGE_FILE=/tmp/.coverage-ai-creator-lab uv run --no-sync --with pytest-cov --with nbformat pytest --cov=ai_creator_lab --cov=hw2_storage --cov=job_gen_hw2 --cov-report=term-missing --cov-fail-under=90
  uv run --no-sync --with nbformat python -B coursework/02-homework-media-agent/ai-creator-lab/validate_hw2_offline.py
  ```

---

## Upstream Course Attribution
All official course curriculum, starter notebooks, diagrams, and homework prompts are created by **DataTalks.Club** and **Nebius** (MIT License):
- Upstream Repository: [DataTalksClub/production-ai-agents-for-media-generation](https://github.com/DataTalksClub/production-ai-agents-for-media-generation)
- Course Documentation: [datatalks.club/docs/courses/production-ai-agents-generative-media](https://datatalks.club/docs/courses/production-ai-agents-generative-media/)
- GPU Platform: [Nebius Serverless AI](https://nebius.com/serverless) · [Nebius Token Factory](https://docs.tokenfactory.nebius.com/quickstart)
