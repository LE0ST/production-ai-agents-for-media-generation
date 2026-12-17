# Module 2 — Multi-Agent Media Workflows & Reliability Engineering

[← Back to Repository Root](../../README.md) · [← Coursework Index](../README.md) · [AI Creator Lab Engineering Docs](ai-creator-lab/README.md) · [Official Module 2](../../02-multi-agent-media-workflows/README.md)

This folder documents my Module 2 engineering work, split cleanly between:
1. **Part 1 — Recorded Official Lessons (`official-lessons/`):** Executed notebooks for Lesson 2.3 (Serverless GPU Endpoint & Spot H100 Job tools) and Lesson 2.4 (structured VLM image judge, model benchmark, and deterministic video gate).
2. **Part 2 — AI Creator Lab Modular Package (`ai-creator-lab/`):** An extension of Module 1's *AI Creator Lab* refactored into the modular Python package [`ai_creator_lab/`](ai-creator-lab/ai_creator_lab/__init__.py) (`config`, `models`, `prompts`, `state`, `storage`), thin notebook orchestration, a standalone Spot H100 worker (`job_gen_hw2.py`), hardened S3 ingestion/rollback, `167` pytest tests in [`tests/`](../../tests/conftest.py) (`95.56%` coverage), `14/14` legacy checks, clean Ruff lint/format checks, and a local [GitHub Actions CI workflow](../../.github/workflows/ci.yml).

> **Educational Scope & Verification Boundary:** All experiments here are educational coursework runs on Nebius Serverless AI, **not** production deployments. The modular `ai_creator_lab/` package and v2.1 hardening are **offline-tested locally** (`180` passing pytest tests: `167` personal + `13` upstream Mediafactory checks; `14/14` legacy checks) and await a live H100 rehearsal; [.github/workflows/ci.yml](../../.github/workflows/ci.yml) is configured locally and has **not** executed on remote GitHub Actions yet. The curated gallery images below come from earlier recorded pre-v2.1 live H100 runs.

---

## Architecture Diagram (`ai-creator-lab/`)

```mermaid
flowchart TB
    subgraph G1["Notebook Orchestration (hw2-ai-creator-lab.ipynb)"]
        direction TB
        NB["Thin Execution Cells<br/>CONFIRM_GPU_RUN=False · CONFIRM_JUDGE_RUN=False"]
        AG["PydanticAI Media Agent<br/>generate_batch · review_asset · regenerate_batch"]
        NB --> AG
    end

    subgraph G2["ai_creator_lab Package"]
        direction TB
        CF["config.py & models.py<br/>RunConfig · Review · StoryboardChecks · StrictBool"]
        PR["prompts.py & state.py<br/>SCENES · RECOVERY_GUIDANCE · prepare_*_batch · manifest"]
        CF --> PR
    end

    subgraph G3["Standalone GPU Worker (job_gen_hw2.py)"]
        direction TB
        VR["validate_request()<br/>+ diagnose_cuda(torch) [prefer_no_cudnn=True default]"]
        SN["Sana 1.6B Inference<br/>+ VAE Forward Pre-Hook -> metrics.json"]
        VR -->|"Verified CUDA backend"| SN
    end

    subgraph G4["Storage & Verified Ingestion (storage.py / hw2_storage.py)"]
        direction TB
        S3[("Nebius Object Storage (S3)")]
        DL["download_verified_job()<br/>Dynamic endpoint · Timeout & redaction<br/>IEND + Image.load() · Non-masking rollback"]
        LOC["Local Run Artifacts + run_manifest.json"]
        S3 --> DL --> LOC
    end

    subgraph G5["Quality Gates (Offline CI & Local Tests)"]
        direction TB
        TS["Pytest Suite (tests/ · 167 tests · 95.56% cov)<br/>+ validate_hw2_offline.py (14/14)"]
        CI["Ruff Lint/Format + Notebook Guards<br/>.github/workflows/ci.yml (local config)"]
        TS --> CI
    end

    AG -->|"Batch & state checks"| G2
    AG -->|"Spot H100 Job (injected script)"| VR
    SN -->|"Upload PNGs + metrics.json"| S3
    LOC -->|"judge_image() -> PASS / RETRY (max 1)"| AG
    G2 -.->|"Offline verification"| TS
    DL -.->|"Mocked S3 & rollback tests"| TS
```

---

## Part 1 — Recorded Lessons 2.3–2.4 (Q1–Q6 & Timing Provenance)

### Q1–Q6 Summary Table

| Question / Step | Notebook & Cell | Verified Outcome | Notes & Provenance |
|---|---|---|---|
| **Q1 — Endpoint Agent Lifecycle** | [`03-gpu-tools-recorded.ipynb`](official-lessons/03-gpu-tools-recorded.ipynb) (Cell 17) | **3 tool calls** (`start_endpoint` → `generate_image` → `stop_endpoint`) | `PROVISIONING` → `RUNNING` in `149.2 s`; `STOPPED` in `43 s`; `finally` block confirmed zero leftover Endpoints. Executed on Emma's Christmas card prompt (pre-Leo upstream update). |
| **Q2 — Spot H100 Batch Job** | [`03-gpu-tools-recorded.ipynb`](official-lessons/03-gpu-tools-recorded.ipynb) (Cell 31) | **4 keyframes** (`832×480`) in one Job | Saved run `images-20261214-201124`: Nebius Job `COMPLETED` runtime **`196.2 s`**, cell wall-clock **`240 s`**. |
| **Q3 — Batch Cost Estimate & Prompt Cap** | [`03-gpu-tools-recorded.ipynb`](official-lessons/03-gpu-tools-recorded.ipynb) (Cell 01; archived run in `provenance-local/homework-2-official-03-gpu-tools.ipynb` Cell 37) | **`$0.1130` total / `$0.0283` per image** (GPU-only estimate); `MAX_OPTIONS = 4` cap | Later run `images-20261216-150319`: `185.9 s` Nebius `COMPLETED` runtime, **`196.6 s`** SDK elapsed time (incl. startup), **`225 s`** cell wall-clock. `196.6 / 3600 × $2.07/GPU-h = $0.1130` (`~$0.03`/img). Excludes storage, CPU, RAM, and LLM tokens; not a billing statement. `MAX_OPTIONS = 4` is enforced in code (`ModelRetry` for `>4` prompts; no separate 6-prompt GPU run executed). |
| **Q4 — Shortened Judge Brief** | [`04-judge-loop-recorded.ipynb`](official-lessons/04-judge-loop-recorded.ipynb) (Cell 16, `ec=8`) | **`2/3` PASS** in fresh replay (`h100_k01_illustration.png` falsely passed) | Dropping `"readable text or letters, logos or brand names"` caused the judge to overlook the `"BS 24"` signature on `h100_k01_illustration.png` (`try/finally` restores `IMAGE_JUDGE` safely). Earlier archived run gave `1/3` PASS due to stochastic sampling. |
| **Q5 — Complete Brief Consistency** | [`04-judge-loop-recorded.ipynb`](official-lessons/04-judge-loop-recorded.ipynb) (Cell 18, `ec=9`) | **`15/15` matches** (`5/5` per fixture) | Executed self-contained with complete brief and `zai-org/GLM-5.3-Flash` (`0` errors, fresh `execution_count=9`). (An earlier auxiliary run gave `14/15` under uncertain kernel state.) |
| **Q6 — One-Batch Replay Limit** | [`04-judge-loop-recorded.ipynb`](official-lessons/04-judge-loop-recorded.ipynb) (Cell 49, `ec=25`) | **`Batches: 1`**, 2× `RETRY`, **`Clips: None`** | Both batch-1 fixtures received `RETRY` (`2b_gift_under_stars.webp` showed a child; `h100_k01_illustration.png` had `"BS 24"`). Second batch request was refused by `Card(max_batches=1)`, and deterministic `gate()` blocked video generation. (Distinct from Cell 47's two-batch run that passed `02-first-image.png` and returned `h100_k01_clip.mp4`.) |

### Verified PydanticAI & VLM Judge Model Comparison (`04-judge-loop-recorded.ipynb`, Cells 26–31)

Evaluated across the 3 official fixtures (`02-first-image.png` [`PASS`], `2b_gift_under_stars.webp` [`RETRY`], `h100_k01_illustration.png` [`RETRY`]):

| Model (`Nebius Token Factory`) | Correct Verdicts | False Acceptances | Total Tokens | Status |
|---|---:|---:|---:|---|
| `zai-org/GLM-5.3-Flash` | **`3 / 3`** | **`0`** | **`4,671`** | **Selected as `JUDGE_MODEL` (lowest tokens among `3/3` models)** |
| `nvidia/Nemotron-3.5-Super-VL` | `3 / 3` | `0` | `5,062` | Verified alternative (`3/3`) |
| `MiniMaxAI/MiniMax-M3.1-Flash` | `0 / 3` | `0` | `0` | Returned HTTP `404 invalid_request_error` on Token Factory |

### Runtime vs. Wall-Clock vs. Billing Estimates (Important Distinction)
- **Nebius `COMPLETED` runtime** measures time inside the container run phase (`185.9 s` in `images-20261216-150319`).
- **SDK job elapsed time (including startup)** adds provisioning/image-pull/startup overhead (`196.6 s` in `images-20261216-150319`; `196.2 s` in Cell 31 `images-20261214-201124`).
- **Cell wall-clock duration** includes local Python overhead and S3 artifact downloads (`225 s` in `images-20261216-150319`; `240 s` in Cell 31).
- **Billing estimate vs. statement:** The `$0.1130` (`$0.0283/image`) figure is a **GPU-only formula estimate** (`elapsed_s / 3600 × $2.07/GPU-h`), not an itemized Nebius Billing invoice.

---

## Part 2 — AI Creator Lab Modular Architecture (`ai-creator-lab/`)

See [`ai-creator-lab/README.md`](ai-creator-lab/README.md) for the complete module breakdown, engineering trade-offs, and reproduction steps.

### Key Engineering Improvements Over Course Baseline
1. **Modular Python Package & Thin Notebook ([`ai_creator_lab/`](ai-creator-lab/ai_creator_lab/__init__.py), [`hw2-ai-creator-lab.ipynb`](ai-creator-lab/hw2-ai-creator-lab.ipynb)):**
   - Extracted pure domain logic from notebook cells into [`config.py`](ai-creator-lab/ai_creator_lab/config.py) (`RunConfig`, `SPOT_RATE_USD_PER_HOUR=2.07`), [`models.py`](ai-creator-lab/ai_creator_lab/models.py) (`StrictBool` `Review`, `StoryboardChecks`, `ScenePrompt`, `CreatorState`), [`prompts.py`](ai-creator-lab/ai_creator_lab/prompts.py) (`SCENES`, `RECOVERY_GUIDANCE`, `JUDGE_INSTRUCTIONS`, `build_prompt`), [`state.py`](ai-creator-lab/ai_creator_lab/state.py) (`prepare_initial_batch`, `prepare_retry_batch`, `validate_run_state`, `is_preempted`, `build_run_manifest`), and [`storage.py`](ai-creator-lab/ai_creator_lab/storage.py).
   - Notebook keeps both `CONFIRM_GPU_RUN = False` and `CONFIRM_JUDGE_RUN = False` disabled by default, clears all outputs/execution counts, enforces `MAX_IMAGES_PER_JOB = 4` and `MAX_RETRIES_PER_SCENE = 1`, serializes calls with `GPU_JOB_LOCK`, and runs `delete_unfinished_jobs` in `finally`.
2. **Standalone GPU Worker ([`job_gen_hw2.py`](ai-creator-lab/job_gen_hw2.py)):**
   - Remains 100% standalone (zero `ai_creator_lab` or `hw2_storage` imports) so it can be injected directly into `docker.io/mnrozhkov/santa-worker:v0.1.0` at `/job/job_gen.py`.
   - `diagnose_cuda(torch)` probes `Conv2d` with `cuDNN=True` and `cuDNN=False` before loading Sana 1.6B, honoring `DEFAULT_PREFER_NO_CUDNN = True` (configurable via `AI_CREATOR_PREFER_NO_CUDNN`). Adds `validate_request()`, metric bounds validation, and a `pipe.vae.decoder.conv_out` forward pre-hook.
3. **Hardened S3 Ingestion & Compatibility Shim ([`storage.py`](ai-creator-lab/ai_creator_lab/storage.py), [`hw2_storage.py`](ai-creator-lab/hw2_storage.py)):**
   - Resolves `S3_ENDPOINT_URL` dynamically, enforces subprocess timeouts (`120 s` default), redacts `s3://<bucket>`, AWS keys, and bearer tokens from error messages, checks `PNG_IEND_TRAILER` + `Image.verify()` + reopened `Image.load()`, enforces WSL `/mnt/` temp guards and destination collision checks, performs atomic `payload.rename(job_dir)`, and logs cleanup `OSError`s without masking root exceptions during rollback.
   - `hw2_storage.py` preserves backward compatibility (including `patch.object(hw2_storage, "s3", ...)` and dynamic `S3_ENDPOINT`).
4. **Offline Test Suite, Ruff & Local CI ([`tests/`](../../tests/conftest.py), [`validate_hw2_offline.py`](ai-creator-lab/validate_hw2_offline.py), [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)):**
   - **`167` personal pytest tests** (`95.56%` coverage across `ai_creator_lab/`, `hw2_storage.py`, and `job_gen_hw2.py`, alongside `13` upstream Mediafactory tests = `180` total local passes), **`14/14` legacy checks**, clean `ruff check` and `ruff format --check`, and a local CI workflow ready for remote execution on push.

### Offline-Tested vs. Live-Verified Status

| Capability | Verification Status | Evidence |
|---|---|---|
| Domain package (`ai_creator_lab/`), schemas, prompts, state, shim, standalone worker validation | **Offline-tested (`167` pytest + `14` legacy)** | [`tests/unit/`](../../tests/unit/test_config.py) · `validate_hw2_offline.py` |
| Mocked agent tools (`generate_batch`, `review_asset` cache/mismatch, `regenerate_batch`) & S3 rollback/corruption handling | **Offline-tested (mocked, `95.56%` cov)** | [`tests/integration/`](../../tests/integration/test_agent_workflow.py) |
| Ruff check/format & notebook schema/compile/guard verification | **Locally verified** | `ruff check` · `nbformat.validate` · `ci.yml` *(remote CI not yet run)* |
| Multi-scene Sana 1.6B H100 Spot Jobs + VLM Judge loop | **Live-verified (pre-v2.1 runs)** | Recorded runs `20261215T165615Z-5f8a17` (`~52 s` load, `~5.98–6.12 s` first img, `~0.64–0.76 s` batch imgs) & `20261216T022102Z-3b0ae5` |
| End-to-end live H100 run of modular v2.1 package + worker | **Pending live rehearsal** | Intentionally deferred (`CONFIRM_GPU_RUN = False`, `CONFIRM_JUDGE_RUN = False`) |

---

## Curated Visual Gallery (`ai-creator-lab/artifacts/gallery/`)

Representative `512×512` PNG outputs from the recorded Spot H100 runs (`Sana 1.6B`, 20 steps, guidance `4.5`; judge-vs-human check in `hw2-ai-creator-lab.ipynb` matched `4/4` on sampled Scenes 5, 7, 8, and 10):

| Scene 1 — Desk Planning (`5f8a17`, Attempt 1) | Scene 5 — Studio Recording (`5f8a17`, Attempt 1 · `PASS`) | Scene 7 — Digital Illustration (`5f8a17`, Attempt 1 · `PASS`) |
|---|---|---|
| ![Scene 1 Attempt 1](ai-creator-lab/artifacts/gallery/scene-01-attempt-01.png) | ![Scene 5 Attempt 1](ai-creator-lab/artifacts/gallery/scene-05-attempt-01.png) | ![Scene 7 Attempt 1](ai-creator-lab/artifacts/gallery/scene-07-attempt-01.png) |

| Scene 8 — Server Room (`5f8a17`, Attempt 1 · `RETRY`) | Scene 8 — Server Room (`5f8a17`, Attempt 2 · Retry) | Scene 10 — Home Studio (`5f8a17`, Attempt 1 · `PASS`) |
|---|---|---|
| ![Scene 8 Attempt 1](ai-creator-lab/artifacts/gallery/scene-08-attempt-01.png) | ![Scene 8 Attempt 2](ai-creator-lab/artifacts/gallery/scene-08-attempt-02.png) | ![Scene 10 Attempt 1](ai-creator-lab/artifacts/gallery/scene-10-attempt-01.png) |

---

## Honest Failure Case Study — Scene 4 Storyboard Grid (`20261216T022102Z-3b0ae5`)

Scene 4 asked Sana 1.6B (`512×512`) to render a **flat 2×3 six-panel storyboard grid** on paper. Both attempts failed multi-panel compositional structure and `StoryboardChecks`:

| Attempt 1 (`seed = 10`, `4.522 s` gen) — `RETRY` | Attempt 2 (`seed = 110`, `4.478 s` gen) — `RETRY` (Budget Exhausted) |
|---|---|
| ![Scene 4 Attempt 1](ai-creator-lab/artifacts/gallery/scene-04-attempt-01.png) | ![Scene 4 Attempt 2](ai-creator-lab/artifacts/gallery/scene-04-attempt-02.png) |

- **Engineering takeaway:** Instead of weakening the judge rubric or allowing unbounded retries, `hw2-ai-creator-lab.ipynb` enforced `MAX_RETRIES_PER_SCENE = 1`, rejected both attempts honestly, and surfaced the limitation clearly (a multi-panel storyboard at `512×512` is better solved by generating 6 individual panels and compositing them programmatically rather than prompting a single 2×3 diffusion grid).

---

## Reproduction & Cost Warnings

1. **Environment:** Configure `02-multi-agent-media-workflows/code/.env` from `.env.example` (never commit `.env` or bucket credentials).
2. **Zero-Cost Offline Verification (from repository root):**
   ```bash
   uv sync --frozen --extra dev
   uv run --no-sync ruff check coursework/02-homework-media-agent/ai-creator-lab tests
   uv run --no-sync ruff format --check coursework/02-homework-media-agent/ai-creator-lab tests
   COVERAGE_FILE=/tmp/.coverage-ai-creator-lab uv run --no-sync --with pytest-cov --with nbformat pytest --cov=ai_creator_lab --cov=hw2_storage --cov=job_gen_hw2 --cov-report=term-missing --cov-fail-under=90
   uv run --no-sync --with nbformat python -B coursework/02-homework-media-agent/ai-creator-lab/validate_hw2_offline.py
   ```
3. **Paid Cells Warning:**
   - Do **not** click **Run All** on [`03-gpu-tools-recorded.ipynb`](official-lessons/03-gpu-tools-recorded.ipynb) or [`hw2-ai-creator-lab.ipynb`](ai-creator-lab/hw2-ai-creator-lab.ipynb).
   - [`04-judge-loop-recorded.ipynb`](official-lessons/04-judge-loop-recorded.ipynb) uses replay fixtures (`$0` GPU) and makes Nebius Token Factory API calls only.
   - Always verify zero active cloud resources after any live run:
     ```bash
     nebius ai endpoint list
     nebius ai job list
     ```
