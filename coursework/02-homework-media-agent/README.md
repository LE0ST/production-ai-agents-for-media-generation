# Module 2 — Multi-Agent Media Workflows & Reliability Engineering

[← Back to Repository Root](../../README.md) · [← Coursework Index](../README.md) · [Official Module 2](../../02-multi-agent-media-workflows/README.md)

This folder documents my Module 2 engineering work, split cleanly between:
1. **Part 1 — Recorded Official Lessons (`official-lessons/`):** Executed notebooks for Lesson 2.3 (Serverless GPU Endpoint & Spot H100 Job tools) and Lesson 2.4 (structured VLM image judge, model benchmark, and deterministic video gate).
2. **Part 2 — AI Creator Lab Custom Agent (`ai-creator-lab/`):** An extension of Module 1's *AI Creator Lab* into a bounded multi-agent image workflow featuring a pre-load CUDA `Conv2d` cuDNN probe, verified S3 download/rollback staging, `StrictBool` Pydantic rubrics, and 12 zero-cost offline unit tests.

> **Educational Scope & Verification Boundary:** All experiments here are educational coursework runs on Nebius Serverless AI, **not** production deployments. In addition, the v2.1 hardening in `ai-creator-lab/` (`job_gen_hw2.py`, `hw2_storage.py`, `hw2-ai-creator-lab.ipynb`) is **offline-tested** (`12/12` mocked unit tests passing) and awaits a live H100 rehearsal; the curated gallery images below come from earlier recorded pre-v2.1 live H100 runs.

---

## Architecture Diagram (`ai-creator-lab/`)

```mermaid
flowchart TB
    subgraph G1["Control & Orchestration"]
        direction TB
        C["Scene Selection & Config<br/>CONFIRM_GPU_RUN=False default"]
        O["PydanticAI Orchestrator<br/>MAX_IMAGES_PER_JOB=4 · GPU_JOB_LOCK"]
        C --> O
    end

    subgraph G2["Nebius Spot H100 Job (santa-worker:v0.1.0)"]
        direction TB
        D["diagnose_cuda()<br/>Pre-load Conv2d cuDNN probe"]
        S["Sana 1.6B Inference<br/>+ VAE Forward Hook"]
        D -->|"Verified backend"| S
    end

    subgraph G3["Storage & Verified Ingestion"]
        direction TB
        B[("Nebius Object Storage (S3)")]
        I["download_verified_job()<br/>Temp stage · PIL/JSON checks · Atomic rename"]
        L["Local Run Artifacts"]
        B --> I --> L
    end

    subgraph G4["VLM Quality Gate"]
        direction TB
        V["VLM Judge (GLM-5.3-Flash)<br/>StrictBool Review + StoryboardChecks"]
        P["Accept Scene (PASS)"]
        F["Halt Scene (Budget Exhausted)<br/>No fabricated PASS"]
        V -->|"PASS"| P
        V -->|"RETRY (budget exhausted)"| F
    end

    O -->|"Submit batch"| D
    S -->|"Upload PNGs + metrics.json"| B
    L --> V
    V -->|"RETRY (retries < 1)"| O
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

## Part 2 — AI Creator Lab v2.1 Custom Agent (`ai-creator-lab/`)

### Architecture & Reliability Improvements Over Course Baseline
1. **Explicit Execution & Cost Guardrails ([`hw2-ai-creator-lab.ipynb`](ai-creator-lab/hw2-ai-creator-lab.ipynb)):**
   - Single-assignment config cell with `CONFIRM_GPU_RUN = False` safe default, `MAX_IMAGES_PER_JOB = 4`, `MAX_RETRIES_PER_SCENE = 1`, `GPU_JOB_LOCK`, and explicit `delete_unfinished_jobs` cleanup in `finally`.
   - `StrictBool` Pydantic schemas (`Review`, `StoryboardChecks`) rejecting coerced strings/nulls and requiring explicit non-empty `problems` and `fix` whenever `verdict == "RETRY"`.
   - `validate_run_state()` and `is_preempted()` checks handling spot `ERROR`/`FAILED` + `Preempted` states cleanly.
2. **Pre-Load CUDA Diagnostic & VAE Hook ([`job_gen_hw2.py`](ai-creator-lab/job_gen_hw2.py)):**
   - `diagnose_cuda(torch)` runs a minimal `Conv2d` probe with `cuDNN=True` and `cuDNN=False` **before** spending ~50s loading Sana 1.6B, failing fast if both backends fail.
   - Forward pre-hook (`log_vae_conv_input`) on `pipe.vae.decoder.conv_out` logs runtime tensor shapes/dtypes; adds `width`/`height` (`512×512`) and per-item deterministic seeding (`SEED_START + scene_id - 1` + `RETRY_SEED_OFFSET`).
3. **Verified S3 Staged Ingestion & Rollback ([`hw2_storage.py`](ai-creator-lab/hw2_storage.py)):**
   - Extracted from earlier `gpu_utils.py` experiments so shared upstream code stays clean.
   - `download_verified_job()` downloads into an isolated temp directory (with WSL `/mnt/` guard), validates non-empty files, Pillow `PNG` format/dimensions + `image.verify()`, cross-checks `metrics.json` seeds/latencies/dimensions, stages into `.job-stage-*`, performs an atomic `payload.rename(job_dir)`, and rolls back all copied scene files on failure.
4. **Zero-Cost Offline Test Suite ([`validate_hw2_offline.py`](ai-creator-lab/validate_hw2_offline.py)):**
   - **12/12 `unittest` cases passing** without spending cloud credits (AST/compile checks, config defaults, prompt assembly, `StrictBool` validation, run-state machine, spot preemption records, `FakeTorch` `diagnose_cuda` selection/fail-fast, and 8 mocked S3 failure/corruption/rollback subtests).

### Offline-Tested vs. Live-Verified Status

| Capability | Verification Status | Evidence |
|---|---|---|
| Config invariants, `StrictBool` schemas, state machine, prompt builder | **Offline-tested (`12/12`)** | `validate_hw2_offline.py` (`OfflineTests`) |
| `diagnose_cuda` fallback & fail-fast; `download_verified_job` staging & rollback; `is_preempted` | **Offline-tested (`12/12`, mocked)** | `validate_hw2_offline.py` (`ReliabilityTests`) |
| Multi-scene Sana 1.6B H100 Spot Jobs + VLM Judge loop | **Live-verified (pre-v2.1 runs)** | Recorded runs `20261215T165615Z-5f8a17` (`~52 s` load, `~5.98–6.12 s` first img, `~0.64–0.76 s` batch imgs) & `20261216T022102Z-3b0ae5` |
| End-to-end live H100 run of v2.1 (`job_gen_hw2.py` + `hw2_storage.py`) | **Pending live rehearsal** | Intentionally deferred (`CONFIRM_GPU_RUN = False`, no GPU spend in Phase 2) |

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
2. **Zero-Cost Offline Verification:**
   ```bash
   uv run python coursework/02-homework-media-agent/ai-creator-lab/validate_hw2_offline.py
   ```
3. **Paid Cells Warning:**
   - Do **not** click **Run All** on [`03-gpu-tools-recorded.ipynb`](official-lessons/03-gpu-tools-recorded.ipynb) or [`hw2-ai-creator-lab.ipynb`](ai-creator-lab/hw2-ai-creator-lab.ipynb).
   - [`04-judge-loop-recorded.ipynb`](official-lessons/04-judge-loop-recorded.ipynb) uses replay fixtures (`$0` GPU) and makes Nebius Token Factory API calls only.
   - Always verify zero active cloud resources after any live run:
     ```bash
     nebius ai endpoint list
     nebius ai job list
     ```
