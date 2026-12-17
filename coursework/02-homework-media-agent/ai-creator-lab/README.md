# AI Creator Lab — Modular Multi-Agent Implementation

[← Back to Module 2 Report](../README.md) · [← Coursework Index](../../README.md) · [← Repository Root](../../../README.md)

Personal extension of **AI Creator Lab** (Module 1's 10-scene character-consistent storybook fox pipeline) into a modular Python package, bounded PydanticAI agent workflow, hardened S3 artifact pipeline, standalone Nebius Spot H100 worker, offline pytest suite, and local GitHub Actions CI configuration.

> **Attribution & Scope Boundary:** Built on top of [DataTalksClub/production-ai-agents-for-media-generation](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) (`02-multi-agent-media-workflows/code/agent_utils.py`, `gpu_utils.py`, and the `santa-worker:v0.1.0` container image). Everything inside `ai_creator_lab/`, `job_gen_hw2.py`, `hw2_storage.py`, `hw2-ai-creator-lab.ipynb`, `validate_hw2_offline.py`, and [`tests/`](../../../tests/conftest.py) is my personal coursework engineering implementation. All runs are educational experiments, not production deployments; the modular refactor and offline hardening are **offline-tested locally** and await a live H100 rehearsal.

---

## Architecture & Module Responsibilities

| Component | Role & Key Symbols | Link |
|---|---|---|
| **Orchestration Notebook** | Thin 26-cell execution notebook (`CONFIRM_GPU_RUN = False`, `CONFIRM_JUDGE_RUN = False`, `GPU_JOB_LOCK`, `generate_batch`, `review_asset`, `regenerate_batch`, `delete_unfinished_jobs`) | [`hw2-ai-creator-lab.ipynb`](hw2-ai-creator-lab.ipynb) |
| **Package Public API** | Re-exports 49 verified public symbols across configuration, schemas, prompts, state, and storage | [`ai_creator_lab/__init__.py`](ai_creator_lab/__init__.py) |
| **Configuration** | Immutable `RunConfig` dataclass (`512×512`, `20` steps, `guidance=4.5`, `SEED_START=7`, `RETRY_SEED_OFFSET=100`, `MAX_IMAGES_PER_JOB=4`, `MAX_RETRIES_PER_SCENE=1`, `SPOT_RATE_USD_PER_HOUR=2.07`), `validate_scene_selection()`, `build_worker_request()`, `to_manifest_config()` | [`ai_creator_lab/config.py`](ai_creator_lab/config.py) |
| **Pydantic Models & State** | `StoryboardChecks` (14 `StrictBool` fields), `Review` (18 fields + `validate_verdict` cross-validator), `ScenePrompt`, and `CreatorState` ledger | [`ai_creator_lab/models.py`](ai_creator_lab/models.py) |
| **Prompts & Guidance** | Fixed `CHARACTER_STYLE`, `SCENES` (`1..10`), `RECOVERY_GUIDANCE` (`1..10`), `JUDGE_INSTRUCTIONS`, `build_prompt()`, `build_judge_prompt()`, `build_media_instructions()` | [`ai_creator_lab/prompts.py`](ai_creator_lab/prompts.py) |
| **Batch & Manifest State** | `validate_batch_ids()`, `prepare_initial_batch()`, `prepare_retry_batch()`, `validate_run_state()`, `is_preempted()`, `sha256_file()`, `build_run_manifest()` | [`ai_creator_lab/state.py`](ai_creator_lab/state.py) |
| **Hardened S3 Storage** | Dynamic `get_s3_endpoint()`, `redact_error_text()`, timeout-guarded `s3()`, `validate_png_file()`, atomic `download_verified_job()` with non-masking rollback | [`ai_creator_lab/storage.py`](ai_creator_lab/storage.py) |
| **Compatibility Shim** | Backward-compatible re-export wrapper supporting legacy `patch.object(hw2_storage, "s3", ...)` and dynamic `hw2_storage.S3_ENDPOINT` | [`hw2_storage.py`](hw2_storage.py) |
| **Standalone GPU Worker** | Zero-dependency container script injected at `/job/job_gen.py`; validates `request.json`, probes `Conv2d` CUDA/cuDNN (`AI_CREATOR_PREFER_NO_CUDNN=1` default), logs VAE forward pre-hook shapes, runs Sana 1.6B, validates/writes `metrics.json` | [`job_gen_hw2.py`](job_gen_hw2.py) |
| **Pytest Suite** | `167` unit & integration tests with mocked S3, worker, notebook tools, and judge | [`tests/`](../../../tests/conftest.py) |
| **Legacy Regression Script** | Standalone `unittest` suite (`14/14` passing) executed directly in local and CI fallback checks | [`validate_hw2_offline.py`](validate_hw2_offline.py) |

---

## Engineering Decisions & Trade-Offs

1. **Why the GPU worker (`job_gen_hw2.py`) remains standalone:** Nebius Serverless Jobs inject `job_gen_hw2.py` directly into `docker.io/mnrozhkov/santa-worker:v0.1.0` at `/job/job_gen.py` alongside container-only `/app/common.py` and `/app/models.py`. Keeping zero imports from `ai_creator_lab` or `hw2_storage` prevents packaging or `PYTHONPATH` failures inside the worker container and keeps container startup free of local package builds, verified by an AST import check in tests.
2. **Why storage is separated from notebook orchestration:** Isolating `aws s3` CLI execution, error redaction, PNG verification, and staging rollback in [`ai_creator_lab/storage.py`](ai_creator_lab/storage.py) removes infrastructure mechanics from agent tool cells, makes failure/rollback behavior 100% unit- and integration-testable offline, and avoids editing shared upstream course helpers (`gpu_utils.py`).
3. **Why retry policies are bounded (`MAX_RETRIES_PER_SCENE = 1`, `MAX_IMAGES_PER_JOB = 4`):** Unbounded regeneration wastes H100 Spot credits on prompts that a `512×512` diffusion model cannot reliably satisfy (for example, Scene 4's 2×3 six-panel storyboard grid). Capping retries at 1 and capping Job batch size at 4 forces deterministic termination (`PENDING` when exhausted) rather than hidden quality compromises or runaway cost.
4. **Why GPU and paid Judge calls are disabled by default:** `RunConfig` (`confirm_gpu_run=False`, `confirm_judge_run=False`) and Cell 6 of [`hw2-ai-creator-lab.ipynb`](hw2-ai-creator-lab.ipynb) (`CONFIRM_GPU_RUN = False`, `CONFIRM_JUDGE_RUN = False`) disable paid calls by default. Readers can safely run setup, config, schema, and inspection cells without accidentally provisioning an H100 Job or incurring Token Factory VLM charges via Jupyter's **Run All**.
5. **Why testing uses mocks for cloud dependencies:** Offline tests patch `subprocess.run`, `hw2_storage.s3`, `s3_fn`, `judge_image`, `run_gpu_batch`, and Torch `Conv2d` probes (`make_fake_torch`) so contributors and CI runners can validate invariants in ~17 seconds at `$0` cost with no Nebius credentials, buckets, or GPUs.
6. **Why coverage is measured rather than artificially forced to 100%:** Total coverage on personal modules is **`95.56%`** (`563` statements, `25` missed), with `100%` across `config.py`, `models.py`, `prompts.py`, `storage.py`, `__init__.py`, and `hw2_storage.py`, `99%` on `state.py`, and `81%` on `job_gen_hw2.py` (where `make_images()` lines `156–203` execute container-only `/app/common.py` and CUDA inference, plus line `255` `__main__`). Mocking `/app` internals just to reach 100% would test fake stubs rather than real GPU code; enforcing `--cov-fail-under=90` prevents regressions while remaining honest about offline boundaries.

---

## GPU Execution Safeguards & Storage Reliability

### GPU & Judge Safeguards
- **Two-flag gate:** `CONFIRM_GPU_RUN = False` blocks both `run_gpu_batch()` and the Cell 19 `media_agent.run(...)` runner; `CONFIRM_JUDGE_RUN = False` blocks Cell 13's Token Factory judge checks.
- **Explicit cuDNN self-test policy:** `job_gen_hw2.py` defaults to `DEFAULT_PREFER_NO_CUDNN = True` (`AI_CREATOR_PREFER_NO_CUDNN=1`) based on earlier H100 container testing, probes `Conv2d` on both `cuDNN=True` and `cuDNN=False` before spending ~50 s loading Sana, falls back cleanly if one fails, and aborts before model load if both fail.
- **Resource cleanup:** `GPU_JOB_LOCK` serializes concurrent tool invocations, and `delete_unfinished_jobs` executes in `finally` to avoid orphaned jobs.

### Storage Reliability (`ai_creator_lab/storage.py`)
- **Dynamic endpoint & bounded CLI timeout:** `get_s3_endpoint()` resolves `S3_ENDPOINT_URL` at call time (falling back cleanly on empty/whitespace values), and `s3()` passes `--endpoint-url` with `timeout=120` s default.
- **Error redaction:** `redact_error_text()` masks `s3://<bucket>` prefixes, AWS `AKIA`/`ASIA` key IDs, `aws_access_key_id`, `aws_secret_access_key`, `aws_session_token`, `x-amz-*`, and `Authorization: Bearer` tokens before raising `RuntimeError`.
- **Deep PNG verification:** `validate_png_file()` verifies non-zero size, exact 12-byte `PNG_IEND_TRAILER`, header format/dimensions + `Image.verify()`, and reopens the file to call `decoded.load()` so valid-CRC corrupt `IDAT` streams cannot slip through.
- **Atomic staging & non-masking rollback:** Downloads into a temporary dir guarded against WSL `/mnt/` paths, validates `metrics.json` seeds/dimensions/finite non-bool latencies, stages into `.job-stage-*` on the destination filesystem, atomically renames `payload` to `job_dir`, opens source before `"xb"` destination publish, and logs any cleanup `OSError` at `WARNING` without masking the root failure exception.

---

## Installation, Testing & Local CI Status

### Installation & Configuration (Offline-Ready)
1. Install Python `3.12` and [`uv`](https://docs.astral.sh/uv/).
2. Sync the locked environment from the repository root (no cloud credentials needed for offline tests):
   ```bash
   uv sync --frozen --extra dev
   ```
3. For optional live cloud runs only: copy `02-multi-agent-media-workflows/code/.env.example` to `02-multi-agent-media-workflows/code/.env`, populate `NEBIUS_API_KEY` and `BUCKET`, and ensure `nebius` and `aws` CLIs are authenticated. Never commit `.env` files (root `.gitignore` excludes `**.env`, and [`coursework/.gitignore`](../../.gitignore) excludes local `.env*` and `raw-runs/`).

### Offline Test & Quality Commands (`$0` Cost, from Repository Root)
```bash
# 1. Ruff lint and format checks (personal modules + tests; matches CI)
uv run --no-sync ruff check coursework/02-homework-media-agent/ai-creator-lab tests
uv run --no-sync ruff format --check coursework/02-homework-media-agent/ai-creator-lab tests

# 2. Full project pytest suite + 90% coverage gate (use $env:COVERAGE_FILE="$env:TEMP\.coverage-ai-creator-lab" on PowerShell)
COVERAGE_FILE=/tmp/.coverage-ai-creator-lab uv run --no-sync --with pytest-cov --with nbformat \
  pytest --cov=ai_creator_lab --cov=hw2_storage --cov=job_gen_hw2 --cov-report=term-missing --cov-fail-under=90

# 3. Legacy unittest regression script
uv run --no-sync --with nbformat python -B coursework/02-homework-media-agent/ai-creator-lab/validate_hw2_offline.py
```

### Verified Local Results vs. Remote CI Status
- **Local Verification Results:**
  - `pytest` total: **`180 passed`** (`167` personal tests under `tests/` + `13` upstream Mediafactory tests under `examples/mediafactory/tests/`).
  - Coverage (`ai_creator_lab/`, `hw2_storage.py`, `job_gen_hw2.py`): **`95.56%`** (`563` statements, `25` missed; `--cov-fail-under=90` passed).
  - Ruff check & format: `All checks passed!`, `20 files already formatted`.
  - Legacy regression (`validate_hw2_offline.py`): `14/14` passing.
  - Notebook validation: `nbformat.validate()` passed across all 4 `coursework/` notebooks, all code cells compiled (`PyCF_ALLOW_TOP_LEVEL_AWAIT`), and execution guards remain disabled (`CONFIRM_GPU_RUN = False`, `CONFIRM_JUDGE_RUN = False`).
- **GitHub Actions CI Status:** [`.github/workflows/ci.yml`](../../../.github/workflows/ci.yml) is configured locally (`ubuntu-latest`, Python `3.12`, `permissions: contents: read`, `timeout-minutes: 15`, triggers on `pull_request`/`push` to `main` and `workflow_dispatch`) and validated syntactically, **but has not yet executed remotely on GitHub Actions** because changes remain uncommitted locally.

---

## Live Cloud Reproduction Warnings

1. Keep `CONFIRM_GPU_RUN = False` and `CONFIRM_JUDGE_RUN = False` while inspecting or running offline cells.
2. Only enable `CONFIRM_GPU_RUN = True` (Section 2 of [`hw2-ai-creator-lab.ipynb`](hw2-ai-creator-lab.ipynb)) when intentionally spending Nebius H100 Spot credits, and avoid **Run All** on [`hw2-ai-creator-lab.ipynb`](hw2-ai-creator-lab.ipynb).
3. After any live execution, confirm no active cloud GPU Endpoints or unfinished Jobs remain:
   ```bash
   nebius ai endpoint list
   nebius ai job list
   ```
