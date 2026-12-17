# Module 1 — Homework 1: AI Creator Lab (10-Asset Generation)

[← Back to Repository Root](../../README.md) · [← Coursework Index](../README.md) · [Official Module 1](../../01-consistent-media-generation-on-serverless-gpus/README.md)

> **Preserved Submission URL:** The complete Homework 1 technical report, 10 generated PNGs, `metrics.json`, and `startup-logs.txt` remain at their original path ([`01-consistent-media-generation-on-serverless-gpus/assets/homework-1-ai-creator-lab/`](../../01-consistent-media-generation-on-serverless-gpus/assets/homework-1-ai-creator-lab/README.md)) so the already-submitted and graded `courses.datatalks.club` URL remains intact.

---

## Primary Artifacts

- **Submitted Experiment Report & Visual Gallery:** [`01-consistent-media-generation-on-serverless-gpus/assets/homework-1-ai-creator-lab/README.md`](../../01-consistent-media-generation-on-serverless-gpus/assets/homework-1-ai-creator-lab/README.md)
- **Verified Run Metadata & SHA-256 Hashes:** [`metrics.json`](../../01-consistent-media-generation-on-serverless-gpus/assets/homework-1-ai-creator-lab/metrics.json)
- **Endpoint Cold-Start Logs:** [`startup-logs.txt`](../../01-consistent-media-generation-on-serverless-gpus/assets/homework-1-ai-creator-lab/startup-logs.txt)
- **Extracted Generation Notebook:** [`hw1-ai-creator-lab.ipynb`](hw1-ai-creator-lab.ipynb) (decoupled from upstream `nb-first-generation-local.ipynb`, with interactive tunnel URL/token outputs removed)

---

## Verified Summary

| Metric | Recorded Value | Source |
|---|---|---|
| **Model & Hardware** | `Efficient-Large-Model/Sana_1600M_1024px_diffusers` (Sana 1.6B) on Nebius `eu-north1` Preemptible `1× L40S` (`512×512`, 20 steps, guidance `4.5`, seeds `7–16`) | `metrics.json` |
| **Completion** | `10 / 10` assets generated, SHA-256 verified | `metrics.json` |
| **Latency** | Median **`3.0744 s`**, mean `11.04179 s` (outliers: `40.0476 s`, `45.9292 s`), total `110.4179 s` | `metrics.json` |
| **Cold Start** | `137.283 s` provisioning + `48.083 s` readiness = **`185.366 s`** total | `startup-logs.txt` |
| **Actual Nebius Billing** | **`$0.24`** total (`$0.19` GPU / `0.30` rounded GPU-h, `$0.01` CPU, `$0.02` RAM, `$0.02` SSD) → `~$0.024/asset` observed | Submitted `README.md` |
| **GPU-Only Projection (`N = 1000`)** | **`$0.00057348/asset`** (inferred `$0.633333/GPU-h`, `exact_compute_rate_verified: false`, non-GPU charges excluded) | `metrics.json` |
