# AI Creator Lab — 10-Asset Generation

[← Back to Repository Root](../../../README.md) · [← Coursework Index](../../../coursework/README.md) · [Official Module 1](../../README.md) · [Extracted HW1 Notebook](../../../coursework/01-homework-ai-creator-lab/hw1-ai-creator-lab.ipynb)

A generative AI experiment exploring multi-scene visual storytelling with a recurring character, powered by **Sana 1.6B** on **Nebius Serverless AI**.

## 1. Project overview

AI Creator Lab is a custom experiment developed as part of the DataTalksClub *Production AI Agents for Media Generation* course.

The project generates ten related illustrations featuring the same character concept: a small red fox with a white chest, round brass spectacles, and a green knitted scarf.

The fox follows the creative process of producing an educational video, from initial planning and scripting to recording, editing, and presentation.

The goal is to explore prompt consistency, reproducible generation, inference latency, and experiment tracking.

## 2. Visual concept

**Character:** A small red fox with a white chest, round brass spectacles, and a green knitted scarf.

**Art direction:** Watercolor storybook illustration, soft painterly texture, warm colors.

**Story:** An educational video production journey.

### Generated assets

| **Scene 01 — Planning** | **Scene 02 — Scriptwriting** |
|---|---|
| ![Asset 01](asset-01.png) | ![Asset 02](asset-02.png) |

| **Scene 03 — Idea organization** | **Scene 04 — Storyboarding** |
|---|---|
| ![Asset 03](asset-03.png) | ![Asset 04](asset-04.png) |

| **Scene 05 — Voice recording** | **Scene 06 — Video editing** |
|---|---|
| ![Asset 05](asset-05.png) | ![Asset 06](asset-06.png) |

| **Scene 07 — Digital illustration** | **Scene 08 — Cloud computing** |
|---|---|
| ![Asset 07](asset-07.png) | ![Asset 08](asset-08.png) |

| **Scene 09 — Video review** | **Scene 10 — Project presentation** |
|---|---|
| ![Asset 09](asset-09.png) | ![Asset 10](asset-10.png) |

## 3. Generation architecture

The experiment uses a local Jupyter notebook to communicate with a remotely hosted image-generation model.

**Pipeline:**

1. Define a shared character description.
2. Create ten scene-specific prompts.
3. Send generation requests to the Nebius Serverless AI Endpoint.
4. Generate and save ten PNG images.
5. Record latency, seeds, prompts, SHA-256 hashes, and asset metadata.
6. Export experiment metrics to JSON.

### Infrastructure

| Component | Configuration |
|---|---|
| Provider | Nebius |
| Service | Serverless AI Endpoint |
| Region | eu-north1 |
| Model | Sana 1.6B |
| Model ID | `Efficient-Large-Model/Sana_1600M_1024px_diffusers` |
| GPU | NVIDIA L40S |
| GPU configuration | 1 GPU, preemptible |
| CPU | 8 vCPUs |
| RAM | 32 GiB |
| Output resolution | 512 × 512 |

## 4. Experimental configuration

| Parameter | Value |
|---|---|
| Number of assets | 10 |
| Width | 512 |
| Height | 512 |
| Inference steps | 20 |
| Guidance scale | 4.5 |
| Negative prompt | Empty |
| Seed sequence | 7–16 |
| Model | Sana 1.6B |

The character description remains consistent across prompts, while the scene changes for every generation.

Each image uses a different seed to explore the resulting visual variations.

## 5. Generation results

### Latency measurements

| Asset | Seed | Generation time |
|---|---:|---:|
| 01 | 7 | 3.1663 s |
| 02 | 8 | 2.8319 s |
| 03 | 9 | 3.0746 s |
| 04 | 10 | 40.0476 s |
| 05 | 11 | 3.0742 s |
| 06 | 12 | 45.9292 s |
| 07 | 13 | 3.0543 s |
| 08 | 14 | 3.1274 s |
| 09 | 15 | 3.0614 s |
| 10 | 16 | 3.0510 s |

### Performance summary

| Metric | Result |
|---|---:|
| Successful generations | 10/10 |
| Median latency | 3.0744 s |
| Mean latency | 11.04179 s |
| Total generation time | 110.4179 s |
| Output resolution | 512 × 512 |

**Observations**

Most requests completed in approximately three seconds. Two generations presented significantly higher latency:

- Asset 04: 40.0476 seconds.
- Asset 06: 45.9292 seconds.

These outliers are retained in the measurements and included in the mean. The median provides a more representative view of typical generation latency for this small experiment.

## 6. Endpoint startup measurements

The startup logs provide the following measurements:

| Phase | Duration |
|---|---:|
| Provisioning to server process startup | 137.283 s |
| Server process startup to application ready | 48.083 s |
| Total provisioning to ready | 185.366 s |

The second interval includes model file fetching, weight loading, and pipeline initialization. It should not be interpreted as pure model-weight loading time.

## 7. Infrastructure billing

The Nebius Billing dashboard reported the following total for the experiment:

| Resource | Reported cost |
|---|---:|
| Preemptible NVIDIA L40S GPU | $0.19 |
| CPU | $0.01 |
| RAM | $0.02 |
| Network SSD disk | $0.02 |
| Public IP | $0.00 |
| **Total** | **$0.24** |

The observed average infrastructure cost was approximately **$0.024 per generated asset**, calculated by dividing the reported total by ten.

This is an average for the complete experiment, not the marginal inference cost of a single image. The billing dashboard reports rounded resource usage.

The exact historical GPU hourly rate cannot be recovered from the rounded Billing values; an approximate rate is derived below.

### Hourly price and Homework 1 projection

The Nebius Endpoint configuration displayed an estimated total price of **$0.81/hour** on 2026-12-06. This is the full configured Endpoint estimate and is kept separate from the GPU-hour rate used for the course-style projection.

Billing recorded **$0.19** for GPU usage and **0.30 GPU-hours** (rounded). Their ratio gives an approximate GPU hourly rate:

$$
P_{\text{GPU}} = 0.19 / 0.30 = \$0.633333/\text{hour}
$$

This estimate is inferred from rounded Billing values, not a verified exact historical preemptible rate. The metrics record therefore keeps `exact_compute_rate_verified` set to `false`.

The official Lesson 05 model projects cost as `F/N + c` using a price per GPU-hour. For this course-style calculation, the inferred GPU rate is used rather than the full Endpoint estimate. CPU, RAM, disk and other billed components remain documented in the actual-billing table but are not included in this GPU-only projection.

Following the course methodology:

- Startup: 137.283 seconds
- Endpoint readiness: 48.083 seconds
- Median generation latency: 3.0744 seconds

$$
F = \frac{0.633333}{3600}(137.283+48.083)
= \$0.032610685
$$

$$
c = \frac{0.633333}{3600}(3.0744)
= \$0.000540867
$$

For N = 1000:

$$
C_{1000} = \frac{F}{1000}+c
$$

**Projected GPU-only cost: approximately $0.00057348 per asset.**

**Homework 1 — Question 7:** enter `0.00057348` USD per asset at N = 1000. This is the value calculated from the rounded GPU billing estimate and recorded in `metrics.json`.

The $0.81/hour Endpoint estimate is retained as a separate infrastructure pricing reference and is not substituted for the GPU-hour rate in this calculation.

## 8. Experiment artifacts

This directory contains:

| File | Description |
|---|---|
| `asset-01.png` – `asset-10.png` | Ten generated illustrations |
| `metrics.json` | Experiment configuration, latency, hashes, and asset metadata |
| `startup-logs.txt` | Recovered Endpoint startup logs |
| `README.md` | Project documentation |

The original raw generation run is kept locally in `01-consistent-media-generation-on-serverless-gpus/code/runs/` (gitignored and therefore excluded from fresh clones); all 10 verified assets, `metrics.json`, and `startup-logs.txt` are committed in this directory.

## 9. Reproducibility and integrity

The experiment records:

- Individual prompts and seeds.
- Generation latency for each asset.
- SHA-256 hashes.
- Model and generation configuration.
- Asset metadata.
- Endpoint environment information.

All ten exported PNG files were checked against their original generated counterparts using SHA-256, and their hashes matched.

The original Nebius Endpoint was stopped after the experiment to avoid continued compute charges.

Re-running the generation requires an active compatible Endpoint and valid local configuration. No credentials are included in this repository.

## 10. Limitations

This experiment explores consistency through repeated character descriptions and scene-specific prompts. It does not use a dedicated character-reference or identity-locking mechanism.

Therefore, visual identity is not guaranteed to remain identical across all scenes.

The latency measurements also reflect a small sample of ten requests and should not be treated as a comprehensive benchmark of Sana 1.6B.

## 11. Acknowledgements

Developed as a practical experiment for the **DataTalksClub — Production AI Agents for Media Generation** course.

- Course repository: https://github.com/DataTalksClub/production-ai-agents-for-media-generation
- Infrastructure: Nebius Serverless AI
- Image generation model: Sana 1.6B

---

*AI Creator Lab — Exploring generative AI, visual storytelling, and reproducible media generation.*
