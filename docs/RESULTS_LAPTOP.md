# Measured results (laptop, CI, Docker). No Raspberry Pi yet

Measured 2026-11-13. Software: ExecuTorch 1.6.0, torch 2.15.0, torchao 0.18.0. **Nothing here was
measured on a Raspberry Pi**; replace with Pi numbers on the day. The full, auto-generated tables are in
[`benchmarks/LEADERBOARD.md`](../benchmarks/LEADERBOARD.md).

## 1. Honest benchmark (TEST split: 300 Wet/Dry + 300 Recyclable images, never used for decisions)

Data: RealWaste (real landfill photos) + TrashNet (studio photos); see
[`benchmarks/SOURCES.md`](../benchmarks/SOURCES.md). Metric: **forced-decision accuracy**, where every
image gets its best category.

| Configuration | Wet/Dry | Recyclable | Mean | Laptop (M5) median | CI ARM64 median | Size | Python peak RSS (CI ARM64) |
|---|---|---|---|---|---|---|---|
| **`accurate`**: MobileCLIP2-S0 FP32, zero-shot | **97.0%** | **87.0%** | **92.0%** | 21 ms | 94.5 ms | 45.5 MB | 337 MB |
| MobileCLIP-S1 FP32 (not committed) | 98.0% | 88.7% | 93.3% | 48 ms | — (est. 197) | 86 MB | — |
| CLIP S0 + ResNet-50 + ResNet-18 ensemble | 97.3% | 87.0% | 92.2% | 39 ms | 133 ms | 83 MB | 395 MB |
| **`recommended`**: ResNet-50 V2 INT8, all-class mapper | **91.3%** | **76.3%** | **83.8%** | 6.4 ms | 26.0 ms | 25.9 MB | 317 MB |
| Arm-verified ResNet-50 INT8 | 90.0% | 75.7% | 82.8% | 4.9 ms | 25.9 ms | 25.9 MB | 310 MB |
| MobileNetV2 INT8, all-class mapper | 91.7% | 74.3% | 83.0% | 2.1 ms | 4.1 ms | 3.8 MB | 281 MB |
| **`fast`**: MobileNetV2 INT8, top-5 mapper (original) | 85.7% | 59.7% | 72.7% | 2.0 ms | 3.9 ms | 3.8 MB | 279 MB |

With 300 images per label set, the 95% confidence interval is about ±3–4 points, so configurations within
1–2 points of each other are tied.

### Why the old sample numbers were optimistic
On the 26 sample photos, every mode scores 26/26 (forced decision). Those photos are clean, single
items, and we used them while editing the taxonomy. On real landfill photos the original pipeline drops to
**72.7%** mean. That's what this benchmark was built to expose.

## 2. Pi 5 budget (median ≤ 150 ms, peak RSS ≤ 600 MB)

| Mode | CI ARM64 median | Pi 5 est., 5× CI rule (as specified) | Pi 5 est., Arm anchor (0.80× CI) | Within budget? |
|---|---|---|---|---|
| `recommended` | 26.0 ms | 130 ms | ~21 ms | ✅ by both |
| `accurate` | 94.5 ms | 472 ms | ~75 ms | ❌ by the 5× rule, ✅ by the anchor |
| `fast` | 3.9 ms | 20 ms | ~3 ms | ✅ |

**Assumption, as specified in the brief:** Pi 5 latency = 5 × CI ARM64 latency. **Evidence that it's
pessimistic:** Arm reports 20.6 ms p50 for `arm_resnet50_int8.pte` on a real Raspberry Pi 5 (ExecuTorch
1.1 + XNNPACK + KleidiAI). We measure the same file at 25.9 ms on the CI ARM64 runner. Caveat: that
anchor is an INT8 CNN, and FP32 CLIP may scale differently, so **measure `accurate` on the real Pi**
(HACKATHON_DAY step 4b).

## 3. Memory without Python (C++ runner, `cpp/drybin_runner`)

| Machine | Model | Median | Peak RSS |
|---|---|---|---|
| CI ARM64 | MobileNetV2 INT8 | 3.75 ms | **14.5 MB** |
| CI ARM64 | ResNet-50 INT8 | 25.7 ms | **57.0 MB** (Arm reports 48 MB on Pi 5) |
| CI ARM64 | MobileCLIP2-S0 FP32 | 94.1 ms | **69.8 MB** |
| Apple M5 | MobileNetV2 / ResNet-50 / CLIP | 2.1 / 5.1 / 17.4 ms | 18.5 / 64.3 / 70.8 MB |

Its outputs match the Python runtime (top-3 identical, checked by `cpp/check.py` in CI). The Python
runner's peak RSS of about 230–340 MB is mostly PyTorch itself: about 30 MB before `import torch`,
about 265 MB after, and loading a model adds only 5–50 MB.

## 4. Models

| File | Size | XNNPACK-delegated | INT8 vs FP32 top-1 agreement (TUNE) | Status |
|---|---|---|---|---|
| `resnet50_int8.pte` | 25.9 MB | 99.71% | 85–86% | `recommended` |
| `mobileclip2_s0_fp32.pte` | 45.5 MB | 85.63% | (INT8 collapsed, cosine 0.04) | `accurate` |
| `mobilenet_v2_int8.pte` | 3.76 MB | 99.73% | 68–70% | `fast` |
| `arm_resnet50_int8.pte`, `arm_resnet18_int8.pte` | 25.9 / 11.8 MB | (Arm: 100%) | R18: 89–91% | Arm-verified, benchmarked |
| `resnet18_int8.pte`, `efficientnet_b0_fp32.pte`, `mobilenet_v2_fp32.pte` | 11.8 / 21.1 / 14.0 MB | 99.3 / 99.7 / 99.5% | R18: 89–92%, EffNet INT8: 25% (discarded) | benchmarked |

## 5. Cross-platform checks (CI, every push)
- **Platforms:** tests pass on Linux ARM64 (Python 3.11, Pi installer), Linux x86_64, macOS and Windows.
- **Benchmark subset:** `recommended` and `fast` run on 20 TEST images per label set on ARM64 and x86.
- **C++ runner:** built against the ExecuTorch wheel on ARM64 and compared with Python.
- **Offline install:** verified earlier in a `--network none` linux/arm64 Docker container
  (`docker/smoke_test.sh --offline`).

## What still needs the real Pi
- Real latency of all three modes. It decides `accurate` vs `recommended`.
- Thermal behaviour over repeated runs, and VmHWM on Raspberry Pi OS.
- The organisers' OS image (Python version, 64-bit, `python3-venv`, `cmake` for the optional C++ runner).
- Accuracy on the organisers' images and labels, which aren't the benchmark datasets.
