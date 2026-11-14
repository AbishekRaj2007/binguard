# Proposal summary: Dry-Bin Guard

A short summary of the team's original hackathon proposal (Namma AI Hackathon, nasscom CoE IoT & AI + Arm,
Problem Statement 3). The full PDF was removed from the public repository.

## Idea
A fully offline waste-triage proof of concept. A **pretrained** image model runs through **ExecuTorch** on a
**Raspberry Pi** and sorts the organisers' images into the organisers' own categories (for example Wet / Dry
or Recyclable / Non-Recyclable). There is **no training and no cloud**.

## Core contribution: Confidence-Weighted Ontology Mapper
ImageNet models predict fine-grained classes ("banana", "water bottle"), not sustainability labels. The
mapper:
1. applies softmax,
2. keeps the top-k classes,
3. sums their probability per category using a JSON taxonomy,
4. picks the best category, and
5. flags low-confidence images (score below τ_conf = 0.35, or margin below τ_margin = 0.10).

It also logs the probability that maps to no category. Typos in the taxonomy fail loudly.

## Problem framing
Mixed waste lowers the value of dry recyclables at Material Recovery Facilities, and contaminated batches
are sorted by hand. Basement MRFs, hostel messes and apartment collection points often have no Wi-Fi, so
on-device inference matters.

## Plan in the proposal
- **Ahead of time, on a laptop:** `torch.export` → PT2E INT8 (`XNNPACKQuantizer`, per-channel) →
  `to_edge_transform_and_lower` (`XnnpackPartitioner`) → `.pte`. Calibrate on 50–100 non-test images.
- **On the Pi:** one Python runner that loads the `.pte` once, does 5 warm-ups, times `execute()` with
  `time.perf_counter`, and writes `predictions.csv` and `benchmark.json` (median/p95 latency, `.pte` size,
  peak RSS from `VmHWM`).
- **Report:** per-image results table, accuracy with REVIEW counted wrong plus accuracy on accepted images,
  an FP32 vs INT8 vs top-1 ablation, and two annotated sample outputs.
- **Models:** MobileNetV3-Small (primary), MobileNetV2 (backup), YOLOv8n (multi-item fallback), and a small
  CLIP encoder (stretch goal: zero-shot with prompts in the organisers' labels).
- **Risks:** ExecuTorch install on the Pi, INT8 accuracy collapse, objects missing from ImageNet,
  preprocessing mismatch, thermal throttling, tuning on the test set.
- **Pitch:** a 2-minute scenario at basement MRFs and hostel messes for sanitation workers, MRF operators,
  managers and residents.

## What changed during the build
- MobileNetV3-Small INT8 collapsed, so MobileNetV2 INT8 became the original default, as the risk plan said.
- The proposal's stretch goal, zero-shot CLIP (MobileCLIP2-S0), turned out to be the most accurate
  configuration on an honest held-out benchmark. It's now the recommended mode, with MobileNetV2 INT8 kept
  as the fast fallback. See [`benchmarks/LEADERBOARD.md`](../benchmarks/LEADERBOARD.md).
- Low confidence is now a flag next to a forced decision, rather than replacing the answer with REVIEW.
  `--abstain` keeps the original behaviour.
