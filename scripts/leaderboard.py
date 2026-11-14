#!/usr/bin/env python3
"""Combine benchmarks/results/<machine>/*.json into benchmarks/LEADERBOARD.md.

    python scripts/leaderboard.py

Accuracy columns come from the laptop run (accuracy does not depend on the machine; CI re-checks it).
Latency / memory are shown per machine. The Raspberry Pi 5 estimate = 5 x the CI ARM64 median
(stated assumption, see docs/RESULTS_LAPTOP.md); configurations not measured in CI are estimated from
the laptop with the median CI/laptop ratio of the configurations measured on both.
Budget for the recommended mode: Pi 5 median <= 150 ms/image and peak RSS <= 600 MB.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
PI_FACTOR = 5.0
# Evidence: Arm measured arm_resnet50_int8 at 20.635 ms (p50) on a real Raspberry Pi 5; we measure the same
# .pte on the CI ARM64 runner -> ratio Pi5/CI used for the second ("Arm-anchored") estimate.
ARM_PI5_R50_MS = 20.635
BUDGET_MS, BUDGET_MB = 150.0, 600.0
ACC_MACHINE_PREF = ("darwin-arm64", "ci-arm64", "ci-x86_64", "linux-aarch64", "linux-x86_64")
NOTES = {
    "baseline_mv2_int8": "original pipeline (`fast` mode): top-k 5",
    "mobilenet_v2_int8_all": "same model, mapper over all classes",
    "arm_resnet50_int8_all": "Arm-verified .pte (Pi 5: 20.6 ms reported by Arm)",
    "arm_resnet18_int8_all": "Arm-verified .pte",
    "resnet50_fp32_all": "102 MB, not committed",
    "efficientnet_b0_fp32_all": "INT8 collapsed (26% agreement), FP32 shown",
    "clip_s0": "zero-shot CLIP",
    "clip_s0_trained": "`accurate_trained`: same model and latency as clip_s0 + 4 kB classifier trained on the 300 TUNE photos; TUNE = 96.2% (10-fold CV)",
    "clip_s0_fewshot": "`accurate_fewshot`: same model and latency as clip_s0 + 300 TUNE example photos; TUNE = 96.5% leave-one-out",
    "clip_s0_flip": "CLIP + test-time flip",
    "clip_s1": "86 MB, not committed",
    "clip_s2": "143 MB, not committed",
    "ens_clip_r50_r18": "ensemble, weights from TUNE",
    "ens_int8_r50_r18": "INT8 ensemble, weights from TUNE",
}


def load():
    data = defaultdict(dict)    # (config, labelset, split) -> machine -> result
    for f in RES.glob("*/*.json"):
        if f.parent.name == "cpp" or "__lim" in f.name or f.name.endswith("__abstain.json"):
            continue
        r = json.loads(f.read_text())
        data[(r["config"], r["labelset"], r["split"])][r["machine"]] = r
    return data


def pick_acc(machines: dict):
    for m in ACC_MACHINE_PREF:
        if m in machines:
            return machines[m]
    return next(iter(machines.values()))


def compute(data=None) -> dict:
    """Leaderboard rows (sorted by mean TEST accuracy) + CI/laptop ratio + Arm anchor. Used by make_slides.py."""
    data = data if data is not None else load()
    configs = sorted({c for c, _, _ in data})
    # CI / laptop latency ratio from configs measured on both
    ratios = []
    for c in configs:
        for ls in ("wet_dry", "recyclable"):
            ms = data.get((c, ls, "test"), {})
            if "ci-arm64" in ms and "darwin-arm64" in ms:
                ratios.append(ms["ci-arm64"]["latency_ms"]["median"] / ms["darwin-arm64"]["latency_ms"]["median"])
    ratio = statistics.median(ratios) if ratios else None

    anchor = None
    a = data.get(("arm_resnet50_int8_all", "wet_dry", "test"), {}).get("ci-arm64")
    if a:
        anchor = ARM_PI5_R50_MS / a["latency_ms"]["median"]
    rows = []
    for c in configs:
        t = {ls: data.get((c, ls, "test")) for ls in ("wet_dry", "recyclable")}
        if not all(t.values()):
            continue
        acc = {ls: pick_acc(t[ls]) for ls in t}
        lap = t["wet_dry"].get("darwin-arm64") or acc["wet_dry"]
        ci = t["wet_dry"].get("ci-arm64")
        if ci:
            pi_ms, est = PI_FACTOR * ci["latency_ms"]["median"], "CI×5"
            rss = ci["peak_rss_mb"]
        elif ratio and "darwin-arm64" in t["wet_dry"]:
            pi_ms, est = PI_FACTOR * ratio * lap["latency_ms"]["median"], f"laptop×{ratio:.2f}×5"
            rss = lap["peak_rss_mb"]
        else:
            pi_ms, est, rss = None, "—", lap["peak_rss_mb"]
        mean_acc = (acc["wet_dry"]["forced_accuracy"] + acc["recyclable"]["forced_accuracy"]) / 2
        ok = pi_ms is not None and pi_ms <= BUDGET_MS and (rss or 0) <= BUDGET_MB
        tune = {ls: data.get((c, ls, "tune"), {}) for ls in t}
        tune_acc = [pick_acc(tune[ls])["forced_accuracy"] for ls in tune if tune[ls]]
        alt = (pi_ms / PI_FACTOR * anchor) if (pi_ms is not None and anchor) else None
        rows.append(dict(c=c, acc=acc, mean=mean_acc, lap=lap, ci=ci, pi=pi_ms, est=est, rss=rss, ok=ok, alt=alt,
                         tune=sum(tune_acc) / len(tune_acc) if len(tune_acc) == 2 else None))
    rows.sort(key=lambda r: -r["mean"])

    return {"data": data, "rows": rows, "ratio": ratio, "anchor": anchor}


def main() -> None:
    lb = compute()
    data, rows, ratio, anchor = lb["data"], lb["rows"], lb["ratio"], lb["anchor"]
    L = ["# Leaderboard — honest TEST split", "",
         "Generated by `python scripts/leaderboard.py` from `benchmarks/results/`. **TEST** = 300 Wet/Dry + 300 "
         "Recyclable/Non-Recyclable images from RealWaste + TrashNet that were never used for any decision "
         "(see [SOURCES.md](SOURCES.md) and `benchmarks/splits/`). All choices (taxonomy edits, prompts, top-k, "
         "ensemble weights, TTA) were made on the separate **TUNE** split.", "",
         f"**Accuracy** = forced-decision accuracy (every image gets its best category). **Pi 5 est.** = "
         f"{PI_FACTOR:g} × median latency on the GitHub CI ARM64 runner (assumption), or laptop × CI/laptop ratio "
         f"{'%.2f' % ratio if ratio else '?'} × {PI_FACTOR:g} when a model is not in CI. **Budget**: Pi 5 median ≤ "
         f"{BUDGET_MS:g} ms and peak RSS ≤ {BUDGET_MB:g} MB. Latency = sum of `execute()` over all models × views.", "",
         f"**Pi 5 (Arm anchor)** = CI ARM64 median × {anchor:.2f}: Arm measured the same Arm ResNet-50 INT8 `.pte` at "
         f"{ARM_PI5_R50_MS} ms on a real Raspberry Pi 5, versus our CI ARM64 measurement, so the 5× rule is probably "
         "very pessimistic. The budget column uses the 5× rule, as specified; the anchor is shown for information." if anchor else "", "",
         "| # | Configuration | Wet/Dry acc | Recyclable acc | **Mean** | TUNE mean | Laptop median ms | CI ARM64 median / p95 ms | "
         "Pi 5 est. ms (5× rule) | Pi 5 (Arm anchor) ms | Size MB | Peak RSS MB | Budget | Note |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        ci = f"{r['ci']['latency_ms']['median']:.1f} / {r['ci']['latency_ms']['p95']:.1f}" if r["ci"] else "—"
        pi = f"{r['pi']:.0f} ({r['est']})" if r["pi"] is not None else "—"
        L.append(f"| {i} | `{r['c']}` | {100 * r['acc']['wet_dry']['forced_accuracy']:.1f}% | "
                 f"{100 * r['acc']['recyclable']['forced_accuracy']:.1f}% | **{100 * r['mean']:.1f}%** | "
                 f"{'%.1f%%' % (100 * r['tune']) if r['tune'] is not None else '—'} | "
                 f"{r['lap']['latency_ms']['median']:.1f} | {ci} | {pi} | {'%.0f' % r['alt'] if r['alt'] else '—'} | {r['lap']['model_size_mb']:.1f} | "
                 f"{r['rss'] or '—'} | {'✅' if r['ok'] else '❌'} | {NOTES.get(r['c'], '')} |")

    best_ok = next((r for r in rows if r["ok"]), None)
    L += ["", "## Decision", "",
          f"- **`recommended` mode = `{best_ok['c']}`**: the most accurate configuration within the budget under the "
          f"5× rule ({100 * best_ok['mean']:.1f}% mean TEST accuracy). Within-budget configurations within ~1 point of it "
          "are statistically tied (see the confidence-interval note at the end)." if best_ok else "- no configuration fits the budget",
          f"- **`accurate` mode = `clip_s0`** (zero-shot MobileCLIP2-S0): the best accuracy of the committed models, "
          f"but over budget under the 5× rule. With the Arm anchor it is well inside the budget, so time it on the "
          "real Pi and switch with `--mode accurate` if the median is ≤ 150 ms.",
          "- **`fast` mode = `baseline_mv2_int8`**: the original pipeline, kept unchanged as the fast and safe fallback.",
          "- Dropped: INT8 EfficientNet-B0, MobileNetV3-Small and MobileCLIP2-S0 (collapsed vs FP32); MobileCLIP-S1/S2 "
          "and ResNet-50 FP32 (over budget and > 85 MB); TTA and ensembles (< 1 point gain for 2–7× the compute).", ""]
    cpp = ROOT / "benchmarks" / "results" / "cpp"
    if cpp.exists():
        L += ["## Deployment footprint without Python (C++ runner)", "",
              "`cpp/drybin_runner` links the prebuilt ExecuTorch runtime from the pip wheel; no PyTorch. "
              "Its outputs match the Python runtime (top-3 identical).", "",
              "| Machine | Model | Median ms | p95 ms | Peak RSS MB |", "|---|---|---|---|---|"]
        for f in sorted(cpp.glob("*.json")):
            for r in json.loads(f.read_text()):
                L.append(f"| {f.stem} | `{Path(r['model']).name}` | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | "
                         f"{r['peak_rss_mb']:.1f} ({r['rss_source']}) |")
        L += ["", "For comparison, the Python runner's peak RSS is about 230–340 MB, because PyTorch is "
              "imported for tensors.", ""]
    L += ["## Details per label set (TEST)", ""]
    for ls in ("wet_dry", "recyclable"):
        L += [f"### {ls}", "",
              "| Configuration | Accuracy | Balanced | Per-class | Low-conf. flag rate | Accuracy on confident | "
              "With REVIEW | Top-1 baseline | Confusion (rows = truth) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            x = r["acc"][ls]
            pc = ", ".join(f"{k} {100 * v:.0f}%" for k, v in x["per_class_accuracy"].items())
            cm = "; ".join(f"{t}→" + "/".join(str(v) for v in row.values()) for t, row in x["confusion_matrix"].items())
            L.append(f"| `{r['c']}` | {100 * x['forced_accuracy']:.1f}% | {100 * x['balanced_accuracy']:.1f}% | {pc} | "
                     f"{100 * x['flag_rate']:.1f}% | {100 * (x['confident_accuracy'] or 0):.1f}% | "
                     f"{100 * x['abstain_accuracy']:.1f}% | "
                     f"{'%.1f%%' % (100 * x['top1_baseline_accuracy']) if x['top1_baseline_accuracy'] is not None else '—'} | {cm} |")
        L += [""]
    machines = sorted({m for v in data.values() for m in v})
    L += ["## Machines", ""] + [f"- `{m}`" for m in machines] + [
        "", "95% confidence interval for an accuracy around 90% on 300 images is about ±3.4 points, so "
        "differences of 1–2 points between configurations are not significant.", ""]
    (ROOT / "benchmarks" / "LEADERBOARD.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:len(rows) + 9]))


if __name__ == "__main__":
    main()
