#!/usr/bin/env python3
"""Dry-Bin Guard runner: classify a folder of images with ExecuTorch (laptop AND Pi).

    # recommended mode (see modes/), forced decision + low_confidence flag
    python scripts/run_triage.py --mode recommended --images samples/images \
        --labels samples/labels.csv --taxonomy taxonomies/wet_dry.json --out outputs/run1

    # a single ImageNet .pte (the original behaviour, e.g. the fast/safe fallback)
    python scripts/run_triage.py --pte models/mobilenet_v2_int8.pte --images ... --out ...

    # old behaviour: replace low-confidence answers with REVIEW
    python scripts/run_triage.py --mode fast --abstain ...

What it does:
  * loads every .pte of the mode ONCE with the ExecuTorch Python runtime (XNNPACK delegate)
  * 5 warm-up runs per model (not timed), then per image:
      preprocess (+TTA views) -> execute() [timed, perf_counter] -> softmax -> mapper / CLIP -> fuse
  * writes <out>/predictions.csv  (one row per image; `pred` = best category, `low_confidence` flag)
          <out>/benchmark.json    (latency median/p95, .pte size, peak RSS, platform, versions)
  * also records the naive top-1 argmax baseline (first ImageNet model) for comparison

--labels is optional (CSV: filename,label). Without it you still get predictions + timings.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import _bootstrap

_bootstrap.ensure(("numpy", "PIL", "torch", "executorch"))

import numpy as np  # noqa: E402

from drybin.mapper import REVIEW, load_taxonomy  # noqa: E402
from drybin.pipeline import ModeError, Pipeline, load_mode, single_model_mode  # noqa: E402
from drybin.preprocess import list_images  # noqa: E402
from drybin.telemetry import current_rss_mb, peak_rss_mb, pct, platform_info, read_labels  # noqa: E402

WARMUP = 5


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pte", help="single ImageNet ExecuTorch program, e.g. models/mobilenet_v2_int8.pte")
    g.add_argument("--mode", help="mode name in modes/ (recommended, fast, ...) or path to a mode JSON")
    ap.add_argument("--images", required=True, help="folder of images")
    ap.add_argument("--labels", help="optional CSV filename,label (ground truth)")
    ap.add_argument("--taxonomy", default=str(_bootstrap.ROOT / "taxonomies" / "wet_dry.json"))
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--abstain", action="store_true",
                    help="old behaviour: output REVIEW instead of the best category when low-confidence")
    ap.add_argument("--top-k", type=int, default=None, help="override the taxonomy's top_k")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    t_start = time.perf_counter()
    rss_before_mb = current_rss_mb()            # Python + numpy + PIL, before torch/executorch
    img_dir, out = Path(a.images), Path(a.out)
    if a.pte and not Path(a.pte).exists():
        sys.exit(f"--pte {a.pte} not found")
    if not img_dir.is_dir():
        sys.exit(f"--images {img_dir} is not a folder")
    tax = load_taxonomy(a.taxonomy)             # fails loudly on unknown keywords
    images = list_images(img_dir)
    if not images:
        sys.exit(f"no images found in {img_dir}")
    labels = read_labels(Path(a.labels)) if a.labels else {}
    if a.labels:
        unknown = sorted({l for l in labels.values() if tax.canonical(l) is None})
        if unknown:
            sys.exit(f"Labels {unknown} in {a.labels} are not in taxonomy {tax.labels}. "
                     "Pick/make a taxonomy whose 'labels' match (see README: new taxonomy).")
        missing = [p.name for p in images if p.name not in labels]
        if missing:
            print(f"WARNING: {len(missing)} image(s) have no label: {missing[:5]}...", file=sys.stderr)

    import torch
    from importlib.metadata import version
    rss_after_import_mb = current_rss_mb()

    try:
        mode = single_model_mode(a.pte) if a.pte else load_mode(a.mode)
        if a.top_k:
            mode["top_k"] = a.top_k
        t0 = time.perf_counter()
        pipe = Pipeline(mode, tax, abstain=a.abstain)
    except ModeError as e:
        sys.exit(f"ERROR: {e}")
    load_ms = (time.perf_counter() - t0) * 1000
    rss_after_load_mb = current_rss_mb()
    pipe.warmup(WARMUP)

    rows, infer_ms, pre_ms, e2e_ms = [], [], [], []
    model_files = ", ".join(m.pte.name for m in pipe.models)
    if not a.quiet:
        print(f"Mode {pipe.name} [{model_files}] views={list(pipe.views)}  |  taxonomy {tax.name} "
              f"{tax.labels}  |  {len(images)} images{'  |  abstain' if a.abstain else ''}")
        print(f"{'#':>3} {'image':24s} {'truth':14s} {'pred':14s} {'conf':>5s} {'low':>3s} {'ms':>7s}  top class")
    for n, path in enumerate(images, 1):
        t_img = time.perf_counter()
        r = pipe.classify(path)
        t_end = time.perf_counter()
        infer_ms.append(r.infer_ms)
        pre_ms.append(r.preprocess_ms)
        e2e_ms.append((t_end - t_img) * 1000)
        truth_raw = labels.get(path.name, "")
        truth = (tax.canonical(truth_raw) or truth_raw) if truth_raw else ""
        top = r.topk[0] if r.topk else ("", 0.0)
        rows.append({
            "image": path.name,
            "truth": truth,
            "pred": r.label,
            "correct": "" if not truth else int(r.label == truth),
            "low_confidence": int(r.low_confidence),
            "best_category": r.best_category,
            "confidence": round(r.confidence, 4),
            "margin": round(r.margin, 4),
            "unmapped_mass": round(r.unmapped_mass, 4),
            **{f"score_{lab}": round(r.scores[lab], 4) for lab in tax.labels},
            "top1_class": top[0],
            "top1_prob": round(top[1], 4),
            "top3": " | ".join(f"{nm} {p:.2f}" for nm, p in r.topk[:3]),
            "baseline_top1_pred": r.top1_baseline or "",
            "baseline_correct": "" if not truth or r.top1_baseline is None else int(r.top1_baseline == truth),
            "review_reason": r.reason,
            "infer_ms": round(r.infer_ms, 3),
            "preprocess_ms": round(r.preprocess_ms, 3),
            "e2e_ms": round((t_end - t_img) * 1000, 3),
        })
        if not a.quiet:
            print(f"{n:3d} {path.name[:24]:24s} {truth[:14]:14s} {r.label[:14]:14s} "
                  f"{r.confidence:5.2f} {'!' if r.low_confidence else '':>3s} {r.infer_ms:7.2f}  "
                  f"{top[0]} ({top[1]:.2f})")

    total_s = time.perf_counter() - t_start
    peak, peak_src = peak_rss_mb()

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    labelled = [r for r in rows if r["truth"]]
    acc = None
    if labelled:
        n = len(labelled)
        correct = sum(r["correct"] for r in labelled)
        confident = [r for r in labelled if not r["low_confidence"]]
        conf_ok = sum(int(r["best_category"] == r["truth"]) for r in confident)
        forced_ok = sum(int(r["best_category"] == r["truth"]) for r in labelled)
        has_base = all(r["baseline_correct"] != "" for r in labelled)
        acc = {
            "correct": correct, "total": n, "accuracy": round(correct / n, 4),
            "forced_correct": forced_ok, "forced_accuracy": round(forced_ok / n, 4),
            "low_confidence": n - len(confident), "flag_rate": round((n - len(confident)) / n, 4),
            "confident_correct": conf_ok, "confident_total": len(confident),
            "confident_accuracy": round(conf_ok / len(confident), 4) if confident else None,
            "abstain_correct": conf_ok, "abstain_accuracy": round(conf_ok / n, 4),
            # backwards-compatible names (REVIEW semantics)
            "review": n - len(confident), "abstain_rate": round((n - len(confident)) / n, 4),
            "accepted_correct": conf_ok, "accepted_total": len(confident),
            "accuracy_on_accepted": round(conf_ok / len(confident), 4) if confident else None,
            "baseline_top1_correct": sum(r["baseline_correct"] for r in labelled) if has_base else None,
            "baseline_top1_accuracy": round(sum(r["baseline_correct"] for r in labelled) / n, 4) if has_base else None,
        }
    bench = {
        "mode": pipe.name,
        "model_file": pipe.models[0].pte.name if len(pipe.models) == 1 else f"{pipe.name} ({model_files})",
        "model_files": [m.pte.name for m in pipe.models],
        "views": list(pipe.views),
        "abstain": a.abstain,
        "images_dir": str(img_dir.resolve()),
        "labels_file": str(Path(a.labels).resolve()) if a.labels else None,
        "model_size_bytes": pipe.size_bytes,
        "model_size_mb": round(pipe.size_bytes / 1e6, 3),
        "taxonomy": tax.name, "labels": tax.labels, "top_k": pipe.top_k,
        "tau_conf": pipe.tau_conf, "tau_margin": pipe.tau_margin,
        "num_images": len(rows), "num_labelled": len(labelled), "warmup_runs": WARMUP,
        "latency_ms": {  # sum of execute() over all models x views, after warm-up
            "median": round(pct(infer_ms, 50), 3), "p95": round(pct(infer_ms, 95), 3),
            "mean": round(float(np.mean(infer_ms)), 3), "min": round(min(infer_ms), 3),
            "max": round(max(infer_ms), 3)},
        "preprocess_ms_median": round(pct(pre_ms, 50), 3),
        "per_image_e2e_ms": {"median": round(pct(e2e_ms, 50), 3), "p95": round(pct(e2e_ms, 95), 3)},
        "model_load_ms": round(load_ms, 2),
        "total_run_s": round(total_s, 3),
        "memory_mb": {
            "peak_rss": round(peak, 1) if peak else None, "peak_rss_source": peak_src,
            "rss_before_torch_import": round(rss_before_mb, 1) if rss_before_mb else None,
            "rss_after_torch_import": round(rss_after_import_mb, 1) if rss_after_import_mb else None,
            "rss_after_model_load": round(rss_after_load_mb, 1) if rss_after_load_mb else None,
        },
        "accuracy": acc,
        "platform": platform_info(),
        "versions": {"executorch": version("executorch"), "torch": torch.__version__,
                     "numpy": np.__version__},
        "threads": torch.get_num_threads(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "benchmark.json").write_text(json.dumps(bench, indent=2) + "\n")

    if not a.quiet:
        lat = bench["latency_ms"]
        print(f"\nlatency (execute only, all models x views): median {lat['median']:.2f} ms, p95 {lat['p95']:.2f} ms"
              f" | .pte {bench['model_size_mb']:.2f} MB | peak RSS {bench['memory_mb']['peak_rss']} MB")
        if acc:
            print(f"accuracy {acc['forced_correct']}/{acc['total']} = {100 * acc['forced_accuracy']:.1f}% (forced decision)"
                  f" | low-confidence {acc['low_confidence']} | confident {acc['confident_correct']}/"
                  f"{acc['confident_total']}" + (f" | with --abstain (REVIEW = wrong) {acc['correct']}/{acc['total']}"
                                                 if a.abstain else ""))
        print(f"wrote {out / 'predictions.csv'} and {out / 'benchmark.json'}")
    _ = REVIEW


if __name__ == "__main__":
    main()
