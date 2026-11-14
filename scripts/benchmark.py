#!/usr/bin/env python3
"""Benchmark a mode (or a single .pte) on the honest TUNE / TEST splits.

    python scripts/download_benchmark.py                       # once: get the images
    python scripts/benchmark.py --mode fast --labelset wet_dry --split tune
    python scripts/benchmark.py --mode benchmarks/configs/resnet50_int8.json --labelset recyclable --split test
    python scripts/benchmark.py --mode recommended --labelset wet_dry --split test --limit 20   # CI subset

Rules: TUNE is for choosing taxonomy edits, thresholds and ensemble weights. TEST is for reporting
only - run it after the configuration is frozen.

Writes benchmarks/results/<machine>/<config>__<labelset>__<split>[__limN].json with:
forced-decision accuracy, per-class accuracy, confusion matrix, per-source-class accuracy,
low-confidence flag rate, accuracy on confident predictions, accuracy with REVIEW,
median / p95 latency (sum of execute() over all models x views), model size, peak RSS.
Run each configuration in its own process (this script) so peak RSS is per configuration.
With --dump-raw the raw model outputs are cached in benchmarks/cache/ for scripts/tune.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap

_bootstrap.ensure(("numpy", "PIL", "torch", "executorch"))

import numpy as np  # noqa: E402

from drybin.mapper import REVIEW, load_taxonomy  # noqa: E402
from drybin.pipeline import Pipeline, load_mode, single_model_mode  # noqa: E402
from drybin.telemetry import current_rss_mb, peak_rss_mb, pct, platform_info  # noqa: E402

ROOT = _bootstrap.ROOT
BENCH = ROOT / "benchmarks"
IMAGES = BENCH / "data" / "images"


def machine_tag() -> str:
    info = platform_info()
    m = info["machine"].lower()
    if info.get("device_model", "").lower().startswith("raspberry pi"):
        return "raspberry-pi"
    if __import__("os").environ.get("GITHUB_ACTIONS"):
        return f"ci-{'arm64' if m in ('aarch64', 'arm64') else 'x86_64'}"
    return f"{info['system'].lower()}-{m}"


def read_split(labelset: str, split: str, limit: int | None) -> list[dict]:
    path = BENCH / "splits" / f"{labelset}_{split}.csv"
    rows = list(csv.DictReader(open(path, newline="")))
    if limit:   # stratified subset: first `limit` per label, interleaving source classes
        by_label = defaultdict(lambda: defaultdict(list))
        for r in rows:
            by_label[r["label"]][r["source_class"] + r["dataset"]].append(r)
        out = []
        for lab, groups in by_label.items():
            picked, i = [], 0
            while len(picked) < limit and any(i < len(g) for g in groups.values()):
                for g in groups.values():
                    if i < len(g) and len(picked) < limit:
                        picked.append(g[i])
                i += 1
            out += picked
        rows = out
    missing = [r["filename"] for r in rows if not (IMAGES / r["filename"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} benchmark images missing (e.g. {missing[0]}). "
                         "Run: python scripts/download_benchmark.py")
    return rows


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--mode", help="mode name (modes/) or path to a mode/config JSON")
    g.add_argument("--pte", help="single ImageNet .pte")
    ap.add_argument("--labelset", required=True, choices=["wet_dry", "recyclable"])
    ap.add_argument("--split", required=True, choices=["tune", "test"])
    ap.add_argument("--taxonomy", help="default: taxonomies/<labelset>.json")
    ap.add_argument("--limit", type=int, help="only the first N images per label (CI smoke subset)")
    ap.add_argument("--name", help="config name in the results (default: mode name)")
    ap.add_argument("--abstain", action="store_true", help="REVIEW instead of best category when low-conf")
    ap.add_argument("--dump-raw", action="store_true", help="cache raw model outputs for scripts/tune.py")
    ap.add_argument("--out-dir", default=str(BENCH / "results"))
    a = ap.parse_args()

    rss0 = current_rss_mb()
    rows = read_split(a.labelset, a.split, a.limit)
    tax = load_taxonomy(a.taxonomy or ROOT / "taxonomies" / f"{a.labelset}.json")
    mode = single_model_mode(a.pte) if a.pte else load_mode(a.mode)
    name = a.name or mode.get("name") or Path(a.mode or a.pte).stem
    t0 = time.perf_counter()
    pipe = Pipeline(mode, tax, abstain=a.abstain)
    load_ms = (time.perf_counter() - t0) * 1000
    pipe.warmup(5)

    preds, infer, e2e, raw = [], [], [], defaultdict(list)
    for r in rows:
        t = time.perf_counter()
        res = pipe.classify(IMAGES / r["filename"], keep_raw=a.dump_raw)
        e2e.append((time.perf_counter() - t) * 1000)
        infer.append(res.infer_ms)
        if a.dump_raw:
            for pte, outs in res.raw.items():
                raw[pte].append(np.stack(outs))
        truth = tax.canonical(r["label"])
        preds.append({"file": r["filename"], "truth": truth, "pred": res.label, "best": res.best_category,
                      "low": int(res.low_confidence), "conf": round(res.confidence, 4),
                      "src": f"{r['dataset']}/{r['source_class']}", "top1": res.top1_baseline})
    peak, peak_src = peak_rss_mb()

    n = len(preds)
    forced = sum(p["best"] == p["truth"] for p in preds)
    conf = [p for p in preds if not p["low"]]
    conf_ok = sum(p["best"] == p["truth"] for p in conf)
    labels = tax.labels
    cm = {t: {p: 0 for p in labels} for t in labels}
    for p in preds:
        cm[p["truth"]][p["best"]] += 1
    per_class = {l: round(cm[l][l] / max(1, sum(cm[l].values())), 4) for l in labels}
    src_tot, src_ok = Counter(), Counter()
    for p in preds:
        src_tot[p["src"]] += 1
        src_ok[p["src"]] += p["best"] == p["truth"]
    base = None
    if all(p["top1"] is not None for p in preds):
        base = round(sum(p["top1"] == p["truth"] for p in preds) / n, 4)

    from importlib.metadata import version
    import torch
    result = {
        "config": name, "mode": mode, "labelset": a.labelset, "split": a.split, "limit": a.limit,
        "taxonomy": tax.name, "n": n, "abstain": a.abstain,
        "forced_accuracy": round(forced / n, 4), "forced_correct": forced,
        "balanced_accuracy": round(float(np.mean(list(per_class.values()))), 4),
        "per_class_accuracy": per_class, "confusion_matrix": cm,
        "flag_rate": round((n - len(conf)) / n, 4),
        "confident_accuracy": round(conf_ok / len(conf), 4) if conf else None,
        "abstain_accuracy": round(conf_ok / n, 4),
        "top1_baseline_accuracy": base,
        "per_source_accuracy": {k: round(src_ok[k] / src_tot[k], 4) for k in sorted(src_tot)},
        "latency_ms": {"median": round(pct(infer, 50), 3), "p95": round(pct(infer, 95), 3),
                       "mean": round(float(np.mean(infer)), 3)},
        "e2e_ms": {"median": round(pct(e2e, 50), 3), "p95": round(pct(e2e, 95), 3)},
        "model_files": [m.pte.name for m in pipe.models],
        "model_size_mb": round(pipe.size_bytes / 1e6, 3),
        "views": list(pipe.views),
        "peak_rss_mb": round(peak, 1) if peak else None, "peak_rss_source": peak_src,
        "rss_before_load_mb": rss0, "model_load_ms": round(load_ms, 1),
        "machine": machine_tag(), "platform": platform_info(),
        "versions": {"executorch": version("executorch"), "torch": torch.__version__},
        "threads": torch.get_num_threads(), "python": platform.python_version(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "predictions": preds,
    }
    out_dir = Path(a.out_dir) / result["machine"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{slug(name)}__{a.labelset}__{a.split}" + (f"__lim{a.limit}" if a.limit else "") + \
            ("__abstain" if a.abstain else "") + ".json"
    (out_dir / fname).write_text(json.dumps(result, indent=1) + "\n")

    if a.dump_raw:
        cache = BENCH / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        for pte, arrs in raw.items():
            np.savez_compressed(cache / f"{Path(pte).stem}__{'-'.join(pipe.views)}__{a.labelset}_{a.split}.npz",
                                out=np.stack(arrs), files=np.array([r["filename"] for r in rows]))

    print(f"{name:28s} {a.labelset}/{a.split} n={n}: forced {100 * forced / n:5.1f}%  "
          f"balanced {100 * result['balanced_accuracy']:5.1f}%  per-class {per_class}  "
          f"flag {100 * result['flag_rate']:4.1f}%  confident {100 * (result['confident_accuracy'] or 0):5.1f}%  "
          f"| median {result['latency_ms']['median']:.1f} ms p95 {result['latency_ms']['p95']:.1f} | "
          f"{result['model_size_mb']:.1f} MB | RSS {result['peak_rss_mb']} MB"
          + (f" | top-1 baseline {100 * base:.1f}%" if base is not None else ""))
    print(f"-> {out_dir / fname}")
    _ = REVIEW


if __name__ == "__main__":
    main()
