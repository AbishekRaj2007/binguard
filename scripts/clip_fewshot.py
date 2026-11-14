#!/usr/bin/env python3
"""Few-shot CLIP: labelled example photos as a second opinion next to the text prompts (no training).

    # 1. build the example set from any labelled folder (works on the laptop AND on the Pi)
    python scripts/clip_fewshot.py build --images DIR --labels CSV --taxonomy taxonomies/wet_dry.json
    # ... or from the benchmark TUNE split (what the committed example sets are made from)
    python scripts/clip_fewshot.py build --labelset wet_dry
    # 2. choose alpha / beta / k on TUNE with leave-one-out (each image is left out of its own vote)
    python scripts/clip_fewshot.py tune --labelset wet_dry recyclable

Writes taxonomies/clip/<taxonomy>__<clip_id>__fewshot.npz: one L2-normalised CLIP image embedding
per example photo, plus its label. A mode turns it on with a "fewshot" block in its clip branch:

    {"kind": "clip", "pte": "models/mobileclip2_s0_fp32.pte",
     "fewshot": {"alpha": 0.5, "beta": 5.0, "k": 0}}

score = (1 - alpha) * zero-shot text score + alpha * example vote, where every example votes for its
label with weight exp(-beta * (1 - cosine)) (k > 0: only the k nearest examples vote). The model
weights never change: the examples are just stored embeddings, compared with one matrix product.
"""
from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import _bootstrap

_bootstrap.ensure(("numpy", "PIL", "torch", "executorch"))

import numpy as np  # noqa: E402

from drybin.mapper import load_taxonomy  # noqa: E402
from drybin.pipeline import Pipeline, fewshot_path, fewshot_scores, load_model  # noqa: E402
from drybin.preprocess import list_images, load_rgb, preprocess_views  # noqa: E402
from drybin.telemetry import read_labels  # noqa: E402

ROOT = _bootstrap.ROOT
BENCH = ROOT / "benchmarks"
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
BETAS = (1.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0)
KS = (0, 1, 5, 10, 20, 50)


def clip_pte(clip_id: str) -> Path:
    return ROOT / "models" / f"{clip_id}_fp32.pte"


def embed(paths: list[Path], clip_id: str) -> np.ndarray:
    m = load_model(clip_pte(clip_id))
    out = []
    for i, p in enumerate(paths, 1):
        y, _ = m.run(preprocess_views(load_rgb(p), m.spec, ("orig",))[0])
        out.append(y / np.linalg.norm(y))
        if i % 50 == 0:
            print(f"  embedded {i}/{len(paths)}", flush=True)
    return np.stack(out).astype(np.float32)


def split_rows(labelset: str, split: str = "tune") -> list[dict]:
    return list(csv.DictReader(open(BENCH / "splits" / f"{labelset}_{split}.csv", newline="")))


def cmd_build(a) -> None:
    if a.labelset:
        tax = load_taxonomy(a.taxonomy or ROOT / "taxonomies" / f"{a.labelset}.json")
        rows = split_rows(a.labelset, "tune")       # never TEST: TEST is for reporting only
        paths = [BENCH / "data" / "images" / r["filename"] for r in rows]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"{len(missing)} TUNE images missing. Run: python scripts/download_benchmark.py")
        files, raw_labels = [r["filename"] for r in rows], [r["label"] for r in rows]
        source = f"benchmark {a.labelset} TUNE split"
    else:
        if not (a.images and a.labels):
            raise SystemExit("give --labelset, or --images DIR and --labels CSV")
        tax = load_taxonomy(a.taxonomy or ROOT / "taxonomies" / "wet_dry.json")
        labels = read_labels(Path(a.labels))
        paths = [p for p in list_images(a.images) if p.name in labels]
        if not paths:
            raise SystemExit(f"no image in {a.images} has a label in {a.labels}")
        files, raw_labels = [p.name for p in paths], [labels[p.name] for p in paths]
        source = f"{Path(a.images).resolve()}"
    canon = [tax.canonical(l) for l in raw_labels]
    bad = sorted({l for l, c in zip(raw_labels, canon) if c is None})
    if bad:
        raise SystemExit(f"labels {bad} are not in taxonomy {tax.labels}")
    counts = {l: canon.count(l) for l in tax.labels}
    if min(counts.values()) == 0:
        raise SystemExit(f"every label needs at least one example photo, got {counts}")
    print(f"embedding {len(paths)} example photos with {a.clip_id} ({counts})")
    emb = embed(paths, a.clip_id)
    out = Path(a.out) if a.out else fewshot_path(tax, a.clip_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, emb=emb.astype(np.float16), label_idx=np.array([tax.labels.index(c) for c in canon]),
                        labels=np.array(tax.labels), files=np.array(files), source=np.array(source))
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")


def loo_accuracy(text_scores: np.ndarray, emb: np.ndarray, idx: np.ndarray, truth: np.ndarray,
                 alpha: float, beta: float, k: int) -> float:
    n_labels = text_scores.shape[1]
    ok = 0
    for i in range(len(emb)):
        s = text_scores[i]
        if alpha > 0:
            s = (1 - alpha) * s + alpha * fewshot_scores(emb[i].astype(np.float64), emb, idx, n_labels,
                                                         beta, k, exclude=i)
        ok += int(np.argmax(s) == truth[i])
    return ok / len(emb)


def cmd_tune(a) -> None:
    """Leave-one-out grid on the TUNE example set (the only split the example sets are built from)."""
    table = {}
    for ls in a.labelset:
        tax = load_taxonomy(ROOT / "taxonomies" / f"{ls}.json")
        z = np.load(fewshot_path(tax, a.clip_id))
        if not str(z["source"]).endswith("TUNE split"):
            raise SystemExit(f"{fewshot_path(tax, a.clip_id)} was not built from the TUNE split")
        emb = z["emb"].astype(np.float64)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        idx = z["label_idx"].astype(int)
        # zero-shot text scores through the real pipeline scoring code
        pipe = Pipeline({"branches": [{"kind": "clip", "pte": str(clip_pte(a.clip_id))}]}, tax)
        pte = pipe.models[0].pte
        text = np.array([[pipe.score({pte: [e]}).scores[l] for l in tax.labels] for e in emb])
        zs = float(np.mean(text.argmax(1) == idx))
        print(f"{ls}: zero-shot (alpha 0) {100 * zs:.1f}%  n={len(emb)}")
        for alpha, beta, k in itertools.product(ALPHAS[1:], BETAS, KS):
            table.setdefault((alpha, beta, k), {})[ls] = loo_accuracy(text, emb, idx, idx, alpha, beta, k)
        table.setdefault((0.0, 0.0, 0), {})[ls] = zs
    ranked = sorted(table.items(), key=lambda kv: -np.mean(list(kv[1].values())))
    print(f"\nbest {a.show} on the mean over {a.labelset} (leave-one-out on TUNE):")
    for (alpha, beta, k), accs in ranked[:a.show]:
        per = "  ".join(f"{ls} {100 * v:.1f}%" for ls, v in accs.items())
        print(f"  alpha {alpha:.1f} beta {beta:5.1f} k {k:3d}:  mean {100 * np.mean(list(accs.values())):.1f}%   {per}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="embed labelled example photos -> <taxonomy>__<clip_id>__fewshot.npz")
    b.add_argument("--labelset", choices=["wet_dry", "recyclable"], help="use the benchmark TUNE split")
    b.add_argument("--images", help="folder of example photos")
    b.add_argument("--labels", help="CSV filename,label for --images")
    b.add_argument("--taxonomy", help="default: taxonomies/<labelset>.json or wet_dry.json")
    b.add_argument("--clip-id", default="mobileclip2_s0")
    b.add_argument("--out", help="default: taxonomies/clip/<taxonomy>__<clip_id>__fewshot.npz")
    b.set_defaults(fn=cmd_build)
    t = sub.add_parser("tune", help="leave-one-out grid over alpha / beta / k on TUNE")
    t.add_argument("--labelset", nargs="+", default=["wet_dry", "recyclable"])
    t.add_argument("--clip-id", default="mobileclip2_s0")
    t.add_argument("--show", type=int, default=10)
    t.set_defaults(fn=cmd_tune)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
