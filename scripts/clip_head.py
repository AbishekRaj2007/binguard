#!/usr/bin/env python3
"""Trained classifier on CLIP image features: the model learns the categories from labelled photos.

    # train from any labelled folder (laptop or Pi; takes seconds)
    python scripts/clip_head.py train --images DIR --labels CSV --taxonomy taxonomies/wet_dry.json
    # ... or from the benchmark TUNE split (what the committed classifiers are trained on)
    python scripts/clip_head.py train --labelset wet_dry
    # choose how much to trust it vs the zero-shot text prompts (cross-validated on TUNE)
    python scripts/clip_head.py tune --labelset wet_dry recyclable

The CLIP network is NOT retrained. Each photo is turned into its 512-number CLIP embedding, and a small
logistic-regression classifier (W: labels x 512, b: labels, about 4 kB) is fitted on those. Its
regularisation strength C is chosen by stratified cross-validation inside the training photos.

Writes taxonomies/clip/<taxonomy>__<clip_id>__head.npz. A mode uses it with a "head" block:

    {"kind": "clip", "pte": "models/mobileclip2_s0_fp32.pte", "head": {"alpha": 1.0}}

score = (1 - alpha) * zero-shot text score + alpha * softmax(W e + b). alpha 1 = the classifier alone.
Note: the classifier learns whatever the labels say. Label the photos by the rules you are judged by.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap

_bootstrap.ensure(("numpy", "PIL", "torch", "executorch", "sklearn"))

import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from clip_fewshot import BENCH, embed, split_rows  # noqa: E402
from drybin.mapper import load_taxonomy  # noqa: E402
from drybin.pipeline import Pipeline, fewshot_path, head_path, softmax  # noqa: E402
from drybin.preprocess import list_images  # noqa: E402
from drybin.telemetry import read_labels  # noqa: E402

ROOT = _bootstrap.ROOT
C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
SEED = 0


def clip_pte(clip_id: str) -> Path:
    return ROOT / "models" / f"{clip_id}_fp32.pte"


def tune_embeddings(tax, labelset: str, clip_id: str):
    """TUNE-split embeddings: reuse the few-shot file (same images, same encoder) or embed them now."""
    fs = fewshot_path(tax, clip_id)
    if fs.exists():
        z = np.load(fs)
        if str(z["source"]).endswith("TUNE split"):
            return z["emb"].astype(np.float64), z["label_idx"].astype(int), [str(f) for f in z["files"]], str(z["source"])
    rows = split_rows(labelset, "tune")       # never TEST
    paths = [BENCH / "data" / "images" / r["filename"] for r in rows]
    if not all(p.exists() for p in paths):
        raise SystemExit("TUNE images missing. Run: python scripts/download_benchmark.py")
    y = [tax.labels.index(tax.canonical(r["label"])) for r in rows]
    return embed(paths, clip_id).astype(np.float64), np.array(y), [r["filename"] for r in rows], \
        f"benchmark {labelset} TUNE split"


def folder_embeddings(tax, images: str, labels_csv: str, clip_id: str):
    labels = read_labels(Path(labels_csv))
    paths = [p for p in list_images(images) if p.name in labels]
    if not paths:
        raise SystemExit(f"no image in {images} has a label in {labels_csv}")
    canon = [tax.canonical(labels[p.name]) for p in paths]
    bad = sorted({labels[p.name] for p, c in zip(paths, canon) if c is None})
    if bad:
        raise SystemExit(f"labels {bad} are not in taxonomy {tax.labels}")
    print(f"embedding {len(paths)} labelled photos with {clip_id} ...")
    return embed(paths, clip_id).astype(np.float64), np.array([tax.labels.index(c) for c in canon]), \
        [p.name for p in paths], str(Path(images).resolve())


def normalise(E: np.ndarray) -> np.ndarray:
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def n_folds(y: np.ndarray) -> int:
    return int(min(10, np.bincount(y).min()))


def fit(E: np.ndarray, y: np.ndarray, C: float, n_labels: int) -> tuple[np.ndarray, np.ndarray]:
    """Logistic regression -> (W, b) with one row per label, so that p = softmax(W e + b)."""
    m = LogisticRegression(C=C, max_iter=5000).fit(E, y)
    if n_labels == 2:   # sklearn stores one row for binary problems: logit(label 1) - logit(label 0)
        w, c = m.coef_[0], m.intercept_[0]
        return np.stack([-w / 2, w / 2]), np.array([-c / 2, c / 2])
    W, b = np.zeros((n_labels, E.shape[1])), np.full(n_labels, -1e9)
    W[m.classes_], b[m.classes_] = m.coef_, m.intercept_
    return W, b


def cv_accuracy(E, y, C, n_labels) -> float:
    ok = 0
    for tr, te in StratifiedKFold(n_folds(y), shuffle=True, random_state=SEED).split(E, y):
        W, b = fit(E[tr], y[tr], C, n_labels)
        ok += int(np.sum(np.argmax(E[te] @ W.T + b, axis=1) == y[te]))
    return ok / len(y)


def choose_c(E, y, n_labels) -> tuple[float, float, dict]:
    accs = {C: cv_accuracy(E, y, C, n_labels) for C in C_GRID}
    best = max(C_GRID, key=lambda C: (accs[C], -C))     # ties -> stronger regularisation
    return best, accs[best], accs


def cmd_train(a) -> None:
    if a.labelset:
        tax = load_taxonomy(a.taxonomy or ROOT / "taxonomies" / f"{a.labelset}.json")
        E, y, files, source = tune_embeddings(tax, a.labelset, a.clip_id)
    else:
        if not (a.images and a.labels):
            raise SystemExit("give --labelset, or --images DIR and --labels CSV")
        tax = load_taxonomy(a.taxonomy or ROOT / "taxonomies" / "wet_dry.json")
        E, y, files, source = folder_embeddings(tax, a.images, a.labels, a.clip_id)
    counts = np.bincount(y, minlength=len(tax.labels))
    if counts.min() < 2:
        raise SystemExit(f"every label needs at least 2 photos, got {dict(zip(tax.labels, counts.tolist()))}")
    if counts.min() < 25:
        print(f"WARNING: only {counts.min()} photos for some label; below ~25 per label the classifier is "
              "usually no better than the zero-shot rules.")
    E = normalise(E)
    C, acc, accs = choose_c(E, y, len(tax.labels))
    print(f"{tax.name}: {len(y)} photos {dict(zip(tax.labels, counts.tolist()))}; {n_folds(y)}-fold CV accuracy by C: "
          + "  ".join(f"{c:g}:{100 * v:.1f}%" for c, v in accs.items()))
    W, b = fit(E, y, C, len(tax.labels))
    out = Path(a.out) if a.out else head_path(tax, a.clip_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, W=W.astype(np.float32), b=b.astype(np.float32), labels=np.array(tax.labels),
             C=np.array(C), cv_accuracy=np.array(acc), n=np.array(len(y)), counts=counts, source=np.array(source))
    print(f"chose C={C:g} (CV {100 * acc:.1f}%) -> wrote {out} ({out.stat().st_size / 1e3:.1f} kB)")


def cmd_tune(a) -> None:
    """Out-of-fold classifier scores on TUNE, mixed with zero-shot text scores, for every alpha."""
    table = {}
    for ls in a.labelset:
        tax = load_taxonomy(ROOT / "taxonomies" / f"{ls}.json")
        E, y, _, _ = tune_embeddings(tax, ls, a.clip_id)
        E = normalise(E)
        nl = len(tax.labels)
        C, acc, _ = choose_c(E, y, nl)
        pipe = Pipeline({"branches": [{"kind": "clip", "pte": str(clip_pte(a.clip_id))}]}, tax)
        pte = pipe.models[0].pte
        text = np.array([[pipe.score({pte: [e]}).scores[l] for l in tax.labels] for e in E])
        oof = np.zeros((len(y), nl))
        for tr, te in StratifiedKFold(n_folds(y), shuffle=True, random_state=SEED).split(E, y):
            W, b = fit(E[tr], y[tr], C, nl)
            oof[te] = np.array([softmax(W @ e + b) for e in E[te]])
        for alpha in ALPHAS:
            table.setdefault(alpha, {})[ls] = float(np.mean(np.argmax((1 - alpha) * text + alpha * oof, 1) == y))
        print(f"{ls}: C={C:g}  zero-shot {100 * table[0.0][ls]:.1f}%  classifier alone {100 * table[1.0][ls]:.1f}%")
    print(f"\nalpha (trust in the classifier) on the mean over {a.labelset}, out-of-fold on TUNE:")
    for alpha in sorted(table, key=lambda k: -np.mean(list(table[k].values()))):
        per = "  ".join(f"{ls} {100 * v:.1f}%" for ls, v in table[alpha].items())
        print(f"  alpha {alpha:.1f}: mean {100 * np.mean(list(table[alpha].values())):.1f}%   {per}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="fit the classifier -> <taxonomy>__<clip_id>__head.npz")
    t.add_argument("--labelset", choices=["wet_dry", "recyclable"], help="train on the benchmark TUNE split")
    t.add_argument("--images", help="folder of labelled photos")
    t.add_argument("--labels", help="CSV filename,label for --images")
    t.add_argument("--taxonomy", help="default: taxonomies/<labelset>.json or wet_dry.json")
    t.add_argument("--clip-id", default="mobileclip2_s0")
    t.add_argument("--out", help="default: taxonomies/clip/<taxonomy>__<clip_id>__head.npz")
    t.set_defaults(fn=cmd_train)
    u = sub.add_parser("tune", help="cross-validated choice of alpha on TUNE")
    u.add_argument("--labelset", nargs="+", default=["wet_dry", "recyclable"])
    u.add_argument("--clip-id", default="mobileclip2_s0")
    u.set_defaults(fn=cmd_tune)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
