#!/usr/bin/env python3
"""Tune modes on the TUNE split from cached raw model outputs (no model re-runs, seconds per sweep).

    # 1. cache raw outputs for every view (orig, flip, 5 crops) of a model on TUNE
    python scripts/tune.py cache --pte models/resnet50_int8.pte --labelset wet_dry
    # 2. evaluate a mode JSON from the cache (exactly the same scoring code as the runner)
    python scripts/tune.py eval --mode benchmarks/configs/x.json --labelset wet_dry
    # 3. sweeps
    python scripts/tune.py sweep-topk  --pte models/resnet50_int8.pte --labelset wet_dry
    python scripts/tune.py sweep-views --mode benchmarks/configs/x.json --labelset wet_dry
    python scripts/tune.py sweep-weights --mode benchmarks/configs/x.json --labelset wet_dry
    python scripts/tune.py agree --a models/resnet50_fp32.pte --b models/resnet50_int8.pte --labelset wet_dry

Everything here reads only the TUNE split (hard-coded). TEST is never touched by this script.
"""
from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
from pathlib import Path

import _bootstrap

_bootstrap.ensure(("numpy", "PIL", "torch", "executorch"))

import numpy as np  # noqa: E402

from drybin.mapper import load_taxonomy  # noqa: E402
from drybin.pipeline import Pipeline, load_mode, load_model, resolve, single_model_mode  # noqa: E402
from drybin.preprocess import load_rgb, preprocess_views  # noqa: E402

ROOT = _bootstrap.ROOT
BENCH = ROOT / "benchmarks"
CACHE = BENCH / "cache"
ALL_VIEWS = ("orig", "flip", "crop5")
VIEW_SLICES = {"orig": [0], "flip": [1], "crop5": [2, 3, 4, 5, 6]}
SPLIT = "tune"          # never "test"


def rows(labelset):
    return list(csv.DictReader(open(BENCH / "splits" / f"{labelset}_{SPLIT}.csv")))


def cache_path(pte: Path, labelset: str) -> Path:
    return CACHE / f"{pte.stem}__allviews__{labelset}_{SPLIT}.npz"


def cmd_cache(a):
    pte = resolve(a.pte)
    for ls in a.labelset:
        out = cache_path(pte, ls)
        if out.exists() and not a.force:
            print("exists", out.name)
            continue
        m = load_model(pte)
        arrs, files = [], []
        for r in rows(ls):
            views = preprocess_views(load_rgb(BENCH / "data" / "images" / r["filename"]), m.spec, ALL_VIEWS)
            arrs.append(np.stack([m.run(x)[0] for x in views]))
            files.append(r["filename"])
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, out=np.stack(arrs).astype(np.float32), files=np.array(files))
        print("cached", out.name, np.stack(arrs).shape)


def load_cached(pipe: Pipeline, labelset: str, views) -> list[dict]:
    idx = [i for v in views for i in VIEW_SLICES[v]]
    per_model = {}
    for m in pipe.models:
        p = cache_path(m.pte, labelset)
        if not p.exists():
            raise SystemExit(f"no cache for {m.pte.name}: python scripts/tune.py cache --pte {m.pte} "
                             f"--labelset {labelset}")
        per_model[m.pte] = np.load(p)["out"][:, idx, :]
    n = len(next(iter(per_model.values())))
    return [{pte: list(arr[i]) for pte, arr in per_model.items()} for i in range(n)]


def evaluate(mode: dict, labelset: str, tax=None, views=None) -> dict:
    tax = tax or load_taxonomy(ROOT / "taxonomies" / f"{labelset}.json")
    pipe = Pipeline(mode, tax)
    views = tuple(views or pipe.views)
    outs = load_cached(pipe, labelset, views)
    truth = [tax.canonical(r["label"]) for r in rows(labelset)]
    res = [pipe.score(o) for o in outs]
    n = len(res)
    ok = [r.best_category == t for r, t in zip(res, truth)]
    per = {l: float(np.mean([o for o, t in zip(ok, truth) if t == l])) for l in tax.labels}
    conf = [o for o, r in zip(ok, res) if not r.low_confidence]
    return {"acc": float(np.mean(ok)), "per_class": per, "flag": 1 - len(conf) / n,
            "conf_acc": float(np.mean(conf)) if conf else float("nan"), "n": n,
            "cost": len(pipe.models) * sum(len(VIEW_SLICES[v]) for v in views)}


def fmt(r):
    return (f"acc {100 * r['acc']:5.1f}%  per-class " + " ".join(f"{k}:{100 * v:.0f}" for k, v in r["per_class"].items())
            + f"  flag {100 * r['flag']:4.1f}%  confident {100 * r['conf_acc']:5.1f}%")


def cmd_eval(a):
    mode = load_mode(a.mode)
    for ls in a.labelset:
        print(f"{mode.get('name')} {ls}/{SPLIT}: {fmt(evaluate(mode, ls))}")


def cmd_sweep_topk(a):
    for ls in a.labelset:
        for k in (1, 3, 5, 10, 20, 50, 100, 1000):
            mode = single_model_mode(a.pte)
            mode["top_k"] = k
            print(f"{Path(a.pte).stem} {ls} top_k={k:4d}: {fmt(evaluate(mode, ls))}")


def cmd_sweep_views(a):
    mode = load_mode(a.mode)
    for ls in a.labelset:
        for vs in (("orig",), ("orig", "flip"), ("crop5",), ("orig", "flip", "crop5")):
            m = copy.deepcopy(mode)
            m["views"] = list(vs)
            r = evaluate(m, ls)
            print(f"{mode.get('name')} {ls} views={'+'.join(vs):18s} x{r['cost']:2d} model runs: {fmt(r)}")


def cmd_sweep_weights(a):
    """Grid over branch weights (and model weights inside the first imagenet branch)."""
    mode = load_mode(a.mode)
    grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    knobs = [("branch", i) for i in range(len(mode["branches"]))]
    best = {}
    for ls in a.labelset:
        results = []
        for ws in itertools.product(grid, repeat=len(knobs)):
            if sum(ws) == 0 or max(ws) != 1.0:
                continue
            m = copy.deepcopy(mode)
            keep = []
            for (kind, i), w in zip(knobs, ws):
                if w > 0:
                    m["branches"][i]["weight"] = w
                    keep.append(m["branches"][i])
            m["branches"] = keep
            r = evaluate(m, ls)
            results.append((r["acc"], ws, r))
        results.sort(key=lambda t: -t[0])
        for acc, ws, r in results[:a.show]:
            print(f"{ls} weights={ws}: {fmt(r)}")
        best[ls] = results
    if len(a.labelset) > 1:   # weights that are best on average over both label sets
        avg = {}
        for ls, res in best.items():
            for acc, ws, _ in res:
                avg.setdefault(ws, []).append(acc)
        top = sorted(avg.items(), key=lambda kv: -np.mean(kv[1]))[:a.show]
        print("best on average over label sets:")
        for ws, accs in top:
            print(f"  weights={ws}: mean acc {100 * np.mean(accs):.1f}%  ({', '.join(f'{100 * x:.1f}' for x in accs)})")


def cmd_agree(a):
    out = {}
    for ls in a.labelset:
        A = np.load(cache_path(resolve(a.a), ls))["out"][:, 0]
        B = np.load(cache_path(resolve(a.b), ls))["out"][:, 0]
        if A.shape[-1] == 1000:
            top1 = float(np.mean(A.argmax(-1) == B.argmax(-1)))
            out[ls] = {"top1_agreement": round(top1, 4), "n": int(len(A))}
            print(f"{ls}: top-1 agreement {Path(a.a).stem} vs {Path(a.b).stem} = {100 * top1:.1f}% (n={len(A)})")
        else:
            cos = float(np.mean(np.sum(A * B, -1) / np.linalg.norm(A, axis=-1) / np.linalg.norm(B, axis=-1)))
            out[ls] = {"mean_cosine": round(cos, 4), "n": int(len(A))}
            print(f"{ls}: mean embedding cosine = {cos:.4f}")
    if a.save:
        p = BENCH / "results" / "int8_agreement.json"
        allres = json.loads(p.read_text()) if p.exists() else {}
        allres[f"{Path(a.a).stem} vs {Path(a.b).stem}"] = {"split": SPLIT, **out}
        p.write_text(json.dumps(allres, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *args):
        p = sub.add_parser(name)
        p.add_argument("--labelset", nargs="+", default=["wet_dry", "recyclable"])
        for arg in args:
            p.add_argument(arg, required=True)
        p.set_defaults(fn=fn)
        return p

    add("cache", cmd_cache, "--pte").add_argument("--force", action="store_true")
    add("eval", cmd_eval, "--mode")
    add("sweep-topk", cmd_sweep_topk, "--pte")
    add("sweep-views", cmd_sweep_views, "--mode")
    add("sweep-weights", cmd_sweep_weights, "--mode").add_argument("--show", type=int, default=5)
    add("agree", cmd_agree, "--a", "--b").add_argument("--save", action="store_true",
                                                       help="append to benchmarks/results/int8_agreement.json")
    a = ap.parse_args()
    a.fn(a)
    _ = json


if __name__ == "__main__":
    main()
