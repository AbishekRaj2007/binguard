#!/usr/bin/env python3
"""Stress test: hard real photos (TACO litter in the wild) + deliberately degraded benchmark TEST photos.

    python scripts/stress_test.py taco        # download ~60 single-item TACO photos (+ annotations, 3 MB)
    python scripts/stress_test.py run         # evaluate every mode -> outputs/stress/report.md + sheets

Nothing here tunes anything: every mode is frozen, and the degraded images come from the TEST split.
Data goes to benchmarks/data/hard/ (gitignored).

1. TACO (Trash Annotations in Context, CC BY 4.0): real litter on streets, beaches and grass, usually
   small in the frame. Photos with exactly one annotated object, labelled with the same convention as
   scripts/challenge_taco.py (clear material examples only; local rules can differ). Each photo is tested
   twice: the full photo, and "framed" = cropped to the annotated item + 35% padding (what a person does
   when they hold the item up to the camera).
2. Degraded TEST photos (Wet/Dry and Recyclable): blur, darkness, overexposure, sensor noise, heavy JPEG,
   rotation, strong colour cast, 40% occlusion, the item shrunk onto a cluttered background, and two items
   of different categories in one photo (no right answer: we report how often it is flagged as unsure).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import _bootstrap

_bootstrap.ensure(("numpy", "PIL"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps  # noqa: E402

from drybin import cpp_engine  # noqa: E402
from drybin.mapper import load_taxonomy  # noqa: E402
from drybin.pipeline import Pipeline, load_mode  # noqa: E402
from drybin.preprocess import load_rgb, preprocess_views  # noqa: E402

ROOT = _bootstrap.ROOT
HARD = ROOT / "benchmarks" / "data" / "hard"
TACO = HARD / "taco"
OUT = ROOT / "outputs" / "stress"
ANN_URL = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
MIRROR = "https://huggingface.co/datasets/pictograph/taco/resolve/main/train/"
MODES = ["accurate_fewshot", "accurate_trained", "accurate", "recommended", "fast"]
# Clear material examples only (ambiguous ones such as plastic film, foil and lids are left out).
TACO_GROUPS = {
    "Recyclable": {5: "clear plastic bottle", 6: "glass bottle", 12: "drink can", 33: "normal paper",
                   17: "corrugated cardboard", 34: "paper bag"},
    "Non-Recyclable": {31: "tissues", 42: "crisp packet", 57: "styrofoam piece", 22: "foam cup",
                       46: "foam food container", 59: "cigarette"},
}
PER_CATEGORY = 6
SEED = 2026
VARIANTS = ["original", "blur", "dark", "overexposed", "noise", "jpeg_q8", "rotated_90", "colour_cast",
            "occluded_40pct", "small_on_clutter", "two_items_mixed"]


# ------------------------------------------------------------------------------------------- TACO
def cmd_taco(a) -> None:
    TACO.mkdir(parents=True, exist_ok=True)
    ann_path = TACO / "annotations.json"
    if not ann_path.exists():
        urllib.request.urlretrieve(ANN_URL, ann_path)
    ann = json.loads(ann_path.read_text())
    by_image = defaultdict(list)
    for x in ann["annotations"]:
        by_image[x["image_id"]].append(x)
    rng = random.Random(SEED)
    rows = []
    for label, cats in TACO_GROUPS.items():
        for cid, cname in cats.items():
            cands = []
            for im in ann["images"]:
                objs = by_image[im["id"]]
                if len(objs) != 1 or objs[0]["category_id"] != cid:
                    continue
                frac = objs[0]["area"] / (im["width"] * im["height"])
                if 0.005 <= frac <= 0.6:
                    cands.append((im, objs[0], frac))
            rng.shuffle(cands)
            for im, obj, frac in cands[:PER_CATEGORY]:
                name = f"taco_{im['id']:04d}.jpg"
                dest = TACO / name
                if not dest.exists():
                    url = MIRROR + im["file_name"].replace("/", "_")
                    try:
                        urllib.request.urlretrieve(url, dest)
                        Image.open(dest).verify()
                    except Exception as e:  # noqa: BLE001
                        print(f"SKIP {name}: {e}", file=sys.stderr)
                        dest.unlink(missing_ok=True)
                        continue
                rows.append({"filename": name, "label": label, "category": cname, "area_fraction": round(frac, 4),
                             "bbox": json.dumps(obj["bbox"]), "width": im["width"], "height": im["height"]})
                print(f"  {name}  {label:15s} {cname:22s} item = {100 * frac:4.1f}% of photo", flush=True)
    with open(TACO / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} TACO photos in {TACO}")


def framed(im: Image.Image, bbox, w0: int, h0: int) -> Image.Image:
    """Crop to the annotated box + 35% padding (bbox is in the original annotation resolution)."""
    sx, sy = im.width / w0, im.height / h0
    x, y, w, h = bbox
    pad = 0.35
    l, t = (x - pad * w) * sx, (y - pad * h) * sy
    r, b = (x + w * (1 + pad)) * sx, (y + h * (1 + pad)) * sy
    return im.crop((max(0, int(l)), max(0, int(t)), min(im.width, int(r)), min(im.height, int(b))))


# ------------------------------------------------------------------------------------- degradations
def clutter(size, rng: np.random.Generator) -> Image.Image:
    w, h = size
    bg = Image.fromarray(rng.integers(60, 200, (h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)).resize((w, h), Image.NEAREST)
    d = ImageDraw.Draw(bg)
    for _ in range(60):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, y1 = x0 + int(rng.integers(10, w // 3)), y0 + int(rng.integers(10, h // 3))
        col = tuple(int(c) for c in rng.integers(0, 255, 3))
        (d.ellipse if rng.random() < 0.5 else d.rectangle)([x0, y0, x1, y1], fill=col)
    return bg.filter(ImageFilter.GaussianBlur(1.5))


def degrade(im: Image.Image, kind: str, rng: np.random.Generator, other: Image.Image | None = None) -> Image.Image:
    im = im.convert("RGB")
    if kind == "original":
        return im
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(radius=max(im.size) / 120))
    if kind == "dark":
        x = np.asarray(ImageEnhance.Brightness(im).enhance(0.22), np.float32)
        x += rng.normal(0, 6, x.shape)
        return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    if kind == "overexposed":
        return ImageEnhance.Brightness(im).enhance(2.3)
    if kind == "noise":
        x = np.asarray(im, np.float32) + rng.normal(0, 45, (im.height, im.width, 3))
        return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    if kind == "jpeg_q8":
        import io
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=8)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if kind == "rotated_90":
        return im.rotate(90, expand=True)
    if kind == "colour_cast":
        x = np.asarray(im, np.float32) * np.array([1.35, 1.05, 0.45])
        return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    if kind == "occluded_40pct":
        im = im.copy()
        w, h = im.size
        bw, bh = int(w * 0.63), int(h * 0.63)          # 0.63^2 = 40% of the area
        x0, y0 = int(rng.integers(0, w - bw + 1)), int(rng.integers(0, h - bh + 1))
        ImageDraw.Draw(im).rectangle([x0, y0, x0 + bw, y0 + bh], fill=(128, 118, 105))
        return im
    if kind == "small_on_clutter":
        bg = clutter((640, 480), rng)
        s = 0.35 * min(640 / im.width, 480 / im.height)
        small = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))))
        x0 = int(rng.integers(0, 640 - small.width + 1))
        y0 = int(rng.integers(0, 480 - small.height + 1))
        bg.paste(small, (x0, y0))
        return bg
    if kind == "two_items_mixed":
        assert other is not None
        h = 360
        a_ = im.resize((int(im.width * h / im.height), h))
        b_ = other.convert("RGB").resize((int(other.width * h / other.height), h))
        canvas = Image.new("RGB", (a_.width + b_.width, h))
        canvas.paste(a_, (0, 0))
        canvas.paste(b_, (a_.width, 0))
        return canvas
    raise ValueError(kind)


# --------------------------------------------------------------------------------------------- run
class Runner:
    """Runs each .pte once per image (shared by every mode that uses it), then scores every mode."""

    def __init__(self, labelset: str, engine: str):
        self.tax = load_taxonomy(ROOT / "taxonomies" / f"{labelset}.json")
        self.models = {}
        loader = cpp_engine.load_model if engine == "cpp" else None
        if loader is None:
            _bootstrap.ensure(("numpy", "PIL", "torch", "executorch"))
            from drybin.pipeline import load_model as loader  # noqa: N813

        def get(p):
            if p not in self.models:
                self.models[p] = loader(p)
            return self.models[p]

        self.pipes = {m: Pipeline(load_mode(m), self.tax, loader=get) for m in MODES}
        self.views = {m.spec for m in self.models.values()}

    def classify(self, im: Image.Image) -> dict:
        x = {spec: preprocess_views(im, spec)[0] for spec in self.views}
        raw, ms = {}, {}
        for pte, m in self.models.items():
            raw[pte], ms[pte] = m.run(x[m.spec])
        out = {}
        for name, pipe in self.pipes.items():
            r = pipe.score({m.pte: [raw[m.pte]] for m in pipe.models})
            out[name] = (r, sum(ms[m.pte] for m in pipe.models))
        return out


def evaluate(items, runner: Runner, sheet_name: str, scored: bool = True) -> dict:
    """items: [(PIL image, truth label or None, group name)] -> per (group, mode) stats + contact sheet."""
    stats = defaultdict(lambda: {"n": 0, "ok": 0, "flag": 0, "confident_wrong": 0, "ms": []})
    thumbs = []
    for im, truth, group in items:
        res = runner.classify(im)
        for mode, (r, ms) in res.items():
            s = stats[(group, mode)]
            s["n"] += 1
            s["ms"].append(ms)
            s["flag"] += int(r.low_confidence)
            if truth:
                ok = r.best_category == truth
                s["ok"] += int(ok)
                s["confident_wrong"] += int(not ok and not r.low_confidence)
        if len(thumbs) < 48:
            r = res["accurate_fewshot"][0]
            thumbs.append((im, truth, r.best_category, r.low_confidence, group))
    contact_sheet(thumbs, OUT / sheet_name)
    return stats


def contact_sheet(thumbs, path: Path) -> None:
    cols, cell = 6, 200
    rows_ = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows_ * (cell + 36)), (250, 248, 244))
    d = ImageDraw.Draw(sheet)
    for i, (im, truth, pred, low, group) in enumerate(thumbs):
        x, y = (i % cols) * cell, (i // cols) * (cell + 36)
        t = ImageOps.fit(im.convert("RGB"), (cell - 8, cell - 8))
        colour = (27, 127, 75) if truth and pred == truth else (180, 35, 24) if truth else (95, 85, 74)
        if low:
            colour = (217, 160, 63)
        sheet.paste(Image.new("RGB", (cell - 2, cell - 2), colour), (x + 1, y + 1))
        sheet.paste(t, (x + 4, y + 4))
        d.text((x + 4, y + cell), f"{group[:22]}", fill=(95, 85, 74))
        d.text((x + 4, y + cell + 14), f"{'truth ' + truth if truth else 'mixed'} -> {pred}{' ?' if low else ''}"[:32],
               fill=(31, 27, 22))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=85)


def table(stats, groups, title: str, scored=True) -> list[str]:
    lines = [f"### {title}", "", "| Test | n | " + " | ".join(f"`{m}`" for m in MODES) + " |",
             "|---|---|" + "---|" * len(MODES)]
    for g in groups:
        n = stats[(g, MODES[0])]["n"]
        cells = []
        for m in MODES:
            s = stats[(g, m)]
            if scored:
                cells.append(f"{100 * s['ok'] / s['n']:.0f}%" + (f" ({s['confident_wrong']} sure+wrong)" if s["confident_wrong"] else ""))
            else:
                cells.append(f"{100 * s['flag'] / s['n']:.0f}% flagged")
        lines.append(f"| {g} | {n} | " + " | ".join(cells) + " |")
    return lines + [""]


def cmd_run(a) -> None:
    engine = "cpp" if (a.engine == "auto" and cpp_engine.available()) or a.engine == "cpp" else "python"
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    report = [f"# Stress test ({time.strftime('%Y-%m-%d %H:%M')}, engine: {engine})", "",
              "Cells: accuracy (every image gets its best category). *sure+wrong* = wrong answers that were NOT "
              "flagged as unsure: the dangerous ones. Frozen modes, no tuning.", ""]
    summary = {}

    # 1. TACO
    man = TACO / "manifest.csv"
    if man.exists():
        runner = Runner("recyclable", engine)
        rows = list(csv.DictReader(open(man)))
        items = []
        for r in rows:
            im = load_rgb(TACO / r["filename"])
            items.append((im, r["label"], "TACO full photo"))
            items.append((framed(im, json.loads(r["bbox"]), int(r["width"]), int(r["height"])), r["label"],
                          "TACO item framed"))
        st = evaluate(items, runner, "taco_sheet.jpg")
        fr = [float(r["area_fraction"]) for r in rows]
        report += table(st, ["TACO full photo", "TACO item framed"],
                        f"Real litter photos (TACO, Recyclable / Non-Recyclable, {len(rows)} photos; the item fills "
                        f"a median {100 * np.median(fr):.1f}% of the photo)")
        summary["taco"] = {f"{g}|{m}": st[(g, m)]["ok"] / st[(g, m)]["n"] for (g, m) in st}
        for m in runner.models.values():
            getattr(m, "close", lambda: None)()
    else:
        report += ["*(TACO set not downloaded: run `python scripts/stress_test.py taco`)*", ""]

    # 2. degraded TEST photos
    for ls in ("wet_dry", "recyclable"):
        runner = Runner(ls, engine)
        tax = runner.tax
        rows = list(csv.DictReader(open(ROOT / "benchmarks" / "splits" / f"{ls}_test.csv")))
        by_label = defaultdict(list)
        for r in rows:
            by_label[tax.canonical(r["label"])].append(r)
        pick = []
        for lab in tax.labels:
            sel = list(by_label[lab])
            random.Random(SEED).shuffle(sel)
            pick += sel[:a.per_label]
        images = {r["filename"]: load_rgb(ROOT / "benchmarks" / "data" / "images" / r["filename"]) for r in pick}
        items, mixed = [], []
        for i, r in enumerate(pick):
            im, truth = images[r["filename"]], tax.canonical(r["label"])
            for v in VARIANTS[:-1]:
                items.append((degrade(im, v, rng), truth, v))
            other = next(o for o in pick[i + 1:] + pick[:i] if tax.canonical(o["label"]) != truth)
            if truth == tax.labels[0]:
                mixed.append((degrade(im, "two_items_mixed", rng, images[other["filename"]]), None, "two_items_mixed"))
        st = evaluate(items, runner, f"degraded_{ls}_sheet.jpg")
        st_mixed = evaluate(mixed, runner, f"mixed_{ls}_sheet.jpg", scored=False)
        report += table(st, VARIANTS[:-1], f"Degraded TEST photos: {' / '.join(tax.labels)} "
                                           f"({a.per_label} per label, {len(pick)} photos x {len(VARIANTS) - 1} versions)")
        report += table(st_mixed, ["two_items_mixed"], f"Two items of different categories in one photo "
                                                       f"({len(mixed)} photos, no right answer)", scored=False)
        summary[ls] = {f"{g}|{m}": st[(g, m)]["ok"] / st[(g, m)]["n"] for (g, m) in st}
        for m in runner.models.values():
            getattr(m, "close", lambda: None)()

    (OUT / "report.md").write_text("\n".join(report) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("\n".join(report))
    print(f"wrote {OUT / 'report.md'} and contact sheets in {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("taco", help="download the TACO hard set").set_defaults(fn=cmd_taco)
    r = sub.add_parser("run", help="evaluate every mode on the hard sets")
    r.add_argument("--per-label", type=int, default=30, help="TEST photos per label to degrade")
    r.add_argument("--engine", choices=["auto", "cpp", "python"], default="auto")
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
