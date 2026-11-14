#!/usr/bin/env python3
"""Build results.md + annotated images from one or more run_triage.py output folders.

    python scripts/report.py --runs outputs/demo/mobilenet_v2_fp32 outputs/demo/mobilenet_v2_int8 \
        --primary outputs/demo/mobilenet_v2_int8 --out outputs/demo

Writes:
  <out>/results.md           per-image table, accuracy, abstain rate, FP32 vs INT8 vs top-1 table
  <out>/summary.json         the same numbers, machine-readable
  <out>/annotated/*.jpg      every image of the primary run with a coloured banner
                             (green = correct, red = wrong, amber = REVIEW, grey = no label)
                             and an amber frame when the answer is low-confidence
  <out>/annotated/overview.jpg   all annotated images in one grid
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import _bootstrap

_bootstrap.ensure(("numpy", "PIL"))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from drybin.preprocess import load_rgb  # noqa: E402

REVIEW = "REVIEW"
GREEN, RED, AMBER, GREY = (27, 128, 62), (190, 30, 45), (230, 150, 0), (90, 90, 90)
MODELS_DIR = _bootstrap.ROOT / "models"

PRETTY = {"mobilenet_v2": "MobileNetV2", "mobilenet_v3_small": "MobileNetV3-Small", "resnet18": "ResNet-18",
          "resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "arm_resnet50": "Arm ResNet-50",
          "arm_resnet18": "Arm ResNet-18", "mobileclip2_s0": "MobileCLIP2-S0 (zero-shot)",
          "mobileclip_s1": "MobileCLIP-S1 (zero-shot)", "mobileclip2_s2": "MobileCLIP2-S2 (zero-shot)"}


def pretty_variant(pte_name: str) -> str:
    stem = Path(pte_name).stem
    for k, v in sorted(PRETTY.items(), key=lambda kv: -len(kv[0])):
        if stem.startswith(k):
            return f"{v} {stem[len(k) + 1:].upper()}"
    return stem


def load_run(d: Path) -> dict:
    with open(d / "predictions.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bench = json.loads((d / "benchmark.json").read_text())
    files = bench.get("model_files") or [bench["model_file"]]
    delegs = []
    for f in files:
        dj = MODELS_DIR / f"{Path(f).stem}_delegation.json"
        side = MODELS_DIR / f"{Path(f).stem}.json"
        dpct = json.loads(dj.read_text()).get("delegated_pct") if dj.exists() else None
        if dpct is None and side.exists():
            dpct = json.loads(side.read_text()).get("delegated_pct")
        delegs.append(dpct)
    if len(files) == 1:
        deleg = delegs[0]
        name = pretty_variant(files[0])
        if bench.get("mode") and bench["mode"] != Path(files[0]).stem:
            name = f"`{bench['mode']}`: {name}"
        if bench.get("views", ["orig"]) != ["orig"]:
            name += " + TTA(" + ",".join(bench["views"]) + ")"
    else:
        deleg = " / ".join("?" if x is None else str(x) for x in delegs)
        name = f"mode '{bench.get('mode')}' ({' + '.join(pretty_variant(f) for f in files)})"
    if bench.get("abstain"):
        name += " [abstain]"
    return {"dir": d, "rows": rows, "bench": bench, "delegated_pct": deleg, "name": name}


def is_low(r: dict) -> bool:
    if r.get("low_confidence", "") != "":
        return r["low_confidence"] in ("1", 1, True)
    return r["pred"] == REVIEW          # predictions.csv from before the low_confidence column


def stats(rows: list[dict]) -> dict:
    """forced = best category always counts; confident = rows without the low-confidence flag;
    abstain = low-confidence rows counted as wrong (old REVIEW behaviour)."""
    lab = [r for r in rows if r["truth"]]
    if not lab:
        return {}
    n = len(lab)
    forced = sum(int(r["best_category"] == r["truth"]) for r in lab)
    conf = [r for r in lab if not is_low(r)]
    conf_ok = sum(int(r["best_category"] == r["truth"]) for r in conf)
    base_vals = [r.get("baseline_correct", "") for r in lab]
    base = sum(int(v) for v in base_vals) if all(v != "" for v in base_vals) else None
    return {"n": n, "forced_correct": forced, "forced_accuracy": forced / n,
            "flagged": n - len(conf), "flag_rate": (n - len(conf)) / n,
            "confident": len(conf), "confident_correct": conf_ok,
            "confident_accuracy": conf_ok / len(conf) if conf else None,
            "wrong_confident": len(conf) - conf_ok,
            "abstain_correct": conf_ok, "abstain_accuracy": conf_ok / n,
            "baseline_correct": base, "baseline_accuracy": None if base is None else base / n}


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


# ----------------------------------------------------------------------------- images
def font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def annotate(img_path: Path, row: dict, out_path: Path, width: int = 480) -> None:
    im = load_rgb(img_path)
    im = im.resize((width, max(1, round(im.height * width / im.width))), Image.BILINEAR)
    low = is_low(row)
    if row["pred"] == REVIEW:
        colour, verdict = AMBER, "needs review" + (f" (truth: {row['truth']})" if row["truth"] else "")
    elif not row["truth"]:
        colour, verdict = GREY, "no label"
    elif row["correct"] == "1":
        colour, verdict = GREEN, f"correct (truth: {row['truth']})"
    else:
        colour, verdict = RED, f"WRONG (truth: {row['truth']})"
    if low and row["pred"] != REVIEW:
        verdict = "LOW CONFIDENCE - " + verdict
    f_big, f_small = font(26), font(16)
    banner_h, foot_h = 64, 88
    canvas = Image.new("RGB", (width, im.height + banner_h + foot_h), "white")
    canvas.paste(im, (0, banner_h))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, width, banner_h], fill=colour)
    head = row["pred"] if row["pred"] != REVIEW else f"REVIEW (best guess {row['best_category']})"
    d.text((10, 6), f"{head}  {float(row['confidence']):.2f}", fill="white", font=f_big)
    d.text((10, 40), verdict, fill="white", font=f_small)
    y = im.height + banner_h + 6
    d.text((10, y), "top-3 fine classes / concepts:", fill=(40, 40, 40), font=f_small)
    d.text((10, y + 22), row["top3"][:60], fill=(40, 40, 40), font=f_small)
    d.text((10, y + 44), f"unmapped {float(row['unmapped_mass']):.2f} | {float(row['infer_ms']):.1f} ms | "
                         f"{Path(row['image']).name}", fill=(110, 110, 110), font=f_small)
    if low:   # amber frame = low confidence (the answer is still the best guess)
        bw = 10
        d.rectangle([0, 0, canvas.width - 1, canvas.height - 1], outline=AMBER, width=bw)
    canvas.save(out_path, quality=90)


def overview(paths: list[Path], out_path: Path, cols: int = 6, tile: int = 240) -> None:
    if not paths:
        return
    tiles = []
    for p in paths:
        im = Image.open(p)
        im.thumbnail((tile, 10 * tile))
        tiles.append(im)
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    heights = [max(t.height for t in r) for r in rows]
    sheet = Image.new("RGB", (cols * tile, sum(heights)), "white")
    y = 0
    for r, h in zip(rows, heights):
        for c, t in enumerate(r):
            sheet.paste(t, (c * tile, y))
        y += h
    sheet.save(out_path, quality=85)


# ----------------------------------------------------------------------------- markdown
def comparison_table(runs: list[dict], primary: dict) -> list[str]:
    lines = ["| Variant | Model size (MB) | Median latency (ms) | p95 latency (ms) | Peak RSS (MB) | "
             "**Forced-decision accuracy** | Accuracy on confident | Low-confidence flagged | "
             "With REVIEW (flagged = wrong) | XNNPACK-delegated ops (%) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        b, s = r["bench"], stats(r["rows"])
        lat = b["latency_ms"]
        f = lambda k, c: f"{s[c]}/{s['n']} = {pct(s[k])}" if s else "—"  # noqa: E731
        lines.append(f"| {r['name']}{' **(primary)**' if r is primary else ''} | {b['model_size_mb']:.2f} | "
                     f"{lat['median']:.2f} | {lat['p95']:.2f} | {b['memory_mb']['peak_rss'] or '—'} | "
                     f"{f('forced_accuracy', 'forced_correct')} | "
                     f"{pct(s.get('confident_accuracy')) if s else '—'} | "
                     f"{(str(s['flagged']) + ' (' + pct(s['flag_rate']) + ')') if s else '—'} | "
                     f"{f('abstain_accuracy', 'abstain_correct')} | "
                     f"{r['delegated_pct'] if r['delegated_pct'] is not None else '—'} |")
    s = stats(primary["rows"])
    if s and s["baseline_correct"] is not None:
        lines.append(f"| Top-1 argmax, no mapper ({primary['name']}) | — | — | — | — | "
                     f"{s['baseline_correct']}/{s['n']} = {pct(s['baseline_accuracy'])} | — | — | — | — |")
    return lines


def build_markdown(runs, primary, picks, out: Path) -> str:
    b, s = primary["bench"], stats(primary["rows"])
    plat = b["platform"]
    dev = plat.get("device_model") or plat.get("cpu_brand") or plat["machine"]
    L = [f"# Dry-Bin Guard results — {primary['name']}", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} on **{dev}** "
         f"({plat['system']} {plat['machine']}, {plat['cpu_count']} CPUs"
         f"{', ' + str(plat['mem_total_mb']) + ' MB RAM' if plat.get('mem_total_mb') else ''}), "
         f"ExecuTorch {b['versions']['executorch']}, torch {b['versions']['torch']}, "
         f"{b['threads']} threads.", "",
         f"Taxonomy **{b['taxonomy']}** {b['labels']} · top-k {b['top_k']} · "
         f"τ_conf {b['tau_conf']} · τ_margin {b['tau_margin']}", ""]
    if s:
        L += ["## Summary", "",
              f"- **Forced-decision accuracy = {s['forced_correct']} / {s['n']} = {pct(s['forced_accuracy'])}** "
              "(every image gets its best category)",
              f"- Low-confidence flag: {s['flagged']} / {s['n']} = {pct(s['flag_rate'])} of images; accuracy on the "
              f"confident ones: {s['confident_correct']} / {s['confident']} = {pct(s['confident_accuracy'])}",
              f"- If flagged images were sent to REVIEW (counted wrong): {s['abstain_correct']} / {s['n']} = "
              f"{pct(s['abstain_accuracy'])}"]
        if s["baseline_correct"] is not None:
            L += [f"- Top-1 argmax baseline (no mapper): {s['baseline_correct']} / {s['n']} = "
                  f"{pct(s['baseline_accuracy'])}"]
        L += [""]
    else:
        L += ["## Summary", "", f"- {len(primary['rows'])} images classified (no ground-truth labels given).", ""]
    lat, mem = b["latency_ms"], b["memory_mb"]
    L += ["## Model and performance", "",
          "| Metric | Value |", "|---|---|",
          f"| Model / mode | {primary['name']} (pretrained only, no training) |",
          f"| Model file | `{b['model_file']}` ({b['model_size_bytes']:,} bytes = {b['model_size_mb']:.2f} MB) |",
          f"| Backend | ExecuTorch + XNNPACK ({primary['delegated_pct'] if primary['delegated_pct'] is not None else '?'}% of ops delegated) |",
          f"| Inference time / image (execute only, all models x views, after {b['warmup_runs']} warm-ups) | "
          f"median **{lat['median']:.2f} ms**, p95 {lat['p95']:.2f} ms, min {lat['min']:.2f}, max {lat['max']:.2f} |",
          f"| Preprocess / image (median) | {b['preprocess_ms_median']:.2f} ms |",
          f"| End-to-end / image (preprocess + infer + map, median) | {b['per_image_e2e_ms']['median']:.2f} ms |",
          f"| Model load time | {b['model_load_ms']:.1f} ms |",
          f"| Whole run (imports + load + warm-up + {b['num_images']} images) | {b['total_run_s']:.2f} s |",
          f"| Peak memory (whole Python process) | **{mem['peak_rss'] or 'n/a'} MB** ({mem['peak_rss_source']}) |",
          f"| RSS before importing torch / after import / after model load | "
          f"{mem['rss_before_torch_import'] or 'n/a'} / {mem['rss_after_torch_import'] or 'n/a'} / "
          f"{mem['rss_after_model_load'] or 'n/a'} MB |", ""]
    L += ["## Per-image results", "",
          "| # | Image | Ground truth | Predicted | Top fine class / concept | Confidence | Low conf. | Correct | Latency (ms) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(primary["rows"], 1):
        mark = "—" if not r["truth"] else ("REVIEW" if r["pred"] == REVIEW else ("✅" if r["correct"] == "1" else "❌"))
        pred = r["pred"] if r["pred"] != REVIEW else f"REVIEW ({r['best_category']}?)"
        L.append(f"| {i} | {r['image']} | {r['truth'] or '—'} | {pred} | {r['top1_class']} ({float(r['top1_prob']):.2f}) | "
                 f"{float(r['confidence']):.2f} | {'⚠️' if is_low(r) else ''} | {mark} | {float(r['infer_ms']):.2f} |")
    L += ["", "## Mode / model comparison", ""] + comparison_table(runs, primary) + [
        "", "*Forced decision* = the best category is always the answer (primary metric). *Low-confidence* = "
        "best score < τ_conf or margin < τ_margin; the answer is kept but flagged (amber frame on the image). "
        "*With REVIEW* = the old abstain behaviour (flagged answers counted wrong). *Top-1 argmax* = label of "
        "the single most likely ImageNet class, no aggregation.", ""]
    if picks:
        L += ["## Sample outputs", ""]
        for title, r in picks:
            L += [f"**{title}: `{r['image']}`** — predicted {r['pred']} (confidence {float(r['confidence']):.2f}"
                  f"{', LOW CONFIDENCE' if is_low(r) else ''}), "
                  f"truth {r['truth'] or '—'}; top-3: {r['top3']}; unmapped mass {float(r['unmapped_mass']):.2f}"
                  + (f"; reason: {r['review_reason']}" if r["review_reason"] else ""), "",
                  f"![{r['image']}](annotated/{Path(r['image']).stem}.jpg)", ""]
        L += ["All annotated images: `annotated/` (overview grid: `annotated/overview.jpg`).", ""]
    L += ["## How these numbers were measured", "",
          "- Latency = `method.execute()` only, timed with `time.perf_counter`, after 5 untimed warm-up runs; "
          "median and p95 over all images. End-to-end time (preprocess + infer + map) is reported separately.",
          "- Memory = peak resident set size of the whole Python process (Linux: `VmHWM` from "
          "`/proc/self/status`; macOS: `getrusage`). It includes the Python interpreter and PyTorch, which the "
          "runtime uses for tensors, so the model's own share is much smaller (compare the RSS before/after rows).",
          "- Model size = size of the `.pte` file on disk.",
          "- Thresholds τ_conf / τ_margin come from the taxonomy or mode and were never tuned on test images.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run_triage.py output folders")
    ap.add_argument("--primary", help="which run to annotate / put first (default: last of --runs)")
    ap.add_argument("--images", help="image folder (default: read from the run's images path)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runs = [load_run(Path(d)) for d in a.runs]
    prim_dir = Path(a.primary) if a.primary else Path(a.runs[-1])
    primary = next((r for r in runs if r["dir"].resolve() == prim_dir.resolve()), None) or load_run(prim_dir)
    if primary not in runs:
        runs.append(primary)
    out = Path(a.out)
    ann = out / "annotated"
    ann.mkdir(parents=True, exist_ok=True)

    img_dir = Path(a.images) if a.images else Path(primary["bench"].get("images_dir", ""))
    written = []
    for r in primary["rows"]:
        src = img_dir / r["image"]
        if src.exists():
            dst = ann / f"{Path(r['image']).stem}.jpg"
            annotate(src, r, dst)
            written.append(dst)
    overview(written, ann / "overview.jpg")

    rows = primary["rows"]
    ok = sorted([r for r in rows if r["correct"] == "1" and not is_low(r)], key=lambda r: -float(r["confidence"]))
    bad = sorted([r for r in rows if r["truth"] and r["correct"] == "0" and r["pred"] != REVIEW],
                 key=lambda r: -float(r["confidence"]))
    low = sorted([r for r in rows if is_low(r)], key=lambda r: float(r["confidence"]))
    picks = []
    if ok:
        picks.append(("Clear success", ok[0]))
    if bad:
        picks.append(("Honest failure (wrong answer)", bad[0]))
    if low:
        picks.append(("Low confidence (flagged for a human)", low[0]))
    if not picks and rows:
        picks = [("Sample", rows[0])] + ([("Sample", rows[1])] if len(rows) > 1 else [])

    md = build_markdown(runs, primary, picks, out)
    (out / "results.md").write_text(md + "\n", encoding="utf-8")
    summary = {"primary": primary["name"], "runs": [
        {"variant": r["name"], "model_file": r["bench"]["model_file"], "size_mb": r["bench"]["model_size_mb"],
         "latency_ms": r["bench"]["latency_ms"], "peak_rss_mb": r["bench"]["memory_mb"]["peak_rss"],
         "delegated_pct": r["delegated_pct"], **({"stats": stats(r["rows"])} if stats(r["rows"]) else {})}
        for r in runs]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out / 'results.md'}, {out / 'summary.json'} and {len(written)} annotated images in {ann}")
    if not written:
        print("NOTE: no annotated images (image folder not found; pass --images DIR)")


if __name__ == "__main__":
    main()
