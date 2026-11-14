#!/usr/bin/env python3
"""Build the judge deck: slides/dry_bin_guard.pptx (+ .pdf) and slides/SPEAKER_SCRIPT.md.

    python scripts/make_slides.py                          # latest demo + benchmark outputs
    python scripts/make_slides.py --results outputs/day    # hackathon day: real Raspberry Pi results

Every number on the slides is read from the repo's output files at build time - nothing is typed in:
  * live results (slides 5-6, per-image backup): <results>/<mode>/predictions.csv + benchmark.json,
    <results>/annotated/*.jpg, <results>/results.md (which mode is primary)
  * honest benchmark + leaderboard: benchmarks/results/<machine>/*.json via scripts/leaderboard.py
  * C++ runner footprint: benchmarks/results/cpp/*.json
  * INT8 vs FP32: benchmarks/results/int8_agreement.json, models/export_manifest.json, model sidecars
  * XNNPACK delegation: models/*_delegation.json and sidecars; split sizes: benchmarks/splits/*.csv
  * judge Q&A: docs/PITCH.md; team names: slides/team.json
Each number used is logged in slides/deck_numbers.json with its source file, and the finished .pptx is
re-opened to check that every logged number really appears on a slide or in the notes.

Needs python-pptx (pip install -r requirements-slides.txt). The PDF needs LibreOffice (`soffice`);
without it the .pptx is still written and the script says how to install LibreOffice.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import importlib.util

import _bootstrap

if importlib.util.find_spec("pptx") is None and Path(sys.prefix).resolve() == (_bootstrap.ROOT / ".venv").resolve():
    print("[make_slides] installing requirements-slides.txt (python-pptx) ...", file=sys.stderr)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r",
                           str(_bootstrap.ROOT / "requirements-slides.txt")])
_bootstrap.ensure(("pptx", "PIL"))

from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.chart.data import CategoryChartData  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

import leaderboard  # noqa: E402  (scripts/leaderboard.py: same numbers as benchmarks/LEADERBOARD.md)

ROOT = _bootstrap.ROOT
SLIDES = ROOT / "slides"
ICONS = SLIDES / "assets" / "icons"

# ---------------------------------------------------------------------------------------- design
# Direction (unslop pass): plain-spoken, exact, a little earthy. World = a recovery-facility floor
# (kraft cardboard, compost, sorted bales), so the neutrals are warm paper and warm near-black.
# The only colours are the product's own verdicts, used only where they mean exactly that:
# green = correct / the result that matters, amber = flagged for a human, red = wrong.
PAGE, CARD, CARD2, HAIR = "FFFFFF", "F6F3ED", "ECE6DB", "E2DCD1"
INK, SECOND, MUTED = "1F1B16", "5E554A", "7B7266"
DARK, DARK_CARD, DARK_HAIR = "161513", "201E1B", "3A3631"
D_INK, D_SECOND, D_MUTED = "EFE9DE", "AAA398", "8A847A"
GREEN, GREEN_D, GREEN_SOFT = "1B7F4B", "176B40", "93C4A6"
AMBER_D, AMBER_TINT = "8F5B00", "FCF1DC"
RED, RED_TINT = "B42318", "FBEAEA"
BAR1, BAR2 = "8C8478", "CFC8BC"           # neutral chart steps
WHITE = "FFFFFF"
HEAD, BODY, MONO = "Cambria", "Calibri", "Courier New"
W, H = 13.333, 7.5
M = 0.64                                 # page margin
WPM = 150                                # speaking rate used for the timing estimate


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


# ---------------------------------------------------------------------------------------- number log
USED: list[dict] = []


def num(value, fmt: str, source: str) -> str:
    """Format a number and remember where it came from (written to slides/deck_numbers.json)."""
    text = fmt.format(value)
    USED.append({"text": text, "value": value, "source": source})
    return text


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------------------------------- data
def read_json(p: Path) -> dict:
    return json.loads(Path(p).read_text())


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def machine_label(bench: dict) -> str:
    plat = bench.get("platform", {})
    if plat.get("device_model"):
        return plat["device_model"]
    if plat.get("cpu_brand"):
        return f"{plat['cpu_brand']} laptop"
    return f"{plat.get('system', '?')} {plat.get('machine', '')}".strip()


def is_pi(bench: dict) -> bool:
    return bench.get("platform", {}).get("device_model", "").lower().startswith("raspberry pi")


def load_runs(results: Path) -> tuple[list[dict], dict]:
    """Runs inside a results folder (one sub-folder per mode) or a single run folder."""
    dirs = [results] if (results / "predictions.csv").exists() else \
        sorted(d for d in results.iterdir() if (d / "predictions.csv").exists() and (d / "benchmark.json").exists())
    if not dirs:
        sys.exit(f"No run folders with predictions.csv + benchmark.json in {results}. "
                 f"Run `python tasks.py demo` (or `tasks.py triage ... --out {results}`) first.")
    runs = []
    for d in dirs:
        b = read_json(d / "benchmark.json")
        runs.append({"dir": d, "name": b.get("mode") or d.name, "bench": b, "rows": read_csv(d / "predictions.csv")})
    primary = None
    md = results / "results.md"
    if md.exists():
        m = re.search(r"results — `([^`]+)`", md.read_text(encoding="utf-8").splitlines()[0])
        if m:
            primary = next((r for r in runs if r["name"] == m.group(1)), None)
    if primary is None:
        for pref in ("recommended", "accurate", "fast"):
            primary = next((r for r in runs if r["name"] == pref), None)
            if primary:
                break
    return runs, primary or runs[0]


def run_stats(run: dict) -> dict:
    rows = [r for r in run["rows"] if r["truth"]]
    n = len(rows)
    low = [r for r in rows if r.get("low_confidence") == "1" or r["pred"] == "REVIEW"]
    forced = sum(r["best_category"] == r["truth"] for r in rows)
    conf = [r for r in rows if r not in low]
    return {"n": n, "n_images": len(run["rows"]), "forced": forced, "acc": forced / n if n else None,
            "flagged": len(low), "conf_ok": sum(r["best_category"] == r["truth"] for r in conf),
            "conf_n": len(conf)}


def mode_config_map(lb: dict) -> dict:
    """modes/<name>.json -> leaderboard config with the same models/top_k/views (no names typed in)."""
    def key(m):
        ptes = tuple(sorted([b.get("pte", "") for b in m["branches"] if b.get("pte")] +
                            [x["pte"] for b in m["branches"] for x in b.get("models", [])]))
        has_imagenet = any(b.get("kind", "imagenet") == "imagenet" for b in m["branches"])
        return ptes, (m.get("top_k") if has_imagenet else None), tuple(m.get("views", ["orig"]))
    out = {}
    rows = {r["c"]: r for r in lb["rows"]}
    for mp in sorted((ROOT / "modes").glob("*.json")):
        mk = key(read_json(mp))
        for c, r in rows.items():
            if key(r["acc"]["wet_dry"]["mode"]) == mk:
                out[mp.stem] = r
                break
    return out


def delegation_pct(pte_name: str):
    stem = Path(pte_name).stem
    d = ROOT / "models" / f"{stem}_delegation.json"
    if d.exists():
        return read_json(d).get("delegated_pct"), rel(d)
    s = ROOT / "models" / f"{stem}.json"
    if s.exists() and read_json(s).get("delegated_pct") is not None:
        return read_json(s)["delegated_pct"], rel(s)
    return None, None


def pretty_model(pte_name: str) -> str:
    stem = Path(pte_name).stem
    names = {"resnet50": "ResNet-50", "resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2",
             "mobilenet_v3_small": "MobileNetV3-Small", "efficientnet_b0": "EfficientNet-B0",
             "arm_resnet50": "Arm ResNet-50", "arm_resnet18": "Arm ResNet-18", "mobileclip2_s0": "MobileCLIP2-S0",
             "mobileclip_s1": "MobileCLIP-S1", "mobileclip2_s2": "MobileCLIP2-S2"}
    for k in sorted(names, key=len, reverse=True):
        if stem.startswith(k):
            return f"{names[k]} {stem[len(k) + 1:].upper()}".strip()
    return stem


def parse_top3(s: str) -> list[tuple[str, float]]:
    out = []
    for part in s.split(" | "):
        m = re.match(r"(.+) ([0-9.]+)$", part.strip())
        if m:
            out.append((m.group(1), float(m.group(2))))
    return out


def judge_qa() -> list[tuple[str, str]]:
    text = (ROOT / "docs" / "PITCH.md").read_text(encoding="utf-8")
    sec = text.split("## Likely judge questions", 1)[1]
    qa = []
    for block in re.split(r"\n(?=\*\*[^*]+\*\*\n)", sec):
        m = re.match(r"\s*\*\*([^*]+)\*\*\n(.*)", block, re.S)
        if not m:
            continue
        q = m.group(1).strip()
        body = " ".join(l.strip().lstrip("- ") for l in m.group(2).strip().splitlines() if l.strip()).replace("`", "").replace("*", "")
        sents = [s for s in re.split(r"(?<=[.!?])\s+", body)
                 if "[" not in s and not s.startswith(("Show ", "Point "))]   # skip stage directions
        ans = ""
        for s_ in sents:
            if len((ans + " " + s_).split()) > 36 and ans:
                break
            ans = (ans + " " + s_).strip()
        qa.append((q, ans))
    return qa


def repo_url() -> str:
    try:
        u = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        m = re.match(r"git@github\.com:(.+?)(\.git)?$", u)
        if m:
            return f"https://github.com/{m.group(1)}"
        return u[:-4] if u.endswith(".git") else (u or "https://github.com/<you>/dry-bin-guard")
    except OSError:
        return "https://github.com/<you>/dry-bin-guard"


def photo_credit(image_name: str) -> str:
    """'Photo: <author>, <licence> (Wikimedia Commons)' from samples/SOURCES.md."""
    for line in (ROOT / "samples" / "SOURCES.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == image_name and len(cells) >= 4:
            return f"Photo: {cells[2]}, {cells[3]} (Wikimedia Commons)"
    return "Photo: Wikimedia Commons (see samples/SOURCES.md)"


# ---------------------------------------------------------------------------------------- drawing
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.notes: list[dict] = []
        self.count = 0
        self.dark = False

    def slide(self, dark=False):
        s = self.prs.slides.add_slide(self.blank)
        self.count += 1
        self.dark = dark
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = rgb(DARK if dark else PAGE)
        return s

    # -- primitives ---------------------------------------------------------------------------
    def text(self, s, x, y, w, h, runs, size=16, color=None, bold=False, font=BODY, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, margin=0.0, line_spacing=None, name=None, para_space=0):
        """runs: str | list of paragraphs; each paragraph str or list of (text, {opts})."""
        color = color or (D_INK if self.dark else INK)
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.auto_size = None
        tf.vertical_anchor = anchor
        for side in ("left", "right", "top", "bottom"):
            setattr(tf, f"margin_{side}", Inches(margin))
        paras = runs if isinstance(runs, list) else [runs]
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            if line_spacing:
                p.line_spacing = line_spacing
            if para_space:
                p.space_after = Pt(para_space)
            parts = para if isinstance(para, list) else [(para, {})]
            for t, o in parts:
                r = p.add_run()
                r.text = t
                f = r.font
                f.size = Pt(o.get("size", size))
                f.bold = o.get("bold", bold)
                f.italic = False
                f.name = o.get("font", font)
                f.color.rgb = rgb(o.get("color", color))
        return tb

    @staticmethod
    def _plain(sh):
        """Drop python-pptx's default shape style (it brings theme shadows and blue outlines)."""
        st = sh._element.find(qn("p:style"))
        if st is not None:
            sh._element.remove(st)

    def box(self, s, x, y, w, h, fill=CARD, line=None, radius=0.12, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
        sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        self._plain(sh)
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = min(0.5, radius / min(w, h))
        if fill:
            sh.fill.solid()
            sh.fill.fore_color.rgb = rgb(fill)
        else:
            sh.fill.background()
        if line:
            sh.line.color.rgb = rgb(line)
            sh.line.width = Pt(0.75)
        else:
            sh.line.fill.background()
        return sh

    def hairline(self, s, x, y, w, color=None):
        self.box(s, x, y, w, 0.012, fill=color or (DARK_HAIR if self.dark else HAIR), shape=MSO_SHAPE.RECTANGLE)

    def icon(self, s, x, y, d, name, color="muted"):
        s.shapes.add_picture(str(ICONS / f"{name}_{color}.png"), Inches(x), Inches(y), Inches(d), Inches(d))

    def tag(self, s, x, y, text, fill=CARD, color=SECOND, line=HAIR, size=12, h=0.34, pad=0.14, w=None):
        """Small label with a quiet radius (not a pill). Returns its width."""
        w = w or (len(text) * size * 0.0072 + 2 * pad)
        b = self.box(s, x, y, w, h, fill=fill, line=line, radius=0.06)
        tf = b.text_frame
        tf.margin_left = tf.margin_right = Inches(0.04)
        tf.margin_top = tf.margin_bottom = Inches(0)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.word_wrap = False
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = text
        r.font.size, r.font.bold, r.font.name = Pt(size), False, BODY
        r.font.color.rgb = rgb(color)
        return w

    def picture(self, s, path, x, y, w, h, radius=0.1, align="center", valign="top"):
        """Fit (no crop) inside the box, quiet rounded corners."""
        with Image.open(path) as im:
            iw, ih = im.size
        scale = min(w / iw, h / ih)
        pw, ph = iw * scale, ih * scale
        px = x + (w - pw) / 2 if align == "center" else x
        py = y if valign == "top" else y + (h - ph) / 2
        pic = s.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
        geom = pic._element.spPr.find(qn("a:prstGeom"))
        geom.set("prst", "roundRect")
        av = geom.find(qn("a:avLst"))
        if av is None:
            av = geom.makeelement(qn("a:avLst"), {})
            geom.append(av)
        av.append(av.makeelement(qn("a:gd"), {"name": "adj", "fmla": f"val {int(100000 * radius / min(pw, ph))}"}))
        return pic, px, py, pw, ph

    def title(self, s, text, kicker=None):
        if kicker:
            self.text(s, M, 0.44, 12.0, 0.32, kicker, size=14, color=D_SECOND if self.dark else SECOND, name="Kicker")
        self.text(s, M, 0.74, 12.05, 0.72, text, size=34, font=HEAD, name="Title")

    def footer(self, s, label="Dry-Bin Guard · Namma AI Hackathon PS3"):
        c = D_MUTED if self.dark else MUTED
        self.text(s, M, 7.0, 8, 0.28, label, size=10, color=c)
        self.text(s, 11.69, 7.0, 1.0, 0.28, str(self.count), size=10, color=c, align=PP_ALIGN.RIGHT)

    def add_notes(self, s, speaker: str, script: str, slide_title: str, main=True):
        s.notes_slide.notes_text_frame.text = f"[{speaker}] {script}" if speaker else script
        if main:
            self.notes.append({"slide": self.count, "title": slide_title, "speaker": speaker, "script": script})

    def table(self, s, x, y, w, col_w, header, rows, size=12, row_h=0.32, cell_colors=None, aligns=None):
        """Quiet table: dark warm header, paper zebra. cell_colors[(r, c)] = (fill, text colour)."""
        shape = s.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w),
                                   Inches(row_h * (len(rows) + 1)))
        tbl = shape.table
        tblPr = tbl._tbl.tblPr
        tblPr.set("firstRow", "1")
        tblPr.set("bandRow", "0")
        sid = tblPr.find(qn("a:tableStyleId"))
        if sid is not None:
            sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"    # "No Style, Table Grid"
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(cw)
        for r_i in range(len(rows) + 1):
            tbl.rows[r_i].height = Inches(row_h)
            vals = header if r_i == 0 else rows[r_i - 1]
            for c_i, v in enumerate(vals):
                cell = tbl.cell(r_i, c_i)
                cell.margin_left = cell.margin_right = Inches(0.08)
                cell.margin_top = cell.margin_bottom = Inches(0.02)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cc = (cell_colors or {}).get((r_i - 1, c_i)) if r_i else None
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb("2B2722" if r_i == 0 else (cc[0] if cc and cc[0] else
                                                                           (CARD if r_i % 2 == 0 else PAGE)))
                self._cell_borders(cell)
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                p.alignment = (aligns or {}).get(c_i, PP_ALIGN.LEFT)
                r = p.add_run()
                r.text = str(v)
                r.font.size = Pt(size)
                r.font.name = BODY
                r.font.bold = False
                r.font.color.rgb = rgb(D_INK if r_i == 0 else (cc[1] if cc and len(cc) > 1 else INK))
        return shape

    @staticmethod
    def _cell_borders(cell):
        tcPr = cell._tc.get_or_add_tcPr()
        for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
            for old in tcPr.findall(qn(tag)):
                tcPr.remove(old)
            ln = tcPr.makeelement(qn(tag), {"w": "0"})
            ln.append(ln.makeelement(qn("a:noFill"), {}))
            tcPr.append(ln)
        # schema order: borders must precede the fill
        fill = tcPr.find(qn("a:solidFill"))
        if fill is not None:
            tcPr.remove(fill)
            tcPr.append(fill)

    def chart_style(self, chart, colors, size=12, max_val=None, number_format="0.0", legend=True):
        chart.font.size = Pt(size)
        chart.font.name = BODY
        chart.font.color.rgb = rgb(SECOND)
        plot = chart.plots[0]
        plot.gap_width = 70
        plot.overlap = -8
        for i, ser in enumerate(plot.series):
            ser.format.fill.solid()
            ser.format.fill.fore_color.rgb = rgb(colors[i % len(colors)])
            ser.format.line.fill.background()
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format = number_format
        dl.number_format_is_linked = False
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        dl.font.size = Pt(size)
        dl.font.color.rgb = rgb(SECOND)
        va = chart.value_axis
        va.has_major_gridlines = True
        va.major_gridlines.format.line.color.rgb = rgb(HAIR)
        va.format.line.fill.background()
        va.tick_labels.font.size = Pt(size - 1)
        va.tick_labels.font.color.rgb = rgb(MUTED)
        if max_val:
            va.maximum_scale = max_val
        va.minimum_scale = 0
        ca = chart.category_axis
        ca.tick_labels.font.size = Pt(size)
        ca.tick_labels.font.color.rgb = rgb(INK)
        ca.format.line.color.rgb = rgb(HAIR)
        chart.has_legend = legend
        if legend:
            chart.legend.position = XL_LEGEND_POSITION.TOP
            chart.legend.include_in_layout = False
            chart.legend.font.size = Pt(size)
            chart.legend.font.color.rgb = rgb(SECOND)


# ---------------------------------------------------------------------------------------- build
def build(results: Path, from_day: bool, out_pptx: Path) -> dict:
    USED.clear()
    team = read_json(SLIDES / "team.json")
    members = [m for m in team.get("members", []) if m][:4] or ["Speaker 1"]
    spk = lambda i: members[min(i, len(members) - 1)]  # noqa: E731

    runs, primary = load_runs(results)
    pb, ps = primary["bench"], run_stats(primary)
    pred_src = rel(primary["dir"] / "predictions.csv")
    machine = machine_label(pb)
    on_pi = is_pi(pb)
    if not from_day:
        banner = "Laptop/CI results — Pi results added on the day"
    elif on_pi:
        banner = f"Measured live on {machine}"
    else:
        banner = f"Results from {machine} (not a Raspberry Pi)"

    lb = leaderboard.compute()
    modes = mode_config_map(lb)
    lb_src = "benchmarks/results/*/<config>__<labelset>__test.json (scripts/leaderboard.py)"
    split_n = {sp: sum(len(read_csv(p)) for p in (ROOT / "benchmarks" / "splits").glob(f"*_{sp}.csv"))
               for sp in ("tune", "test")}
    per_set_test = len(read_csv(ROOT / "benchmarks" / "splits" / "wet_dry_test.csv"))
    cpp = {f.stem: read_json(f) for f in sorted((ROOT / "benchmarks" / "results" / "cpp").glob("*.json"))}
    cpp_ci = {Path(r["model"]).name: r for r in cpp.get("ci-arm64", [])}
    agree = read_json(ROOT / "benchmarks" / "results" / "int8_agreement.json")
    manifest = read_json(ROOT / "models" / "export_manifest.json")
    fast, rec, acc_m = modes.get("fast"), modes.get("recommended"), modes.get("accurate")

    rows = primary["rows"]
    ann = results / "annotated"
    ok_rows = sorted([r for r in rows if r["correct"] == "1" and r.get("low_confidence") != "1"],
                     key=lambda r: -float(r["confidence"]))
    succ_img = next(((ann / f"{Path(r['image']).stem}.jpg", r) for r in ok_rows
                     if (ann / f"{Path(r['image']).stem}.jpg").exists()), None)

    d = Deck()

    # ============================================================== 1. Title (dark)
    s = d.slide(dark=True)
    d.icon(s, M, 0.84, 0.56, "recycle", color="green")
    d.text(s, M, 1.68, 7.4, 1.1, "Dry-Bin Guard", size=60, font=HEAD, name="Title")
    d.text(s, M, 2.8, 7.2, 1.0, "Offline edge-AI waste triage on a Raspberry Pi with ExecuTorch",
           size=24, color=D_SECOND, line_spacing=1.05)
    d.text(s, M, 3.96, 7.2, 0.4, "Pretrained models only · No cloud · ExecuTorch + XNNPACK", size=15, color=D_MUTED)
    d.text(s, M, 5.0, 7.2, 1.3, [
        [(team.get("team_name", "[Team name]"), {"size": 22, "font": HEAD, "color": D_INK})],
        [(" · ".join(members), {"color": D_SECOND})],
        [(team.get("college", "[College]"), {"color": D_SECOND})]], size=16, para_space=2)
    if succ_img:
        d.picture(s, succ_img[0], 8.4, 0.64, 4.29, 6.2, radius=0.12, valign="middle")
    d.text(s, M, 7.0, 9, 0.28, "Namma AI Hackathon · nasscom CoE IoT & AI + Arm · Problem Statement 3",
           size=10, color=D_MUTED)
    d.add_notes(s, spk(0), f"Hi, we are {team.get('team_name', 'our team')}. This is Dry-Bin Guard: offline waste "
                "triage on a Raspberry Pi, running pretrained models through ExecuTorch.", "Title")

    # ============================================================== 2. Problem
    s = d.slide()
    d.title(s, "One wet item can spoil a whole bale of dry recyclables", kicker="The problem")
    items = [
        ("biohazard", "Contamination", "A banana peel or leftover food in the dry bin soils the paper and plastic "
                                       "around it, and the bale loses its resale value."),
        ("hand", "Hand-sorting", "Sanitation workers pick the contamination out by hand, exposed to rotting food "
                                 "and sharps."),
        ("wifioff", "No Wi-Fi", "Basement MRFs, hostel messes and apartment collection points rarely have "
                                "connectivity, so cloud AI is not an option."),
    ]
    y = 1.84
    for ic, head, body in items:
        d.icon(s, M, y + 0.04, 0.4, ic)
        d.text(s, 1.28, y, 5.9, 0.44, head, size=22, font=HEAD)
        d.text(s, 1.28, y + 0.46, 5.9, 0.8, body, size=16, color=SECOND, line_spacing=1.08)
        y += 1.4
    d.text(s, M, 6.1, 6.6, 0.5, [[("So the sorting has to happen ", {}), ("at the bin, offline", {"color": GREEN_D})]],
           size=22, font=HEAD)
    photo = ROOT / "samples" / "images" / "img_17.jpg"
    if photo.exists():
        _, px, py, pw, ph = d.picture(s, photo, 7.68, 1.84, 5.05, 4.6, radius=0.12)
        d.text(s, px, py + ph + 0.1, pw, 0.3, photo_credit(photo.name), size=10, color=MUTED)
    d.footer(s)
    d.add_notes(s, spk(0), "One wet banana peel in a dry bin can spoil a whole bale of recyclables, and then a "
                "sanitation worker sorts it by hand. Basement MRFs, hostel messes and apartment collection "
                "points need help most, but rarely have Wi-Fi, so cloud AI is not an option.", "Problem")

    # ============================================================== 3. Solution at a glance
    s = d.slide()
    d.title(s, "Export once on a laptop, classify offline on the Pi", kicker="Solution at a glance")
    sizes = sorted({r["lap"]["model_size_mb"] for r in (fast, rec, acc_m) if r})
    size_txt = f"{num(sizes[0], '{:.1f}', lb_src)}–{num(sizes[-1], '{:.1f}', lb_src)} MB"

    def lane(y, label, icon_name, steps, highlight_last):
        d.box(s, M, y, 12.05, 1.96, fill=CARD, radius=0.16)
        d.icon(s, M + 0.28, y + 0.26, 0.3, icon_name)
        d.text(s, M + 0.7, y + 0.24, 6, 0.36, label, size=15, color=SECOND, anchor=MSO_ANCHOR.MIDDLE)
        bw, gap, x0 = 2.06, 0.32, M + 0.28
        for i, (head, sub) in enumerate(steps):
            bx = x0 + i * (bw + gap)
            last = highlight_last and i == len(steps) - 1
            d.box(s, bx, y + 0.8, bw, 0.92, fill=GREEN if last else PAGE, line=None if last else HAIR, radius=0.1)
            d.text(s, bx + 0.08, y + 0.88, bw - 0.16, 0.38, head, size=15, color=WHITE if last else INK,
                   align=PP_ALIGN.CENTER)
            d.text(s, bx + 0.08, y + 1.24, bw - 0.16, 0.44, sub, size=12, color=WHITE if last else MUTED,
                   align=PP_ALIGN.CENTER)
            if i < len(steps) - 1:
                d.box(s, bx + bw + 0.1, y + 1.14, 0.12, 0.24, fill=BAR2, shape=MSO_SHAPE.CHEVRON)
    lane(1.64, "Laptop · once, ahead of time", "laptop",
         [("Pretrained model", "torchvision · Arm · MobileCLIP"), ("torch.export", "capture the graph"),
          ("PT2E INT8", "8-bit, per-channel"), ("XNNPACK lower", "fast Arm CPU kernels"),
          (".pte file", size_txt)], False)
    d.box(s, 10.82, 3.68, 0.2, 0.3, fill=BAR1, shape=MSO_SHAPE.DOWN_ARROW)
    d.text(s, 11.12, 3.64, 1.6, 0.38, "copy .pte", size=12, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    lane(4.08, "Raspberry Pi · offline, no network", "chip",
         [("Photo", "organiser image"), ("Preprocess", "resize and crop"), ("ExecuTorch", "XNNPACK on Arm NEON"),
          ("Mapper / CLIP", "fine classes → labels"), ("Label + flag", "best category, low confidence")], True)
    d.text(s, M, 6.3, 12, 0.4, "No training · No cloud · No Wi-Fi needed", size=16, color=SECOND)
    d.footer(s)
    d.add_notes(s, spk(1), "So everything runs on the Pi. We export pretrained models once on a laptop, with no "
                "training, into an ExecuTorch file, quantised to eight bit and running on XNNPACK. Then it is photo "
                "in, waste category out, plus a confidence flag.", "Solution")

    # ============================================================== 4. How it works
    s = d.slide()
    d.title(s, "Turning a pretrained model into your categories", kicker="How it works")
    d.box(s, M, 1.64, 6.92, 5.12, fill=CARD, radius=0.16)
    d.text(s, M + 0.32, 1.92, 6.3, 0.44, "Confidence-Weighted Ontology Mapper", size=22, font=HEAD)
    mapper_run = next((r for r in runs if r["name"] == "fast"), None) or primary
    ex_src = rel(mapper_run["dir"] / "predictions.csv")
    cand = []
    for r in mapper_run["rows"]:
        t3 = parse_top3(r["top3"])
        if r["correct"] == "1" and r.get("low_confidence") != "1" and len(t3) == 3 and t3[0][1] < 0.6:
            cand.append((float(r["confidence"]) / max(t3[0][1], 1e-6), r, t3))
    first_cls, first_cat = "banana", "Wet"
    if cand:
        _, ex, t3 = max(cand, key=lambda c: c[0])
        first_cls, first_cat = t3[0][0], ex["best_category"]
    d.text(s, M + 0.32, 2.44, 6.3, 0.8, f"ImageNet says “{first_cls}”, not “{first_cat}”. We add up the "
           "probability of every fine class that belongs to each category, using a small JSON taxonomy.",
           size=15, color=SECOND, line_spacing=1.05)
    if cand:
        y = 3.6
        for name, p in t3:
            d.text(s, M + 0.32, y, 1.7, 0.36, name, size=14, anchor=MSO_ANCHOR.MIDDLE)
            bw_ = max(0.08, 4.0 * p)
            d.box(s, M + 2.1, y + 0.07, bw_, 0.22, fill=BAR1, radius=0.04)
            d.text(s, M + 2.2 + bw_, y, 0.7, 0.36, num(p, "{:.2f}", ex_src), size=14, color=SECOND,
                   anchor=MSO_ANCHOR.MIDDLE)
            y += 0.44
        d.hairline(s, M + 0.32, y + 0.12, 6.28)
        k = mapper_run["bench"].get("top_k", 5)
        d.text(s, M + 0.32, y + 0.24, 6.3, 0.5, [[(f"Sum of top {k}  ", {"color": SECOND, "size": 16, "font": BODY}),
                                                  (f"{ex['best_category']} {num(float(ex['confidence']), '{:.2f}', ex_src)}",
                                                   {"color": GREEN_D}),
                                                  (f"    top class alone {num(t3[0][1], '{:.2f}', ex_src)}",
                                                   {"color": MUTED, "size": 15, "font": BODY})]],
               size=24, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
        d.text(s, M + 0.32, 6.28, 6.3, 0.3, f"Real example: {ex['image']} from our sample run", size=11, color=MUTED)
    cx, cw = 7.84, 4.85
    d.box(s, cx, 1.64, cw, 5.12, fill=CARD, radius=0.16)
    d.text(s, cx + 0.32, 1.92, cw - 0.6, 0.44, "Zero-shot CLIP mode", size=22, font=HEAD)
    d.text(s, cx + 0.32, 2.44, cw - 0.6, 0.8, "We describe waste in words. The Pi compares each photo with those "
           "descriptions, so any label names become a classifier.", size=15, color=SECOND, line_spacing=1.05)
    tax = read_json(ROOT / "taxonomies" / "wet_dry.json")
    yy = 3.6
    for lab in ("Wet", "Dry"):
        d.text(s, cx + 0.32, yy, 0.6, 0.34, lab, size=14, color=SECOND, anchor=MSO_ANCHOR.MIDDLE)
        xx = cx + 0.96
        for c in tax["clip"]["concepts"][lab][:3]:
            tw = len(c) * 12 * 0.0072 + 0.28
            if xx + tw > cx + cw - 0.24:
                break
            xx += d.tag(s, xx, yy, c, fill=PAGE, color=INK) + 0.08
        yy += 0.46
    d.box(s, cx + 0.32, 4.68, cw - 0.64, 0.92, fill=DARK, radius=0.1)
    d.text(s, cx + 0.48, 4.72, cw - 0.9, 0.84, [[("$ ", {"color": D_MUTED}),
                                                 ("python scripts/new_taxonomy.py \\", {"color": D_INK})],
                                                [("    --labels Organic Inorganic", {"color": D_INK})]],
           size=13, font=MONO, anchor=MSO_ANCHOR.MIDDLE)
    d.text(s, cx + 0.32, 5.8, cw - 0.6, 0.8, "One command builds both the ImageNet taxonomy and the CLIP text "
           "embeddings, offline on the Pi too.", size=14, color=SECOND)
    d.footer(s)
    d.add_notes(s, spk(1), "ImageNet models say banana, not wet. Our ontology mapper adds up every class that "
                "belongs to your category. Our CLIP mode goes further: we describe waste in words, so any label "
                "names you give us become a classifier in one command.", "How it works")

    # ============================================================== 5. Live results
    s = d.slide()
    d.title(s, "Prediction vs label for every image", kicker="Live results")
    if from_day and on_pi:
        d.tag(s, M, 1.5, banner, fill=CARD, color=GREEN_D, size=13, h=0.36)
    else:
        d.tag(s, M, 1.5, banner, fill=AMBER_TINT, color=AMBER_D, line=None, size=13, h=0.36)
    show = rows if len(rows) <= 14 else rows[:13]
    trows, colors = [], {}
    for i, r in enumerate(show):
        ok = r["correct"] == "1" if r["truth"] else None
        trows.append([Path(r["image"]).name[:22], r["truth"] or "—", r["pred"],
                      "—" if ok is None else ("✓" if ok else "✗")])
        if ok is not None:
            colors[(i, 3)] = (None, GREEN_D if ok else RED)
        if r.get("low_confidence") == "1":
            colors[(i, 2)] = (AMBER_TINT, AMBER_D)
    if len(rows) > len(show):
        trows.append([f"+{len(rows) - len(show)} more on backup slides", "", "", ""])
    tb_h = min(4.8, 0.32 * (len(trows) + 1))
    d.table(s, M, 2.04, 4.8, [2.0, 1.0, 1.2, 0.6], ["Image", "Truth", "Predicted", "OK"], trows, size=11,
            row_h=tb_h / (len(trows) + 1), cell_colors=colors, aligns={3: PP_ALIGN.CENTER})
    sx = 5.76
    for big, small, col in [
            (f"{num(ps['forced'], '{}', pred_src)}/{num(ps['n'], '{}', pred_src)}", "correct", INK),
            (num(100 * ps["acc"], "{:.1f}%", pred_src) if ps["acc"] is not None else "—", "accuracy", GREEN_D),
            (num(ps["flagged"], "{}", pred_src), "flagged for a human", AMBER_D)]:
        d.box(s, sx, 2.04, 2.2, 1.12, fill=CARD, radius=0.12)
        d.text(s, sx + 0.24, 2.1, 1.8, 0.62, big, size=32, font=HEAD, color=col)
        d.text(s, sx + 0.24, 2.7, 1.8, 0.34, small, size=13, color=SECOND)
        sx += 2.36
    mdl = (pretty_model(pb["model_files"][0]) if len(pb.get("model_files", [])) == 1 else pb.get("model_file"))
    d.text(s, 5.76, 3.28, 6.97, 0.32, f"Mode {primary['name']} · {mdl} · {machine}", size=12, color=MUTED)
    low_rows = sorted([r for r in rows if r.get("low_confidence") == "1" or r["pred"] == "REVIEW"],
                      key=lambda r: float(r["confidence"]))
    bad_rows = [r for r in rows if r["truth"] and r["correct"] == "0"]
    second = (bad_rows[0], "Wrong") if bad_rows else ((low_rows[0], "Flagged") if low_rows else None)
    samples = []
    if succ_img:
        samples.append((succ_img[0], succ_img[1], "Confident"))
    if second and (ann / f"{Path(second[0]['image']).stem}.jpg").exists():
        samples.append((ann / f"{Path(second[0]['image']).stem}.jpg", second[0], second[1]))
    ix = 5.76
    for path, r, lab in samples:
        _, px, py, pw, ph = d.picture(s, path, ix, 3.68, 3.4, 2.68, align="left")
        t3 = parse_top3(r["top3"])
        if lab == "Confident":
            why = f"{r['best_category']} at {float(r['confidence']):.2f}, top match “{t3[0][0] if t3 else '?'}”"
            col = GREEN_D
        else:
            why = (f"best guess {r['best_category']} at {float(r['confidence']):.2f}. It saw "
                   f"“{t3[0][0] if t3 else '?'}”, so a human checks it")
            col = RED if lab == "Wrong" else AMBER_D
        d.text(s, ix, py + ph + 0.08, 3.36, 0.62, [[(lab + ": ", {"color": col}), (why, {"color": SECOND})]], size=12)
        ix += 3.56
    d.footer(s)
    flag_line = (f"and {ps['flagged']} flagged for a human" if ps["flagged"] else "with nothing flagged")
    spoken = lambda v: f"{v:.1f}".rstrip("0").rstrip(".")  # noqa: E731
    d.add_notes(s, spk(2), f"Results on {ps['n']} labelled images, on the {machine}: {ps['forced']} of {ps['n']} "
                f"correct, that is {spoken(100 * ps['acc'])} percent, {flag_line}. Green is a confident success; on "
                "the right the model was unsure, so it flags instead of guessing.", "Live results")

    # ============================================================== 6. Edge performance
    s = d.slide()
    d.title(s, "Size, speed and memory on the device", kicker="Edge performance")
    order = [n for n in ("fast", "recommended", "accurate") if any(r["name"] == n for r in runs)] or [primary["name"]]
    trows, chart_cats, chart_run, chart_ci = [], [], [], []
    for name in order:
        r = next(x for x in runs if x["name"] == name)
        b = r["bench"]
        src = rel(r["dir"] / "benchmark.json")
        files = b.get("model_files") or [b["model_file"]]
        dele = [delegation_pct(f) for f in files]
        cci = cpp_ci.get(files[0]) if len(files) == 1 else None
        lbr = modes.get(name)
        ci_med = lbr["ci"]["latency_ms"]["median"] if lbr and lbr.get("ci") else None
        trows.append([name, " + ".join(pretty_model(f) for f in files), num(b["model_size_mb"], "{:.1f} MB", src),
                      f"{num(b['latency_ms']['median'], '{:.1f}', src)} / {num(b['latency_ms']['p95'], '{:.1f}', src)} ms",
                      num(b["memory_mb"]["peak_rss"], "{:.0f} MB", src) if b["memory_mb"].get("peak_rss") else "n/a",
                      num(cci["peak_rss_mb"], "{:.1f} MB", "benchmarks/results/cpp/ci-arm64.json") if cci else "—",
                      " / ".join(num(v, "{:.1f}%", sf) if v is not None else "—" for v, sf in dele)])
        chart_cats.append(name)
        chart_run.append(round(b["latency_ms"]["median"], 1))
        chart_ci.append(round(ci_med, 1) if ci_med is not None else 0)
    d.table(s, M, 1.64, 12.05, [1.5, 2.6, 1.25, 2.1, 1.45, 1.7, 1.45],
            ["Mode", "Model", ".pte size", "Median / p95",
             "Python RSS", "C++ RSS (ARM64)", "Ops on XNNPACK"], trows, size=13, row_h=0.42)
    cd = CategoryChartData()
    cd.categories = chart_cats
    cd.add_series(f"{machine}", chart_run)
    has_ci = any(chart_ci)
    if has_ci:
        cd.add_series("CI ARM64 runner (Pi stand-in)", chart_ci)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(M), Inches(3.64), Inches(7.0), Inches(3.2), cd)
    # accent goes to the series closest to the Pi
    colors_ = [GREEN, BAR2] if on_pi or not has_ci else [BAR2, GREEN]
    d.chart_style(gf.chart, colors_, size=12, number_format='0.0" ms"')
    anchor = lb["anchor"]
    arm_ms = leaderboard.ARM_PI5_R50_MS
    cpp_vals = sorted(r["peak_rss_mb"] for r in cpp.get("ci-arm64", []))
    rx = 8.16
    if cpp_vals:
        cs = "benchmarks/results/cpp/ci-arm64.json"
        d.text(s, rx, 3.72, 4.57, 0.62, f"{num(cpp_vals[0], '{:.1f}', cs)}–{num(cpp_vals[-1], '{:.1f}', cs)} MB",
               size=32, font=HEAD)
        d.text(s, rx, 4.34, 4.57, 0.7, "peak RAM with our C++ runner on ARM64, no Python, same outputs",
               size=14, color=SECOND)
    d.hairline(s, rx, 5.16, 4.57)
    d.text(s, rx, 5.32, 4.57, 0.62, num(arm_ms, "{:.1f} ms", "scripts/leaderboard.py (Arm model card)"),
           size=32, font=HEAD)
    d.text(s, rx, 5.94, 4.57, 0.7, [[("Arm's ResNet-50 INT8 on a real Pi 5, ", {}),
                                     (num(anchor, "{:.2f}", lb_src), {}), ("× our CI ARM64 time", {})]],
           size=14, color=SECOND)
    d.footer(s)
    rr = next((x for x in runs if x["name"] == "recommended"), primary)
    rb = rr["bench"]
    rfile = (rb.get("model_files") or [rb["model_file"]])[0]
    rdel = delegation_pct(rfile)[0]
    rcpp = cpp_ci.get(rfile)
    d.add_notes(s, spk(2), f"The recommended {pretty_model(rfile)} model is {rb['model_size_mb']:.1f} "
                f"megabytes and takes {rb['latency_ms']['median']:.1f} milliseconds per image on {machine}. "
                + (f"A plain C++ runner needs only {rcpp['peak_rss_mb']:.0f} megabytes of RAM, " if rcpp else "")
                + (f"and {rdel:.1f} percent of operations run on XNNPACK." if rdel else ""), "Edge performance")

    # ============================================================== 7. Honest benchmark
    s = d.slide()
    d.title(s, f"Tested on {num(split_n['test'], '{}', 'benchmarks/splits/*_test.csv')} held-out photos it never saw",
            kicker="Honest benchmark")
    trio = [(n, r) for n, r in (("Original (fast)", fast), ("Recommended", rec), ("Accurate (CLIP)", acc_m)) if r]
    cd = CategoryChartData()
    cd.categories = [n for n, _ in trio]
    for ls, label in (("wet_dry", "Wet/Dry"), ("recyclable", "Recyclable")):
        cd.add_series(label, [round(100 * r["acc"][ls]["forced_accuracy"], 1) for _, r in trio])
        for _, r in trio:
            num(100 * r["acc"][ls]["forced_accuracy"], "{:.1f}", lb_src)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(M), Inches(1.64), Inches(7.3), Inches(4.7), cd)
    d.chart_style(gf.chart, [BAR1, BAR2], size=13, max_val=100, number_format='0.0"%"', legend=False)
    # only the CLIP group carries the accent
    for si, ser in enumerate(gf.chart.plots[0].series):
        pt = ser.points[len(trio) - 1]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(GREEN if si == 0 else GREEN_SOFT)
    d.text(s, M, 6.4, 7.3, 0.4, f"Left bar Wet/Dry, right bar Recyclable · % answered correctly · n = "
           f"{num(per_set_test, '{}', 'benchmarks/splits/wet_dry_test.csv')} per label set", size=12, color=MUTED)
    gain = (acc_m["mean"] - fast["mean"]) * 100 if acc_m and fast else None
    p_mid = acc_m["mean"] if acc_m else 0.9
    ci95 = 196 * math.sqrt(p_mid * (1 - p_mid) / per_set_test)
    rx = 8.32
    if gain is not None:
        d.text(s, rx, 1.64, 4.41, 0.9, f"+{num(gain, '{:.1f}', lb_src)} pts", size=54, font=HEAD, color=GREEN_D)
        d.text(s, rx, 2.56, 4.41, 0.4, [[("mean accuracy, original ", {}), (num(100 * fast["mean"], "{:.1f}%", lb_src), {"color": INK}),
                                          (" → CLIP ", {}), (num(100 * acc_m["mean"], "{:.1f}%", lb_src), {"color": INK})]],
               size=15, color=SECOND)
    d.hairline(s, rx, 3.16, 4.41)
    facts = [(num(split_n["test"], "{}", "benchmarks/splits/*_test.csv"), "held-out TEST photos from RealWaste "
              "landfill images and TrashNet"),
             (num(split_n["tune"], "{}", "benchmarks/splits/*_tune.csv"), "separate TUNE photos for every decision: "
              "prompts, top-k, weights"),
             (f"±{num(ci95, '{:.1f}', 'computed: 1.96·sqrt(p(1-p)/n)')}", "points of noise at 95%, so small gaps "
              "are ties")]
    fy = 3.32
    for big, txt in facts:
        d.text(s, rx, fy, 1.3, 0.5, big, size=24, font=HEAD, anchor=MSO_ANCHOR.TOP)
        d.text(s, rx + 1.36, fy + 0.04, 3.05, 0.7, txt, size=14, color=SECOND)
        fy += 0.86
    d.text(s, rx, fy + 0.04, 4.41, 0.6, "Nothing was tuned on TEST photos or on organiser images", size=14,
           color=INK)
    d.footer(s)
    d.add_notes(s, spk(3), f"We did not just test on our own photos: on {split_n['test']} held-out images from two "
                f"public datasets, the original pipeline scored {100 * fast['mean']:.1f} percent, the recommended mode "
                f"{100 * rec['mean']:.1f}, and CLIP {100 * acc_m['mean']:.1f} percent. Nothing was tuned on test "
                "images, or on yours.", "Honest benchmark")

    # ============================================================== 8. Impact (dark)
    s = d.slide(dark=True)
    d.title(s, "Who benefits, and why offline matters", kicker="Impact")
    d.text(s, M, 1.64, 6, 0.34, "Who benefits", size=14, color=D_MUTED)
    ben = [("hand", "Sanitation workers", "fewer contaminated batches to sort by hand"),
           ("truck", "MRF operators", "a cleaner dry stream and better bale value"),
           ("building", "Hostel, mess and apartment managers", "see where segregation fails"),
           ("users", "Residents and students", "instant feedback at the bin")]
    y = 2.08
    for ic, head, body in ben:
        d.icon(s, M, y + 0.04, 0.34, ic, color="light")
        d.text(s, M + 0.6, y, 5.9, 0.36, head, size=17)
        d.text(s, M + 0.6, y + 0.36, 5.9, 0.36, body, size=14, color=D_SECOND)
        y += 0.84
    d.text(s, 7.52, 1.64, 5, 0.34, "Why offline", size=14, color=D_MUTED)
    why = [("wifioff", "No Wi-Fi needed", "works in basements and service areas"),
           ("rupee", "Low cost", "a Raspberry Pi, no cloud subscription"),
           ("shield", "Private", "no photo of anyone's waste leaves the building")]
    y = 2.08
    for ic, head, body in why:
        d.icon(s, 7.52, y + 0.04, 0.34, ic, color="light")
        d.text(s, 8.12, y, 4.6, 0.36, head, size=17)
        d.text(s, 8.12, y + 0.36, 4.6, 0.36, body, size=14, color=D_SECOND)
        y += 0.84
    d.hairline(s, M, 5.6, 12.05)
    d.text(s, M, 5.76, 12, 0.4, [[("Next  ", {"color": D_MUTED}),
                                  ("a camera trigger above the bin and per-bin contamination logs", {"color": D_SECOND})]],
           size=15)
    d.text(s, M, 6.2, 12, 0.7, "Dry-Bin Guard: sort it before it spoils", size=30, font=HEAD)
    d.footer(s)
    d.add_notes(s, spk(3), "That helps sanitation workers, MRF operators and hostel managers: offline, cheap, and "
                "no photo leaves the building. Next would be a camera above the bin. Dry-Bin Guard: sort "
                "it before it spoils.", "Impact")

    # ============================================================== Backup divider
    s = d.slide(dark=True)
    d.text(s, M, 2.6, 12, 1.0, "Backup", size=48, font=HEAD)
    d.text(s, M, 3.6, 12, 1.2, "Leaderboard · INT8 vs FP32 · per-image results · glossary · limitations · "
           "judge questions · reproduce", size=18, color=D_SECOND)
    d.footer(s, label="Dry-Bin Guard · backup")
    d.add_notes(s, "", "Backup slides for questions.", "Backup", main=False)

    # ============================================================== B: leaderboard
    s = d.slide()
    d.title(s, "Full TEST leaderboard", kicker="Backup · benchmark")
    rows_lb, colors = [], {}
    for i, r in enumerate(lb["rows"], 1):
        tag = next((m for m, rr in modes.items() if rr["c"] == r["c"]), "")
        ci = r["ci"]["latency_ms"]["median"] if r["ci"] else None
        rows_lb.append([str(i), r["c"] + (f"  ({tag})" if tag else ""),
                        num(100 * r["acc"]["wet_dry"]["forced_accuracy"], "{:.1f}", lb_src),
                        num(100 * r["acc"]["recyclable"]["forced_accuracy"], "{:.1f}", lb_src),
                        num(100 * r["mean"], "{:.1f}", lb_src),
                        num(ci, "{:.1f}", lb_src) if ci is not None else "—",
                        num(r["pi"], "{:.0f}", lb_src) if r["pi"] is not None else "—",
                        num(r["alt"], "{:.0f}", lb_src) if r["alt"] is not None else "—",
                        num(r["lap"]["model_size_mb"], "{:.1f}", lb_src),
                        "yes" if r["ok"] else "no"])
        colors[(i - 1, 9)] = (None, GREEN_D if r["ok"] else RED)
        if tag:
            for c in range(9):
                colors[(i - 1, c)] = (CARD2, INK)
            colors[(i - 1, 9)] = (CARD2, GREEN_D if r["ok"] else RED)
    rh = min(0.33, 5.0 / (len(rows_lb) + 1))
    d.table(s, M, 1.56, 12.05, [0.4, 3.5, 0.95, 1.1, 0.85, 1.2, 1.15, 1.25, 0.75, 0.9],
            ["#", "Configuration", "Wet/Dry %", "Recyclable %", "Mean %", "CI ARM64 ms", "Pi est. (5×)",
             "Pi (Arm anchor)", "MB", "Budget"], rows_lb, size=11, row_h=rh,
            cell_colors=colors, aligns={i: PP_ALIGN.RIGHT for i in (2, 3, 4, 5, 6, 7, 8)})
    d.text(s, M, 6.68, 12.05, 0.3, f"Budget: Pi 5 median ≤ {leaderboard.BUDGET_MS:g} ms (5 × CI ARM64, as specified) "
           f"and peak RSS ≤ {leaderboard.BUDGET_MB:g} MB. Shaded rows are the three modes. Source: benchmarks/LEADERBOARD.md",
           size=10, color=MUTED)
    d.footer(s, label="Dry-Bin Guard · backup")
    d.add_notes(s, "", "Full leaderboard. Point at the three modes and the budget column.", "Leaderboard", main=False)

    # ============================================================== B: INT8 vs FP32 + dropped
    s = d.slide()
    d.title(s, "FP32 vs INT8, and what we dropped", kicker="Backup · models")
    ag_src = "benchmarks/results/int8_agreement.json"
    q_rows, colors = [], {}
    for model in ("resnet50", "resnet18", "mobilenet_v2", "efficientnet_b0"):
        mv = manifest.get(model, {}).get("variants", {})
        a = agree.get(f"{model}_fp32 vs {model}_int8", {})
        ag = [a.get(ls, {}).get("top1_agreement") for ls in ("wet_dry", "recyclable")]
        collapsed = all(x is not None and x < 0.5 for x in ag)
        q_rows.append([pretty_model(model),
                       num(mv["fp32"]["size_bytes"] / 1e6, "{:.1f} MB", "models/export_manifest.json") if "fp32" in mv else "—",
                       num(mv["int8"]["size_bytes"] / 1e6, "{:.1f} MB", "models/export_manifest.json") if "int8" in mv else "—",
                       " / ".join(num(100 * x, "{:.1f}%", ag_src) for x in ag if x is not None),
                       "INT8 collapsed, dropped (FP32 kept)" if collapsed else "INT8 kept"])
        colors[(len(q_rows) - 1, 4)] = (None, RED if collapsed else GREEN_D)
    clip_side = ROOT / "models" / "mobileclip2_s0_int8.json"
    clip_pte = ROOT / "models" / "mobileclip2_s0_fp32.pte"
    if clip_side.exists() and clip_pte.exists():
        cs = read_json(clip_side)
        q_rows.append(["MobileCLIP2-S0", num(clip_pte.stat().st_size / 1e6, "{:.1f} MB", rel(clip_pte)), "—",
                       f"cosine {num(cs['cosine_vs_eager'], '{:.2f}', rel(clip_side))}",
                       "INT8 collapsed, FP32 used (accurate mode)"])
        colors[(len(q_rows) - 1, 4)] = (None, SECOND)
    mv3 = manifest.get("mobilenet_v3_small", {}).get("variants", {}).get("int8")
    if mv3:
        q_rows.append(["MobileNetV3-Small", "—", num(mv3["size_bytes"] / 1e6, "{:.1f} MB", "models/export_manifest.json"),
                       f"top-5 overlap {num(mv3['top5_overlap_vs_eager'], '{}', 'models/export_manifest.json')}/5",
                       "INT8 collapsed, dropped"])
        colors[(len(q_rows) - 1, 4)] = (None, RED)
    d.table(s, M, 1.56, 12.05, [2.5, 1.45, 1.45, 3.15, 3.5],
            ["Model", "FP32 .pte", "INT8 .pte", "INT8 vs FP32 agreement (TUNE: Wet/Dry / Recyclable)", "Decision"],
            q_rows, size=13, row_h=0.44, cell_colors=colors)
    yb = 1.56 + 0.44 * (len(q_rows) + 1) + 0.4
    big = [r for r in lb["rows"] if r["lap"]["model_size_mb"] > 85]
    drops = [("Too big or over budget", ", ".join(f"{r['c']} ({r['lap']['model_size_mb']:.0f} MB)" for r in big) or "—"),
             ("TTA and ensembles", "under 1 point gain on TUNE for 2–7× the compute (benchmarks/TUNING.md)"),
             ("YOLO detector", "optional in the brief; the datasets show one item per photo, and COCO has few waste classes")]
    for head, body in drops:
        d.text(s, M, yb, 3.0, 0.4, head, size=15)
        d.text(s, M + 3.1, yb, 8.9, 0.4, body, size=15, color=SECOND)
        yb += 0.5
    d.footer(s, label="Dry-Bin Guard · backup")
    d.add_notes(s, "", "INT8 is checked against FP32 on every model; collapsed exports are dropped.", "INT8", main=False)

    # ============================================================== B: per-image results (all rows)
    per = 13
    chunks = [rows[i:i + per] for i in range(0, len(rows), per)] or [[]]
    for ci_, chunk in enumerate(chunks, 1):
        s = d.slide()
        d.title(s, f"Per-image results ({ci_}/{len(chunks)})", kicker=f"Backup · {banner}")
        trows, colors = [], {}
        for j, r in enumerate(chunk):
            ok = r["correct"] == "1" if r["truth"] else None
            trows.append([str((ci_ - 1) * per + j + 1), Path(r["image"]).name[:34], r["truth"] or "—", r["pred"],
                          r["top1_class"][:30], f"{float(r['confidence']):.2f}",
                          "flagged" if r.get("low_confidence") == "1" else "", "—" if ok is None else ("✓" if ok else "✗"),
                          f"{float(r['infer_ms']):.1f}"])
            if ok is not None:
                colors[(j, 7)] = (None, GREEN_D if ok else RED)
            if r.get("low_confidence") == "1":
                colors[(j, 6)] = (AMBER_TINT, AMBER_D)
        d.table(s, M, 1.56, 12.05, [0.45, 3.15, 1.3, 1.55, 2.6, 0.9, 0.95, 0.5, 0.65],
                ["#", "Image", "Truth", "Predicted", "Top class / concept", "Conf.", "Low conf.", "OK", "ms"],
                trows, size=11, row_h=0.36, aligns={5: PP_ALIGN.RIGHT, 8: PP_ALIGN.RIGHT, 7: PP_ALIGN.CENTER})
        d.text(s, M, 6.68, 12.05, 0.3, f"Mode {primary['name']} · {machine} · total {ps['forced']}/{ps['n']} correct · "
               f"source: {pred_src}", size=10, color=MUTED)
        d.footer(s, label="Dry-Bin Guard · backup")
        d.add_notes(s, "", "Full per-image table for the judges.", "Per-image", main=False)

    def def_list(s, items, cols=2, top=1.64, row_h=1.56, term_size=20, body_size=14):
        """Two-column definition list with hairlines: quieter than a grid of equal cards."""
        colw = (12.05 - 0.48 * (cols - 1)) / cols
        per_col = math.ceil(len(items) / cols)
        for i, (term, body) in enumerate(items):
            c, r = divmod(i, per_col)
            x, y = M + c * (colw + 0.48), top + r * row_h
            d.hairline(s, x, y, colw)
            d.text(s, x, y + 0.16, colw, 0.42, term, size=term_size, font=HEAD)
            d.text(s, x, y + 0.6, colw, row_h - 0.68, [body] if isinstance(body, list) else body,
                   size=body_size, color=SECOND, line_spacing=1.05)

    # ============================================================== B: glossary
    s = d.slide()
    d.title(s, "Glossary", kicker="Backup · terms")
    def_list(s, [("ExecuTorch", "PyTorch's runtime for phones and edge boards. It runs an exported model with no "
                                "Python model code."),
                 (".pte file", "One compact file with the model graph, weights and pre-compiled XNNPACK parts. The "
                               "only thing copied to the Pi."),
                 ("XNNPACK", "Optimised CPU kernels that use Arm NEON vector instructions. 'Delegated' ops run "
                             "inside it."),
                 ("INT8", "Weights stored as 8-bit integers plus a scale: about 4× smaller and faster. We check "
                          "each model still agrees with FP32."),
                 ("CLIP zero-shot", "Images and text mapped to the same space. We classify by comparing a photo "
                                    "with sentences we wrote, with no training."),
                 ("Ontology mapper", "Sums the probabilities of ImageNet classes per category using a JSON "
                                     "taxonomy, and flags low confidence.")])
    d.footer(s, label="Dry-Bin Guard · backup")
    d.add_notes(s, "", "Glossary for non-specialist judges.", "Glossary", main=False)

    # ============================================================== B: limitations
    s = d.slide()
    d.title(s, "Limitations", kicker="Backup · honesty")
    def_list(s, [("Benchmark photos are not your photos",
                  "RealWaste and TrashNet are Australian landfill and US studio photos, not Indian household "
                  "waste. Accuracy on organiser images will differ."),
                 ("Recyclable is harder than Wet/Dry",
                  [("Accurate mode scores ", {}),
                   (num(100 * acc_m["acc"]["wet_dry"]["forced_accuracy"], "{:.1f}%", lb_src), {"color": INK}),
                   (" on Wet/Dry but ", {}),
                   (num(100 * acc_m["acc"]["recyclable"]["forced_accuracy"], "{:.1f}%", lb_src), {"color": INK}),
                   (" on Recyclable: dirty cardboard and printed packaging look alike.", {})]),
                 ("Research-only CLIP licence",
                  "MobileCLIP2 weights use Apple's AMLR licence, for research and non-commercial use. Fine for a "
                  "hackathon; a product would use the BSD-licensed modes."),
                 ("The Pi is not measured yet",
                  "Pi 5 speed is estimated from CI ARM64 and Arm's numbers. Thermal throttling and the organisers' "
                  "OS image are untested until the day.")], row_h=2.4, body_size=15)
    d.footer(s, label="Dry-Bin Guard · backup")
    d.add_notes(s, "", "Be upfront about limitations.", "Limitations", main=False)

    # ============================================================== B: judge Q&A
    qa = judge_qa()
    per_q = 6
    for qi in range(0, len(qa), per_q):
        s = d.slide()
        d.title(s, f"Likely judge questions ({qi // per_q + 1}/{math.ceil(len(qa) / per_q)})", kicker="Backup · Q&A")
        def_list(s, qa[qi:qi + per_q], row_h=1.68, term_size=17, body_size=13)
        d.footer(s, label="Dry-Bin Guard · backup")
        d.add_notes(s, "", "Short answers; full versions in docs/PITCH.md.", "Q&A", main=False)

    # ============================================================== B: reproduce
    s = d.slide()
    d.title(s, "Reproduce it in 3 commands", kicker="Backup · repo")
    url = repo_url()
    d.text(s, M, 1.64, 12.05, 0.5, url, size=20, color=GREEN_D, anchor=MSO_ANCHOR.MIDDLE)
    d.box(s, M, 2.36, 12.05, 1.92, fill=DARK, radius=0.12)
    d.text(s, M + 0.32, 2.44, 11.5, 1.76, [[("$ ", {"color": D_MUTED}), (f"git clone {url}.git && cd dry-bin-guard", {"color": D_INK})],
                                           [("$ ", {"color": D_MUTED}), ("./run.sh setup", {"color": D_INK}),
                                            ("        # Windows: .\\run.ps1 setup", {"color": D_MUTED})],
                                           [("$ ", {"color": D_MUTED}), ("./run.sh demo", {"color": D_INK}),
                                            ("         # writes outputs/demo/results.md and annotated images", {"color": D_MUTED})]],
           size=16, font=MONO, anchor=MSO_ANCHOR.MIDDLE, para_space=6)
    d.text(s, M, 4.6, 12, 0.4, "On the Pi, on hackathon day", size=20, font=HEAD)
    d.box(s, M, 5.12, 12.05, 1.56, fill=CARD, radius=0.12)
    d.text(s, M + 0.32, 5.16, 11.5, 1.48, [[("bash pi/setup_pi.sh --offline", {})],
                                           [(".venv/bin/python tasks.py triage --images ~/org/all --labels ~/org/labels.csv \\", {})],
                                           [("    --out outputs/pi_run", {})],
                                           [(".venv/bin/python tasks.py slides --results outputs/pi_run", {})]],
           size=14, font=MONO, anchor=MSO_ANCHOR.MIDDLE)
    d.footer(s, label="Dry-Bin Guard · backup")
    d.add_notes(s, "", "Everything is open source and reproducible.", "Reproduce", main=False)

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    d.prs.core_properties.title = "Dry-Bin Guard"
    d.prs.core_properties.subject = "Namma AI Hackathon PS3: offline edge-AI waste triage with ExecuTorch"
    d.prs.save(out_pptx)
    return {"notes": d.notes, "banner": banner, "slides": d.count, "machine": machine, "primary": primary["name"]}


# ---------------------------------------------------------------------------------------- outputs
def write_script(info: dict, path: Path) -> float:
    words_total, lines = 0, []
    t = 0.0
    lines += ["# Speaker script (main deck, ~2 minutes)", "",
              "Generated by `scripts/make_slides.py` together with the deck, so the numbers match the slides. "
              f"Timing assumes {WPM} words per minute. The same text is in each slide's speaker notes.", "",
              "| Slide | Speaker | Start | Words | Seconds |", "|---|---|---|---|---|"]
    rows = []
    for n in info["notes"]:
        words = len(n["script"].split())
        secs = words / WPM * 60
        rows.append((n, words, secs, t))
        t += secs
        words_total += words
    for n, words, secs, start in rows:
        lines.append(f"| {n['slide']}. {n['title']} | {n['speaker']} | {int(start // 60)}:{int(start % 60):02d} | "
                     f"{words} | {secs:.0f} |")
    lines += [f"| **Total** | | | **{words_total}** | **{t:.0f} s ({int(t // 60)}:{int(t % 60):02d})** |", ""]
    for n, words, secs, start in rows:
        lines += [f"## Slide {n['slide']} — {n['title']} ({n['speaker']}, ~{secs:.0f} s)", "", n["script"], ""]
    lines += ["## Tips", "", "- Say the numbers exactly as written: they come from the results files.",
              "- Hand over with a look, not words; there is no time for \"now X will talk about\".",
              "- Rehearse twice with a timer. If you run long, cut the last sentence of slides 4 and 6.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return t


def verify(pptx: Path) -> list[str]:
    """Every number logged by num() must appear in the slide text, tables, charts or notes."""
    prs = Presentation(pptx)
    texts = []
    for sl in prs.slides:
        for sh in sl.shapes:
            if sh.has_text_frame:
                texts.append(sh.text_frame.text)
            if sh.has_table:
                texts += [c.text for r in sh.table.rows for c in r.cells]
            if sh.has_chart:
                if sh.chart.has_title:
                    texts.append(sh.chart.chart_title.text_frame.text)
                for p in sh.chart.plots:
                    for ser in p.series:
                        texts += [f"{v:.1f}" for v in ser.values]
        if sl.has_notes_slide:
            texts.append(sl.notes_slide.notes_text_frame.text)
    blob = "\n".join(texts)
    return sorted({u["text"] for u in USED if u["text"] not in blob})


def find_soffice() -> str | None:
    cands = [shutil.which("soffice"), shutil.which("libreoffice"),
             "/Applications/LibreOffice.app/Contents/MacOS/soffice",
             r"C:\Program Files\LibreOffice\program\soffice.exe"]
    return next((c for c in cands if c and Path(c).exists()), None)


def to_pdf(pptx: Path) -> Path | None:
    soffice = find_soffice()
    if not soffice:
        print("NOTE: LibreOffice not found, so no PDF. Install it (macOS: brew install --cask libreoffice; "
              "Windows: winget install TheDocumentFoundation.LibreOffice; Linux/Pi: sudo apt install libreoffice-impress) "
              "or export the PDF from PowerPoint/Keynote.")
        return None
    with tempfile.TemporaryDirectory() as prof:
        cmd = [soffice, f"-env:UserInstallation=file://{prof}", "--headless", "--convert-to", "pdf",
               "--outdir", str(pptx.parent), str(pptx)]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=300)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"NOTE: PDF conversion failed ({e}); the .pptx is fine.")
            return None
    pdf = pptx.with_suffix(".pdf")
    return pdf if pdf.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", help="results folder from `tasks.py triage/demo` (e.g. outputs/pi_run). "
                                      "Default: outputs/demo, marked as laptop/CI results")
    ap.add_argument("--out", default=str(SLIDES / "dry_bin_guard.pptx"))
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()

    results = Path(a.results) if a.results else ROOT / "outputs" / "demo"
    if not results.exists():
        sys.exit(f"{results} not found. Run `python tasks.py demo` first (or pass --results DIR).")
    out = Path(a.out)
    info = build(results, bool(a.results), out)
    secs = write_script(info, out.parent / "SPEAKER_SCRIPT.md")
    (out.parent / "deck_numbers.json").write_text(json.dumps(
        {"results": rel(results), "banner": info["banner"], "generated": time.strftime("%Y-%m-%d %H:%M"),
         "numbers": USED}, indent=1, default=str) + "\n")
    missing = verify(out)
    if missing:
        sys.exit(f"Numbers logged but not found in the deck: {missing}")
    print(f"wrote {rel(out)} ({info['slides']} slides; primary mode '{info['primary']}' on {info['machine']}; "
          f"'{info['banner']}')")
    print(f"wrote {rel(out.parent / 'SPEAKER_SCRIPT.md')} (main deck ≈ {secs:.0f} s at {WPM} wpm) and "
          f"{rel(out.parent / 'deck_numbers.json')} ({len(USED)} numbers, all verified on the slides)")
    if secs > 125:
        print("WARNING: the main-deck script is longer than ~2 minutes.")
    if not a.no_pdf:
        pdf = to_pdf(out)
        if pdf:
            print(f"wrote {rel(pdf)}")
    _ = os


if __name__ == "__main__":
    main()
