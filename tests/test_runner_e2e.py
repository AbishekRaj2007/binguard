"""End-to-end: run the real runner + report on 2 sample images with the committed INT8 .pte."""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PTE = ROOT / "models" / "mobilenet_v2_int8.pte"
pytest.importorskip("executorch.runtime")


@pytest.fixture()
def two_images(tmp_path):
    rows = list(csv.reader(open(ROOT / "samples" / "labels.csv")))[1:]
    pick = [next(r for r in rows if r[1] == "Wet"), next(r for r in rows if r[1] == "Dry")]
    d = tmp_path / "imgs"
    d.mkdir()
    for name, _ in pick:
        shutil.copy(ROOT / "samples" / "images" / name, d / name)
    labels = tmp_path / "labels.csv"
    labels.write_text("filename,label\n" + "".join(f"{n},{l.lower()}\n" for n, l in pick))  # case-insensitive
    return d, labels, pick


@pytest.mark.skipif(not PTE.exists(), reason="exported model missing")
def test_runner_and_report_end_to_end(tmp_path, two_images):
    d, labels, pick = two_images
    out = tmp_path / "run"
    cmd = [sys.executable, str(ROOT / "scripts" / "run_triage.py"), "--pte", str(PTE), "--images", str(d),
           "--labels", str(labels), "--taxonomy", str(ROOT / "taxonomies" / "wet_dry.json"), "--out", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr

    rows = list(csv.DictReader(open(out / "predictions.csv")))
    assert [r["image"] for r in rows] == sorted(n for n, _ in pick)
    for r in rows:
        assert r["pred"] in ("Wet", "Dry")              # forced decision by default
        assert r["pred"] == r["best_category"]
        assert r["low_confidence"] in ("0", "1")
        assert r["truth"] in ("Wet", "Dry")
        assert 0.0 <= float(r["confidence"]) <= 1.0
        assert float(r["infer_ms"]) > 0
        assert len(r["top3"].split(" | ")) == 3

    b = json.loads((out / "benchmark.json").read_text())
    assert b["num_images"] == 2 and b["warmup_runs"] == 5
    assert b["model_size_bytes"] == PTE.stat().st_size
    assert b["latency_ms"]["median"] > 0 and b["latency_ms"]["p95"] >= b["latency_ms"]["median"] * 0.5
    assert b["accuracy"]["total"] == 2
    assert b["versions"]["executorch"]
    assert b["memory_mb"]["peak_rss"] is None or b["memory_mb"]["peak_rss"] > 10

    rep = subprocess.run([sys.executable, str(ROOT / "scripts" / "report.py"), "--runs", str(out),
                          "--out", str(tmp_path / "rep")], capture_output=True, text=True, timeout=300)
    assert rep.returncode == 0, rep.stderr
    md = (tmp_path / "rep" / "results.md").read_text()
    assert "Forced-decision accuracy" in md and "Per-image results" in md and "top-1" in md.lower()
    assert len(list((tmp_path / "rep" / "annotated").glob("img_*.jpg"))) == 2


def test_runner_rejects_labels_not_in_taxonomy(tmp_path, two_images):
    d, _, pick = two_images
    bad = tmp_path / "bad.csv"
    bad.write_text("".join(f"{n},Plastic\n" for n, _ in pick))
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_triage.py"), "--pte", str(PTE),
                          "--images", str(d), "--labels", str(bad), "--out", str(tmp_path / "o")],
                         capture_output=True, text=True, timeout=600)
    assert res.returncode != 0 and "not in taxonomy" in res.stderr


def _run(args, timeout=600):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "run_triage.py"), *map(str, args)],
                          capture_output=True, text=True, timeout=timeout)


@pytest.mark.skipif(not PTE.exists(), reason="exported model missing")
def test_abstain_flag_restores_review(tmp_path):
    """--abstain must reproduce the old REVIEW behaviour exactly; default must never output REVIEW."""
    imgs = ROOT / "samples" / "images"
    labels = ROOT / "samples" / "labels.csv"
    for extra, d in (([], "forced"), (["--abstain"], "abstain")):
        res = _run(["--pte", PTE, "--images", imgs, "--labels", labels, "--out", tmp_path / d, "--quiet", *extra])
        assert res.returncode == 0, res.stderr
    forced = list(csv.DictReader(open(tmp_path / "forced" / "predictions.csv")))
    abst = list(csv.DictReader(open(tmp_path / "abstain" / "predictions.csv")))
    assert all(r["pred"] != "REVIEW" for r in forced)
    for f, a in zip(forced, abst):
        assert f["best_category"] == a["best_category"] and f["confidence"] == a["confidence"]
        assert a["pred"] == ("REVIEW" if f["low_confidence"] == "1" else f["pred"])
    b = json.loads((tmp_path / "forced" / "benchmark.json").read_text())["accuracy"]
    assert b["total"] == 26
    assert b["low_confidence"] == sum(int(r["low_confidence"]) for r in forced)


@pytest.mark.skipif(not PTE.exists(), reason="exported model missing")
def test_mode_file_equals_single_pte(tmp_path, two_images):
    d, labels, _ = two_images
    mode = tmp_path / "m.json"
    mode.write_text(json.dumps({"name": "m", "branches": [{"kind": "imagenet", "models": [{"pte": str(PTE)}]}]}))
    for args, o in ((["--pte", PTE], "a"), (["--mode", mode], "b")):
        res = _run([*args, "--images", d, "--labels", labels, "--out", tmp_path / o, "--quiet"])
        assert res.returncode == 0, res.stderr
    a = list(csv.DictReader(open(tmp_path / "a" / "predictions.csv")))
    b = list(csv.DictReader(open(tmp_path / "b" / "predictions.csv")))
    assert [(r["pred"], r["confidence"]) for r in a] == [(r["pred"], r["confidence"]) for r in b]
