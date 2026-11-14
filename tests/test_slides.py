"""Judge deck: builds from a results folder, every main slide has notes, numbers verified."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("pptx")
pytest.importorskip("executorch.runtime")


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    d = tmp_path_factory.mktemp("res")
    imgs = d / "imgs"
    imgs.mkdir()
    for n in ("img_04.jpg", "img_07.jpg"):
        shutil.copy(ROOT / "samples" / "images" / n, imgs / n)
    out = d / "pi_run"
    for mode in ("recommended", "fast"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_triage.py"), "--mode", mode, "--images",
                            str(imgs), "--labels", str(ROOT / "samples" / "labels.csv"), "--out", str(out / mode),
                            "--quiet"], capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "report.py"), "--runs", str(out / "recommended"),
                        str(out / "fast"), "--primary", str(out / "recommended"), "--out", str(out)],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    return out


def test_deck_builds_from_results_and_verifies(results, tmp_path):
    from pptx import Presentation
    deck = tmp_path / "deck.pptx"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_slides.py"), "--results", str(results),
                        "--out", str(deck), "--no-pdf"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "all verified" in r.stdout
    prs = Presentation(deck)
    slides = list(prs.slides)
    assert len(slides) >= 14
    for s in slides[:8]:                                  # main deck: word-for-word notes with a speaker
        notes = s.notes_slide.notes_text_frame.text
        assert notes.startswith("[") and len(notes.split()) > 15
    text = "\n".join(sh.text_frame.text for s in slides for sh in s.shapes if sh.has_text_frame)
    assert "not a Raspberry Pi" in text                   # --results from a laptop is labelled honestly
    nums = json.loads((tmp_path / "deck_numbers.json").read_text())
    assert nums["numbers"] and all(n["source"] for n in nums["numbers"])
    script = (tmp_path / "SPEAKER_SCRIPT.md").read_text()
    assert "| **Total** |" in script
