"""Human-reported object names stay pending until a reviewer approves a usable CLIP phrase."""
import json
import shutil
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import review_new_items  # noqa: E402
import web_app  # noqa: E402


def test_new_item_report_and_approval(tmp_path, monkeypatch):
    feedback = tmp_path / "feedback"
    tax_root = tmp_path / "taxonomies"
    (tax_root / "clip").mkdir(parents=True)
    for name in ("wet_dry.json",):
        shutil.copyfile(ROOT / "taxonomies" / name, tax_root / name)
    for name in ("wet_dry__mobileclip2_s0.npz", "concept_bank__mobileclip2_s0.npz"):
        shutil.copyfile(ROOT / "taxonomies" / "clip" / name, tax_root / "clip" / name)

    app = web_app.App("accurate", "wet_dry", feedback_root=feedback)
    server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.make_handler(app))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        img = (ROOT / "samples" / "images" / "img_07.jpg").read_bytes()
        url = (f"http://127.0.0.1:{server.server_address[1]}/api/new-item"
               "?taxonomy=wet_dry&key=photo1234&label=Dry&name=a+candy+wrapper")
        with urllib.request.urlopen(urllib.request.Request(url, data=img, method="POST")) as response:
            assert json.load(response)["new_items_pending"] == 1
        proposals = json.loads((feedback / "wet_dry" / "proposals.json").read_text())
        assert proposals[0]["status"] == "pending"
        assert (feedback / "wet_dry" / "images" / "photo1234.jpg").read_bytes() == img
        assert "a candy wrapper" not in json.loads((tax_root / "wet_dry.json").read_text())["clip"]["concepts"]["Dry"]
        before = np.load(tax_root / "clip" / "wet_dry__mobileclip2_s0.npz")["emb"].shape[0]
        real_find_spec = review_new_items.importlib.util.find_spec
        monkeypatch.setattr(review_new_items.importlib.util, "find_spec",
                            lambda name: None if name == "open_clip" else real_find_spec(name))
        try:
            review_new_items.approve("wet_dry", "photo1234", "a phrase absent from the bank",
                                     feedback_root=feedback, tax_root=tax_root)
        except ValueError as error:
            assert "open_clip" in str(error)
        else:
            raise AssertionError("unembeddable phrase was approved")
        assert json.loads((feedback / "wet_dry" / "proposals.json").read_text())[0]["status"] == "pending"
        assert np.load(tax_root / "clip" / "wet_dry__mobileclip2_s0.npz")["emb"].shape[0] == before
        approved = review_new_items.approve("wet_dry", "photo1234", feedback_root=feedback, tax_root=tax_root)
        assert approved["status"] == "approved"
        assert "a candy wrapper" in json.loads((tax_root / "wet_dry.json").read_text())["clip"]["concepts"]["Dry"]
        with np.load(tax_root / "clip" / "wet_dry__mobileclip2_s0.npz") as z:
            assert z["emb"].shape[0] == before + 1
            assert str(z["concepts"][-1]) == "a candy wrapper"
        assert app.feedback_status("wet_dry")["new_items_pending"] == 0
    finally:
        server.shutdown()


def test_report_rejects_invalid_item(tmp_path):
    app = web_app.App("accurate", "wet_dry", feedback_root=tmp_path)
    img = (ROOT / "samples" / "images" / "img_07.jpg").read_bytes()
    for name, label, data in (("", "Wet", img), ("item", "wrong", img), ("item", "Wet", b"not image")):
        try:
            app.report_new_item(data, "wet_dry", "photo1234", label, name)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid report was accepted")
    assert not list(tmp_path.rglob("proposals.json"))
