"""Web app server: static files, /api/info, /api/classify with a real sample image and bad input."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("executorch.runtime")
if not (ROOT / "models" / "mobilenet_v2_int8.pte").exists():
    pytest.skip("models missing", allow_module_level=True)

import web_app  # noqa: E402  (scripts/ is on sys.path via conftest)


@pytest.fixture(scope="module")
def base():
    app = web_app.App("fast", "wet_dry")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web_app.make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def post(url, data):
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "image/jpeg"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_static_and_info(base):
    code, ctype, body = get(base + "/")
    assert code == 200 and ctype.startswith("text/html") and b"Dry-Bin Guard" in body
    assert get(base + "/app.js")[1].startswith("text/javascript")
    info = json.loads(get(base + "/api/info")[2])
    assert info["engines"]["python"] is True
    assert info["engines"]["cpp"] == web_app.cpp_engine.available()
    names = [m["name"] for m in info["modes"]]
    assert names[0] == "accurate_fewshot" and {"accurate_trained", "accurate", "recommended", "fast"} <= set(names)
    names_t = [t["name"] for t in info["taxonomies"]]
    assert names_t[:2] == ["wet_dry", "recyclable"] and "groups" not in names_t   # groups.json is not one
    assert info["missing"]["wet_dry"]["fast"] == ""
    with pytest.raises(urllib.error.HTTPError):
        get(base + "/../tasks.py")


def test_classify_sample_image(base):
    img = (ROOT / "samples" / "images" / "img_07.jpg").read_bytes()      # orange halves -> Wet
    code, r = post(base + "/api/classify?mode=fast&taxonomy=wet_dry", img)
    assert code == 200, r
    assert r["best_category"] == r["label"] == "Wet" and r["labels"] == ["Wet", "Dry"]
    assert sum(r["scores"].values()) <= 1.0 + 1e-6 and r["infer_ms"] > 0 and r["topk"]
    assert r["peak_rss_mb"] > 50 and r["models_loaded"] >= 1 and r["rss_source"]
    code, r = post(base + "/api/classify?mode=accurate&taxonomy=recyclable", img)
    assert code == 200 and r["labels"] == ["Recyclable", "Non-Recyclable"] and r["mode"] == "accurate"
    assert r["decided_by"] == "rules file (CLIP descriptions)"
    # img_02 (fruit and veg scraps); note the TUNE-trained classifier gets img_07 wrong (clean studio
    # photo, unlike its landfill training photos), which is why it should be retrained on the day's photos
    img2 = (ROOT / "samples" / "images" / "img_02.jpg").read_bytes()
    code, r = post(base + "/api/classify?mode=accurate_trained&taxonomy=wet_dry", img2)
    assert code == 200 and r["best_category"] == "Wet" and r["decided_by"] == "trained classifier"


def test_classify_rejects_bad_input(base):
    code, r = post(base + "/api/classify?mode=fast", b"definitely not a jpeg")
    assert code == 400 and "not an image" in r["error"]
    img = (ROOT / "samples" / "images" / "img_01.jpg").read_bytes()
    code, r = post(base + "/api/classify?mode=nope", img)
    assert code == 400 and "unknown mode" in r["error"]
    code, r = post(base + "/api/classify?mode=fast&taxonomy=groups", img)
    assert code == 400 and "unknown taxonomy" in r["error"]


def test_runtime_switch_endpoint(base):
    assert post(base + "/api/engine?engine=unknown", b"")[0] == 400
    code, info = post(base + "/api/engine?engine=python", b"")
    assert code == 200 and info["engine"] == "python"
    if not web_app.cpp_engine.available():
        code, error = post(base + "/api/engine?engine=cpp", b"")
        assert code == 400 and "not built" in error["error"]


def test_runtime_switch_releases_loaded_models(monkeypatch):
    app = web_app.App("fast", "wet_dry")
    closed = []

    class Model:
        def close(self):
            closed.append(True)

    app.models[Path("fake.pte")] = Model()
    app.pipes[("fast", "wet_dry")] = object()
    monkeypatch.setattr(web_app.cpp_engine, "available", lambda: True)
    assert app.switch_engine("cpp")["engine"] == "cpp"
    assert closed == [True] and not app.models and not app.pipes


@pytest.mark.skipif(not web_app.cpp_engine.available(), reason="C++ runner not built")
def test_cpp_engine_web_app_and_switching_unloads():
    app = web_app.App("fast", "wet_dry", engine="cpp")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web_app.make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert json.loads(get(base + "/api/info")[2])["engine"] == "cpp"
        img = (ROOT / "samples" / "images" / "img_02.jpg").read_bytes()
        code, r = post(base + "/api/classify?mode=accurate&taxonomy=wet_dry", img)
        assert code == 200 and r["best_category"] == "Wet" and r["engine"] == "cpp"
        assert r["engine_rss_mb"] > 10 and r["peak_rss_mb"] >= r["app_rss_mb"] + r["engine_rss_mb"] - 0.2
        code, r = post(base + "/api/classify?mode=fast&taxonomy=wet_dry", img)
        assert code == 200 and r["models_loaded"] == 1             # CLIP process stopped on switch
    finally:
        httpd.shutdown()
        for m in list(app.models.values()):
            m.close()



# ------------------------------------------------------------------------- learning from marks
@pytest.fixture()
def learn_base(tmp_path):
    if not (ROOT / "models" / "mobileclip2_s0_fp32.pte").exists():
        pytest.skip("CLIP model missing")
    app = web_app.App("accurate_fewshot", "wet_dry", feedback_root=tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web_app.make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", tmp_path
    httpd.shutdown()


def test_feedback_learn_and_reset(learn_base):
    base, root = learn_base
    img = (ROOT / "samples" / "images" / "img_07.jpg").read_bytes()
    code, r = post(base + "/api/classify?mode=accurate_fewshot&taxonomy=wet_dry", img)
    assert code == 200
    wet_before = r["scores"]["Wet"]
    # deliberately teach the "wrong" answer so the effect is visible on the very same photo
    code, st = post(base + "/api/feedback?taxonomy=wet_dry&key=testkey001&label=dry", img)
    assert code == 200 and st["saved"] == 1 and st["pending"] == 1 and st["counts"] == {"Dry": 1}
    assert (root / "wet_dry" / "images" / "testkey001.jpg").exists()
    assert "testkey001.jpg,Dry" in (root / "wet_dry" / "labels.csv").read_text()
    code, st = post(base + "/api/learn?taxonomy=wet_dry", b"")
    assert code == 200 and st["learned"] == 1 and st["pending"] == 0 and st["base_examples"] == 300
    code, r = post(base + "/api/classify?mode=accurate_fewshot&taxonomy=wet_dry", img)
    assert code == 200 and r["scores"]["Wet"] < wet_before - 0.1      # its own example now votes Dry
    info = json.loads(get(base + "/api/info")[2])
    assert info["feedback"]["wet_dry"]["learned"] == 1
    # unmark -> pending again; teach -> back to the committed examples
    code, st = post(base + "/api/feedback/remove?taxonomy=wet_dry&key=testkey001", b"")
    assert code == 200 and st["saved"] == 0 and st["pending"] == 1
    code, st = post(base + "/api/learn?taxonomy=wet_dry", b"")
    assert code == 200 and st["learned"] == 0
    code, r = post(base + "/api/classify?mode=accurate_fewshot&taxonomy=wet_dry", img)
    assert abs(r["scores"]["Wet"] - wet_before) < 1e-3
    code, st = post(base + "/api/feedback?taxonomy=wet_dry&key=testkey001&label=Wet", img)
    code, st = post(base + "/api/learn/reset?taxonomy=wet_dry", b"")
    assert code == 200 and st["saved"] == 0 and not (root / "wet_dry").exists()


def test_feedback_rejects_bad_input(learn_base):
    base, _ = learn_base
    img = (ROOT / "samples" / "images" / "img_07.jpg").read_bytes()
    assert post(base + "/api/feedback?taxonomy=wet_dry&key=../../etc&label=Wet", img)[0] == 400
    assert post(base + "/api/feedback?taxonomy=wet_dry&key=testkey002&label=Plastic", img)[0] == 400
    assert post(base + "/api/feedback?taxonomy=groups&key=testkey002&label=Wet", img)[0] == 400
    assert post(base + "/api/feedback?taxonomy=wet_dry&key=testkey002&label=Wet", b"nope")[0] == 400
    # no committed example set for biodegradable: needs a photo of every category before teaching
    post(base + "/api/feedback?taxonomy=biodegradable&key=testkey003&label=Biodegradable", img)
    code, r = post(base + "/api/learn?taxonomy=biodegradable", b"")
    assert code == 400 and "Non-Biodegradable" in r["error"]
