"""C++ engine (cpp/build/drybin_runner --serve): same outputs as the Python runtime, no PyTorch needed."""
from pathlib import Path

import numpy as np
import pytest

from drybin import cpp_engine
from drybin.mapper import load_taxonomy

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not cpp_engine.available(), reason="C++ runner not built (bash cpp/build.sh)")


@pytest.mark.parametrize("name", ["mobilenet_v2_int8", "mobileclip2_s0_fp32"])
def test_cpp_outputs_match_python_runtime(name):
    pytest.importorskip("executorch.runtime")
    from drybin.pipeline import load_model
    from drybin.preprocess import load_rgb, preprocess_views
    pte = (ROOT / "models" / f"{name}.pte").resolve()
    py, cpp = load_model(pte), cpp_engine.load_model(pte)
    try:
        x = preprocess_views(load_rgb(ROOT / "samples" / "images" / "img_07.jpg"), py.spec)[0]
        a, _ = py.run(x)
        b, ms = cpp.run(x)
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-5)
        assert ms > 0 and cpp.peak_rss_mb > 1
        with pytest.raises(RuntimeError, match="failed"):
            cpp.run(np.zeros((1, 3, 8, 8), np.float32))          # wrong size: error, process keeps serving
        np.testing.assert_allclose(cpp.run(x)[0], a, rtol=0, atol=1e-5)
    finally:
        cpp.close()
    assert cpp.proc.poll() == 0


def test_pipeline_with_cpp_engine():
    from drybin.pipeline import Pipeline
    tax = load_taxonomy(ROOT / "taxonomies" / "wet_dry.json")
    pipe = Pipeline("accurate_fewshot", tax, loader=cpp_engine.load_model)
    try:
        r = pipe.classify(ROOT / "samples" / "images" / "img_07.jpg")
        assert r.best_category == "Wet" and r.infer_ms > 0
    finally:
        for m in pipe.models:
            m.close()


def test_cpp_runner_restarts_after_crash():
    from drybin.preprocess import load_rgb, preprocess_views
    pte = (ROOT / "models" / "mobilenet_v2_int8.pte").resolve()
    m = cpp_engine.load_model(pte)
    try:
        x = preprocess_views(load_rgb(ROOT / "samples" / "images" / "img_07.jpg"), m.spec)[0]
        before, _ = m.run(x)
        m.proc.kill()                       # simulate a crash during the demo
        m.proc.wait()
        after, _ = m.run(x)                 # restarted transparently, same answer
        np.testing.assert_array_equal(after, before)
        assert m.restarts == 1 and m.proc.poll() is None
    finally:
        m.close()
