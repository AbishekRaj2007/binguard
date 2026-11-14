"""Modes pipeline: TTA views, ensemble averaging, CLIP zero-shot scoring, low-confidence flag."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from drybin.mapper import REVIEW, build_taxonomy, load_class_names, load_taxonomy, softmax
from drybin.preprocess import PreprocessSpec, preprocess_pil, preprocess_views

ROOT = Path(__file__).resolve().parents[1]
MV2_INT8 = ROOT / "models" / "mobilenet_v2_int8.pte"
MV2_FP32 = ROOT / "models" / "mobilenet_v2_fp32.pte"
CLIP = ROOT / "models" / "mobileclip2_s0_fp32.pte"
NAMES = load_class_names()
IDX = {n: i for i, n in enumerate(NAMES)}
pytest.importorskip("executorch.runtime")
needs_models = pytest.mark.skipif(not (MV2_INT8.exists() and MV2_FP32.exists()), reason="models missing")
needs_clip = pytest.mark.skipif(not CLIP.exists(), reason="CLIP model missing")


def test_views_orig_matches_preprocess_and_flip_is_mirror():
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))
    orig, flip = preprocess_views(im, PreprocessSpec(), ("orig", "flip"))
    np.testing.assert_array_equal(orig, preprocess_pil(im))
    np.testing.assert_array_equal(flip, orig[..., ::-1])
    crops = preprocess_views(im, PreprocessSpec(), ("crop5",))
    assert len(crops) == 5 and all(c.shape == (1, 3, 224, 224) for c in crops)
    np.testing.assert_array_equal(crops[-1], orig)          # 5th crop = center
    big = preprocess_views(im, PreprocessSpec(resize=256, crop=256, mean=(0, 0, 0), std=(1, 1, 1)))[0]
    assert big.shape == (1, 3, 256, 256) and 0.0 <= big.min() and big.max() <= 1.0


def logits_for(**named):
    z = np.full(1000, -10.0)
    for k, v in named.items():
        z[IDX[k.replace("_", " ")]] = v
    return z


@needs_models
def test_imagenet_ensemble_averages_softmax_before_mapper():
    from drybin.pipeline import Pipeline
    tax = load_taxonomy(ROOT / "taxonomies" / "wet_dry.json")
    mode = {"top_k": 1000, "branches": [{"kind": "imagenet", "models": [
        {"pte": str(MV2_INT8), "weight": 3.0}, {"pte": str(MV2_FP32), "weight": 1.0}]}]}
    pipe = Pipeline(mode, tax)
    a, b = logits_for(banana=10), logits_for(water_bottle=10)
    r = pipe.score({MV2_INT8.resolve(): [a], MV2_FP32.resolve(): [b]})
    pa, pb = softmax(a), softmax(b)
    expect = 0.75 * pa + 0.25 * pb
    wet = sum(expect[i] for i in tax.indices["Wet"])
    assert r.scores["Wet"] == pytest.approx(wet, rel=1e-6)
    assert r.best_category == "Wet" and r.label == "Wet"
    # TTA: two views of one model are averaged too
    r2 = pipe.score({MV2_INT8.resolve(): [a, b], MV2_FP32.resolve(): [a, b]})
    assert r2.scores["Wet"] == pytest.approx(r2.scores["Dry"], abs=0.02)


@needs_models
def test_low_confidence_flag_and_abstain():
    from drybin.pipeline import Pipeline
    tax = load_taxonomy(ROOT / "taxonomies" / "wet_dry.json")
    unsure = logits_for(banana=5, water_bottle=5)          # 50/50 -> margin 0
    for abstain in (False, True):
        pipe = Pipeline({"branches": [{"kind": "imagenet", "models": [{"pte": str(MV2_INT8)}]}]}, tax, abstain)
        r = pipe.score({MV2_INT8.resolve(): [unsure]})
        assert r.low_confidence and "tau_margin" in r.reason
        assert r.label == (REVIEW if abstain else r.best_category)
        assert r.best_category in ("Wet", "Dry")


@needs_clip
def test_clip_branch_scores_with_text_embeddings():
    from drybin.pipeline import ClipBank, Pipeline, clip_embeddings_path
    tax = load_taxonomy(ROOT / "taxonomies" / "wet_dry.json")
    pipe = Pipeline({"branches": [{"kind": "clip", "pte": str(CLIP)}]}, tax)
    bank = ClipBank.load(clip_embeddings_path(tax, "mobileclip2_s0"), tax)
    wet_emb = bank.emb[bank.concepts.index("food scraps")] * 7.0       # scale must not matter
    r = pipe.score({CLIP.resolve(): [wet_emb]})
    assert r.best_category == "Wet" and r.scores["Wet"] > 0.9 and not r.low_confidence
    assert r.topk[0][0] == "food scraps"
    dry_emb = bank.emb[bank.concepts.index("a glass bottle")]
    assert pipe.score({CLIP.resolve(): [dry_emb]}).best_category == "Dry"
    assert sum(r.scores.values()) == pytest.approx(1.0)


@needs_clip
def test_clip_real_image_end_to_end():
    from drybin.pipeline import Pipeline
    tax = load_taxonomy(ROOT / "taxonomies" / "wet_dry.json")
    pipe = Pipeline("recommended", tax)
    labels = dict(l.strip().split(",") for l in open(ROOT / "samples" / "labels.csv").readlines()[1:])
    r = pipe.classify(ROOT / "samples" / "images" / "img_07.jpg")     # orange halves
    assert r.label == labels["img_07.jpg"] == "Wet" and r.infer_ms > 0


@needs_clip
def test_missing_clip_embeddings_fail_loudly(tmp_path):
    from drybin.pipeline import ModeError, Pipeline
    spec = {"labels": ["A", "B"], "map": {"A": ["banana"], "B": ["carton"]}}
    p = tmp_path / "ab.json"
    p.write_text(json.dumps(spec))
    tax = load_taxonomy(p)
    with pytest.raises(ModeError, match="CLIP text embeddings"):
        Pipeline({"branches": [{"kind": "clip", "pte": str(CLIP)}]}, tax)


def test_new_taxonomy_offline_clip_bank(tmp_path, monkeypatch):
    bank = ROOT / "taxonomies" / "clip" / "concept_bank__mobileclip2_s0.npz"
    if not bank.exists():
        pytest.skip("concept bank missing")
    import importlib.util
    import new_taxonomy
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "open_clip" else real(n, *a))
    groups = json.loads((ROOT / "taxonomies" / "groups.json").read_text())
    tax = {"labels": ["Organic", "Inorganic"], "map": {"Organic": ["banana"], "Inorganic": ["carton"]},
           "clip": {"concepts": {"Organic": groups["clip_concepts"]["food"],
                                 "Inorganic": groups["clip_concepts"]["plastic"]}}}
    out = tmp_path / "day.json"
    out.write_text(json.dumps(tax))
    msg = new_taxonomy.write_clip_embeddings(out, tax["labels"], "mobileclip2_s0")
    assert "offline concept bank" in msg
    z = np.load(tmp_path / "clip" / "day__mobileclip2_s0.npz")
    assert list(z["labels"]) == ["Organic", "Inorganic"] and z["emb"].shape[0] == len(z["label_idx"])
    build_taxonomy(tax)   # still a valid mapper taxonomy


def test_fewshot_scores_kernel_vote_knn_and_leave_one_out():
    from drybin.pipeline import fewshot_scores
    emb = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])
    idx = np.array([0, 0, 1])
    e = np.array([1.0, 0.0])
    s = fewshot_scores(e, emb, idx, 2, beta=5.0)
    w = np.exp(-5.0 * (1 - emb @ e))
    assert s.sum() == pytest.approx(1.0)
    assert s[0] == pytest.approx((w[0] + w[1]) / w.sum())
    assert fewshot_scores(e, emb, idx, 2, beta=5.0, k=1)[0] == pytest.approx(1.0)   # nearest only
    loo = fewshot_scores(e, emb, idx, 2, beta=5.0, exclude=0)                       # drop itself
    assert loo[0] == pytest.approx(w[1] / (w[1] + w[2]))
    assert fewshot_scores(e, emb[:1], idx[:1], 2, beta=1.0, exclude=0).tolist() == [0.5, 0.5]


def _write_fewshot(tax, emb, idx, labels=None):
    from drybin.pipeline import fewshot_path
    p = fewshot_path(tax, "mobileclip2_s0")
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, emb=emb, label_idx=np.array(idx), labels=np.array(labels or tax.labels),
             files=np.array([f"f{i}.jpg" for i in range(len(idx))]), source=np.array("test"))
    return p


@needs_clip
def test_clip_fewshot_branch_fuses_examples(tmp_path):
    import shutil
    from drybin.pipeline import ClipBank, ModeError, Pipeline, clip_embeddings_path
    src = load_taxonomy(ROOT / "taxonomies" / "wet_dry.json")
    shutil.copy(src.path, tmp_path / "wet_dry.json")
    (tmp_path / "clip").mkdir()
    shutil.copy(clip_embeddings_path(src, "mobileclip2_s0"), tmp_path / "clip")
    tax = load_taxonomy(tmp_path / "wet_dry.json")
    bank = ClipBank.load(clip_embeddings_path(tax, "mobileclip2_s0"), tax)
    wet = bank.emb[bank.concepts.index("food scraps")]
    dry = bank.emb[bank.concepts.index("a glass bottle")]
    mode = {"branches": [{"kind": "clip", "pte": str(CLIP), "fewshot": {"alpha": 1.0, "beta": 5.0}}]}
    with pytest.raises(ModeError, match="few-shot examples"):
        Pipeline(mode, tax)
    _write_fewshot(tax, np.stack([dry, wet]), [0, 1])        # deliberately swapped labels
    pipe = Pipeline(mode, tax)
    assert pipe.score({CLIP.resolve(): [wet]}).best_category == "Dry"    # alpha 1 = examples only
    mode["branches"][0]["fewshot"]["alpha"] = 0.0
    zs = Pipeline({"branches": [{"kind": "clip", "pte": str(CLIP)}]}, tax).score({CLIP.resolve(): [wet]})
    r0 = Pipeline(mode, tax).score({CLIP.resolve(): [wet]})
    assert r0.scores == pytest.approx(zs.scores)                         # alpha 0 = zero-shot
    _write_fewshot(tax, np.stack([wet]), [0])
    with pytest.raises(ModeError, match="no examples for"):
        Pipeline(mode, tax)


def test_tasks_skips_fewshot_mode_without_examples(tmp_path):
    import tasks
    spec = json.loads((ROOT / "taxonomies" / "wet_dry.json").read_text())
    (tmp_path / "clip").mkdir()
    (tmp_path / "clip" / "day__mobileclip2_s0.npz").write_bytes(b"")
    (tmp_path / "day.json").write_text(json.dumps(spec))
    ok, msg = tasks._clip_ready("accurate_fewshot", tmp_path / "day.json")
    assert not ok and "clip_fewshot.py build" in msg
    assert tasks._clip_ready("accurate", tmp_path / "day.json")[0]


def test_linear_head_fit_matches_sklearn_and_softmax():
    pytest.importorskip("sklearn")
    import clip_head
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    E = clip_head.normalise(np.vstack([rng.normal(1, 1, (30, 8)), rng.normal(-1, 1, (30, 8))]))
    y = np.array([0] * 30 + [1] * 30)
    W, b = clip_head.fit(E, y, 1.0, 2)
    ref = LogisticRegression(C=1.0, max_iter=5000).fit(E, y).predict_proba(E)
    ours = np.array([softmax(W @ e + b) for e in E])
    np.testing.assert_allclose(ours, ref, atol=1e-6)            # binary -> two-row softmax is exact
    y3 = np.array([0] * 20 + [1] * 20 + [2] * 20)
    W3, b3 = clip_head.fit(E, y3, 1.0, 3)
    assert W3.shape == (3, 8) and b3.shape == (3,)


@needs_clip
def test_clip_head_branch_and_training_from_folder(tmp_path):
    import shutil
    import clip_head
    from drybin.pipeline import ClipBank, ModeError, Pipeline, clip_embeddings_path, head_path
    src = load_taxonomy(ROOT / "taxonomies" / "wet_dry.json")
    shutil.copy(src.path, tmp_path / "wet_dry.json")
    (tmp_path / "clip").mkdir()
    shutil.copy(clip_embeddings_path(src, "mobileclip2_s0"), tmp_path / "clip")
    tax = load_taxonomy(tmp_path / "wet_dry.json")
    mode = {"branches": [{"kind": "clip", "pte": str(CLIP), "head": {"alpha": 1.0}}]}
    with pytest.raises(ModeError, match="trained classifier"):
        Pipeline(mode, tax)
    # a hand-made head that always says Dry: alpha 1 = the classifier alone decides
    np.savez(head_path(tax, "mobileclip2_s0"), W=np.zeros((2, 512)), b=np.array([0.0, 5.0]),
             labels=np.array(tax.labels), C=np.array(1.0))
    bank = ClipBank.load(clip_embeddings_path(tax, "mobileclip2_s0"), tax)
    wet = bank.emb[bank.concepts.index("food scraps")]
    assert Pipeline(mode, tax).score({CLIP.resolve(): [wet]}).best_category == "Dry"
    mode["branches"][0]["head"]["alpha"] = 0.0                       # alpha 0 = zero-shot
    assert Pipeline(mode, tax).score({CLIP.resolve(): [wet]}).best_category == "Wet"
    # real training run on the 26 labelled sample photos
    out = tmp_path / "clip" / "wet_dry__mobileclip2_s0__head.npz"
    import argparse
    clip_head.cmd_train(argparse.Namespace(labelset=None, images=str(ROOT / "samples" / "images"),
                                           labels=str(ROOT / "samples" / "labels.csv"),
                                           taxonomy=str(tmp_path / "wet_dry.json"), clip_id="mobileclip2_s0", out=None))
    z = np.load(out)
    assert z["W"].shape == (2, 512) and int(z["n"]) == 26 and list(z["labels"]) == ["Wet", "Dry"]
    mode["branches"][0]["head"]["alpha"] = 1.0
    pipe = Pipeline(mode, tax)
    assert pipe.classify(ROOT / "samples" / "images" / "img_07.jpg").best_category == "Wet"


def test_tasks_skips_trained_mode_without_classifier(tmp_path):
    import tasks
    spec = json.loads((ROOT / "taxonomies" / "wet_dry.json").read_text())
    (tmp_path / "clip").mkdir()
    (tmp_path / "clip" / "day__mobileclip2_s0.npz").write_bytes(b"")
    (tmp_path / "day.json").write_text(json.dumps(spec))
    ok, msg = tasks._clip_ready("accurate_trained", tmp_path / "day.json")
    assert not ok and "clip_head.py train" in msg


def test_refresh_taxonomy_moves_a_description_offline(tmp_path):
    import shutil
    import refresh_taxonomy
    src = ROOT / "taxonomies" / "recyclable.json"
    shutil.copy(src, tmp_path / "recyclable.json")
    (tmp_path / "clip").mkdir()
    shutil.copy(ROOT / "taxonomies" / "clip" / "recyclable__mobileclip2_s0.npz", tmp_path / "clip")
    spec = json.loads(src.read_text())
    spec["clip"]["concepts"]["Recyclable"].remove("a plastic bottle")
    spec["clip"]["concepts"]["Non-Recyclable"] += ["a plastic bottle", "a brand new phrase nobody embedded"]
    (tmp_path / "recyclable.json").write_text(json.dumps(spec))
    r = refresh_taxonomy.refresh(tmp_path / "recyclable.json")
    z = np.load(r["out"])
    i = list(z["concepts"]).index("a plastic bottle")
    assert list(z["labels"])[int(z["label_idx"][i])] == "Non-Recyclable"        # moved, no open_clip needed
    old = np.load(ROOT / "taxonomies" / "clip" / "recyclable__mobileclip2_s0.npz")
    np.testing.assert_allclose(z["emb"][i], old["emb"][list(old["concepts"]).index("a plastic bottle")])
    assert r["missing"] == ["a brand new phrase nobody embedded"]
