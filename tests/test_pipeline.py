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
