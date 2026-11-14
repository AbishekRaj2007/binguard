import json

import numpy as np
import pytest

from drybin.mapper import (REVIEW, UNMAPPED, TaxonomyError, build_taxonomy, load_class_names,
                           load_taxonomy, map_logits, map_probs, softmax, top1_baseline)

NAMES = load_class_names()
IDX = {n: i for i, n in enumerate(NAMES)}


def tax(**kw):
    spec = {"labels": ["Wet", "Dry"], "top_k": 5, "tau_conf": 0.35, "tau_margin": 0.10,
            "map": {"Wet": {"keywords": ["Granny Smith", "pomegranate", "fig", "banana"]},
                    "Dry": {"keywords": ["water bottle", "pop bottle", "carton"]}}}
    spec.update(kw)
    return build_taxonomy(spec, NAMES)


def probs(**named):
    p = np.zeros(1000)
    for name, v in named.items():
        p[IDX[name.replace("_", " ")]] = v
    rest = 1.0 - p.sum()
    free = [i for i in range(1000) if p[i] == 0]
    p[free] = rest / len(free)
    return p


def test_apple_core_example_from_proposal():
    # top-1 is a weak 0.22, but the Wet classes sum to 0.52 -> confident Wet
    r = map_probs(probs(Granny_Smith=0.22, pomegranate=0.18, fig=0.12, water_bottle=0.05), tax())
    assert r.label == "Wet" and r.accepted
    assert r.confidence == pytest.approx(0.52)
    assert r.scores["Dry"] == pytest.approx(0.05)
    assert r.margin == pytest.approx(0.47)
    assert [t[1] for t in r.topk[:3]] == ["Granny Smith", "pomegranate", "fig"]


def test_review_when_score_below_tau_conf():
    r = map_probs(probs(banana=0.20, carton=0.05), tax())
    assert r.label == REVIEW and r.best_category == "Wet"
    assert "tau_conf" in r.reason


def test_review_when_margin_below_tau_margin():
    r = map_probs(probs(banana=0.40, water_bottle=0.35), tax())
    assert r.confidence >= 0.35
    assert r.label == REVIEW and "tau_margin" in r.reason


def test_unmapped_mass_is_reported():
    r = map_probs(probs(tabby=0.6, banana=0.3), tax())
    assert r.unmapped_mass == pytest.approx(0.6 + sum(t[2] for t in r.topk[2:]))


def test_only_top_k_classes_count():
    p = probs(banana=0.30, fig=0.02, water_bottle=0.33, pop_bottle=0.32)
    assert map_probs(p, tax(top_k=3)).scores["Wet"] == pytest.approx(0.30)
    assert map_probs(p, tax(top_k=4)).scores["Wet"] == pytest.approx(0.32)


def test_map_logits_equals_map_probs_on_softmax():
    logits = np.random.default_rng(1).normal(size=1000)
    assert map_logits(logits, tax()).scores == map_probs(softmax(logits), tax()).scores
    assert softmax(logits).sum() == pytest.approx(1.0)


def test_unknown_keyword_fails_loudly_with_suggestion():
    with pytest.raises(TaxonomyError, match=r"unknown ImageNet class 'banan'.*banana"):
        tax(map={"Wet": {"keywords": ["banan"]}, "Dry": {"keywords": ["carton"]}})


def test_keyword_in_two_categories_fails():
    with pytest.raises(TaxonomyError, match="mapped to both"):
        tax(map={"Wet": {"keywords": ["banana"]}, "Dry": {"keywords": ["banana"]}})


def test_bad_structure_fails():
    with pytest.raises(TaxonomyError):
        tax(labels=["Wet"])
    with pytest.raises(TaxonomyError):
        tax(map={"Wet": {"keywords": ["banana"]}})
    with pytest.raises(TaxonomyError):
        tax(labels=["Wet", "REVIEW"], map={"Wet": ["banana"], "REVIEW": ["carton"]})
    with pytest.raises(TaxonomyError):
        tax(map={"Wet": {"keywords": [1000]}, "Dry": {"keywords": ["carton"]}})


def test_integer_and_case_insensitive_keywords():
    t = tax(map={"Wet": {"keywords": [954, "granny smith"]}, "Dry": ["CARTON"]})
    assert t.indices["Wet"] == sorted([954, IDX["Granny Smith"]])
    assert t.indices["Dry"] == [IDX["carton"]]


def test_canonical_label_matching():
    t = build_taxonomy({"labels": ["Recyclable", "Non-Recyclable"],
                        "map": {"Recyclable": ["carton"], "Non-Recyclable": ["banana"]}}, NAMES)
    assert t.canonical("non recyclable") == "Non-Recyclable"
    assert t.canonical("RECYCLABLE") == "Recyclable"
    assert t.canonical("glass") is None


def test_top1_baseline():
    t = tax()
    assert top1_baseline(probs(banana=0.9), t)[0] == "Wet"
    assert top1_baseline(probs(tabby=0.9), t)[0] == UNMAPPED


@pytest.mark.parametrize("f", ["wet_dry", "recyclable"])
def test_shipped_taxonomies_load(f):
    from pathlib import Path
    t = load_taxonomy(Path(__file__).parents[1] / "taxonomies" / f"{f}.json")
    assert len(t.labels) == 2 and all(t.indices.values())


def test_load_taxonomy_reports_file_name(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"labels": ["A", "B"], "map": {"A": ["banana"], "B": ["no such thing"]}}))
    with pytest.raises(TaxonomyError, match="bad.json"):
        load_taxonomy(p)


def test_new_taxonomy_auto_assign():
    from new_taxonomy import auto_assign
    syn = json.loads((__import__("pathlib").Path(__file__).parents[1] / "taxonomies" / "groups.json")
                     .read_text())["synonyms"]
    a = auto_assign(["Recyclable", "Non-Recyclable"], syn)
    assert "plastic" in a["Recyclable"] and "food" in a["Non-Recyclable"]
    assert "plastic" not in a["Non-Recyclable"]
    a = auto_assign(["Wet Waste", "Dry Waste"], syn)
    assert "food" in a["Wet Waste"] and "glass" in a["Dry Waste"]
