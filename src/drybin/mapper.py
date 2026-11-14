"""Confidence-Weighted Ontology Mapper.

ImageNet models predict 1,000 fine-grained classes ("banana", "water bottle"),
not waste categories ("Wet", "Dry"). The mapper converts them:

    1. softmax the logits -> probabilities p over 1,000 classes
    2. keep the top-k classes (k from the taxonomy, default 5)
    3. S_c = sum of p_i over kept classes i that the taxonomy maps to category c
    4. prediction = argmax_c S_c
    5. output REVIEW if S_best < tau_conf  OR  S_best - S_second < tau_margin
    6. report the "unmapped mass": probability in the top-k that belongs to no
       category (high value = the taxonomy does not cover this object)

Taxonomy files are JSON (see taxonomies/). Keywords are ImageNet class names
(exact, case-insensitive) or integer class indices. They are resolved to
indices when the file is loaded and any unknown keyword raises an error, so a
typo can never silently drop a class.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np

REVIEW = "REVIEW"
UNMAPPED = "UNMAPPED"
_CLASSES_FILE = Path(__file__).with_name("imagenet_classes.txt")


class TaxonomyError(ValueError):
    """Raised when a taxonomy file is invalid (unknown keyword, overlap, ...)."""


def load_class_names(path: Union[str, Path, None] = None) -> list[str]:
    """The 1,000 ImageNet-1k class names, index-aligned with model outputs."""
    names = Path(path or _CLASSES_FILE).read_text(encoding="utf-8").splitlines()
    names = [n.strip() for n in names if n.strip()]
    if len(names) != 1000:
        raise RuntimeError(f"expected 1000 ImageNet classes, found {len(names)}")
    return names


def normalise_label(s: str) -> str:
    """'Non-Recyclable', 'non recyclable', 'NON_RECYCLABLE' -> 'nonrecyclable'."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


@dataclass
class Taxonomy:
    labels: list[str]
    indices: dict[str, list[int]]          # category -> ImageNet indices
    top_k: int = 5
    tau_conf: float = 0.35
    tau_margin: float = 0.10
    name: str = ""
    class_names: list[str] = field(default_factory=list, repr=False)
    spec: dict = field(default_factory=dict, repr=False)    # raw JSON (e.g. the optional "clip" block)
    path: Optional[Path] = None

    def category_of(self, idx: int) -> Optional[str]:
        for lab, idxs in self.indices.items():
            if idx in idxs:
                return lab
        return None

    def canonical(self, label: str) -> Optional[str]:
        """Match a ground-truth label (any case/spacing) to a taxonomy label."""
        n = normalise_label(label)
        for lab in self.labels:
            if normalise_label(lab) == n:
                return lab
        return None


def _resolve_keyword(kw, name_to_idx: dict[str, list[int]], class_names: list[str],
                     category: str) -> list[int]:
    if isinstance(kw, bool):
        raise TaxonomyError(f"[{category}] invalid keyword {kw!r}")
    if isinstance(kw, int) or (isinstance(kw, str) and kw.strip().isdigit()):
        i = int(kw)
        if not 0 <= i < len(class_names):
            raise TaxonomyError(f"[{category}] class index {i} out of range 0..999")
        return [i]
    if not isinstance(kw, str):
        raise TaxonomyError(f"[{category}] keyword must be a string or int, got {kw!r}")
    key = kw.strip().lower()
    if key not in name_to_idx:
        close = difflib.get_close_matches(key, list(name_to_idx), n=3, cutoff=0.6)
        hint = f" Did you mean: {', '.join(repr(c) for c in close)}?" if close else ""
        raise TaxonomyError(
            f"[{category}] unknown ImageNet class {kw!r}.{hint} "
            f"Use `python scripts/search_labels.py <word>` to find valid names.")
    return name_to_idx[key]


def build_taxonomy(spec: dict, class_names: Optional[Sequence[str]] = None,
                   name: str = "") -> Taxonomy:
    """Validate a taxonomy dict and resolve every keyword to ImageNet indices."""
    class_names = list(class_names) if class_names is not None else load_class_names()
    labels = spec.get("labels")
    if not labels or len(labels) < 2:
        raise TaxonomyError("taxonomy needs a 'labels' list with at least 2 categories")
    if len({normalise_label(l) for l in labels}) != len(labels):
        raise TaxonomyError(f"duplicate labels in {labels}")
    if normalise_label(REVIEW) in {normalise_label(l) for l in labels}:
        raise TaxonomyError("'REVIEW' is reserved and cannot be a category label")
    cmap = spec.get("map", {})
    missing = [l for l in labels if l not in cmap]
    extra = [k for k in cmap if k not in labels]
    if missing or extra:
        raise TaxonomyError(f"'map' keys must equal 'labels'. missing={missing} extra={extra}")

    name_to_idx: dict[str, list[int]] = {}
    for i, n in enumerate(class_names):
        name_to_idx.setdefault(n.lower(), []).append(i)

    indices: dict[str, list[int]] = {}
    owner: dict[int, str] = {}
    for lab in labels:
        entry = cmap[lab]
        kws = entry.get("keywords", []) if isinstance(entry, dict) else entry
        if not kws:
            raise TaxonomyError(f"[{lab}] has no keywords")
        idxs: list[int] = []
        for kw in kws:
            for i in _resolve_keyword(kw, name_to_idx, class_names, lab):
                if i in owner and owner[i] != lab:
                    raise TaxonomyError(
                        f"ImageNet class {i} '{class_names[i]}' is mapped to both "
                        f"'{owner[i]}' and '{lab}'. Each class may belong to one category.")
                owner[i] = lab
                if i not in idxs:
                    idxs.append(i)
        indices[lab] = sorted(idxs)

    top_k = int(spec.get("top_k", 5))
    tau_conf = float(spec.get("tau_conf", 0.35))
    tau_margin = float(spec.get("tau_margin", 0.10))
    if not 1 <= top_k <= len(class_names):
        raise TaxonomyError(f"top_k must be in 1..{len(class_names)}, got {top_k}")
    if not (0 <= tau_conf <= 1 and 0 <= tau_margin <= 1):
        raise TaxonomyError("tau_conf and tau_margin must be between 0 and 1")
    return Taxonomy(labels=list(labels), indices=indices, top_k=top_k, tau_conf=tau_conf,
                    tau_margin=tau_margin, name=name, class_names=class_names, spec=spec)


def load_taxonomy(path: Union[str, Path], class_names: Optional[Sequence[str]] = None) -> Taxonomy:
    path = Path(path)
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise TaxonomyError(f"{path}: invalid JSON: {e}") from e
    try:
        tax = build_taxonomy(spec, class_names, name=path.stem)
        tax.path = path
        return tax
    except TaxonomyError as e:
        raise TaxonomyError(f"{path}: {e}") from None


def softmax(logits: Iterable[float]) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


@dataclass
class MapResult:
    label: str                 # category name or REVIEW
    best_category: str         # argmax category even when abstaining
    confidence: float          # S_best
    margin: float              # S_best - S_second
    scores: dict[str, float]   # S_c for every category
    unmapped_mass: float       # top-k probability not mapped to any category
    topk: list[tuple[int, str, float]]   # (index, class name, prob)
    reason: str = ""           # why REVIEW was chosen (empty when accepted)

    @property
    def accepted(self) -> bool:
        return self.label != REVIEW


def map_probs(probs: np.ndarray, tax: Taxonomy, top_k: Optional[int] = None) -> MapResult:
    """Apply the confidence-weighted ontology mapping to a probability vector."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    k = top_k or tax.top_k
    order = np.argsort(-p, kind="stable")[:k]
    names = tax.class_names or load_class_names()
    topk = [(int(i), names[int(i)], float(p[i])) for i in order]

    scores = {lab: 0.0 for lab in tax.labels}
    unmapped = 0.0
    for i, _, pi in topk:
        cat = tax.category_of(i)
        if cat is None:
            unmapped += pi
        else:
            scores[cat] += pi

    ranked = sorted(tax.labels, key=lambda l: (-scores[l], tax.labels.index(l)))
    best, second = ranked[0], ranked[1]
    s_best, margin = scores[best], scores[best] - scores[second]
    reasons = []
    if s_best < tax.tau_conf:
        reasons.append(f"score {s_best:.2f} < tau_conf {tax.tau_conf:.2f}")
    if margin < tax.tau_margin:
        reasons.append(f"margin {margin:.2f} < tau_margin {tax.tau_margin:.2f}")
    label = REVIEW if reasons else best
    return MapResult(label=label, best_category=best, confidence=s_best, margin=margin,
                     scores=scores, unmapped_mass=unmapped, topk=topk, reason="; ".join(reasons))


def map_logits(logits, tax: Taxonomy, top_k: Optional[int] = None) -> MapResult:
    return map_probs(softmax(logits), tax, top_k)


def top1_baseline(probs: np.ndarray, tax: Taxonomy) -> tuple[str, int, float]:
    """Naive baseline: category of the single most likely ImageNet class.

    Returns (category or UNMAPPED, class index, prob). No abstention.
    """
    p = np.asarray(probs).reshape(-1)
    i = int(np.argmax(p))
    return tax.category_of(i) or UNMAPPED, i, float(p[i])
