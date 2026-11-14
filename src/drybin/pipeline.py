"""Modes: one or more pretrained .pte models combined into a single waste-category decision.

A *mode* is a small JSON file (see modes/ and benchmarks/configs/):

    {
      "name": "accurate",
      "views": ["orig", "flip"],                 # test-time augmentation (orig / flip / crop5)
      "branches": [
        {"kind": "imagenet", "weight": 1.0,       # ImageNet classifiers: softmax averaged, then mapper
         "models": [{"pte": "models/resnet50_int8.pte", "weight": 0.6},
                    {"pte": "models/mobilenet_v2_int8.pte", "weight": 0.4}]},
        {"kind": "clip", "weight": 1.0,           # CLIP image encoder + precomputed text embeddings
         "pte": "models/mobileclip2_s0_fp32.pte"}
      ],
      "tau_conf": 0.35, "tau_margin": 0.10       # optional: override the taxonomy's thresholds
    }

Scoring for every branch gives one score per category (S_c, summing to <= 1):
  * imagenet: average softmax over views and models (weighted) -> ontology mapper (top-k sum)
  * clip:     average L2-normalised image embedding over views -> cosine similarity to every
              concept prompt of the taxonomy -> softmax(scale * sim) -> sum per category
Branches are fused with a weighted average of their category scores. The decision is the best
category ("forced decision"); `low_confidence` is set when S_best < tau_conf or the margin to the
runner-up < tau_margin. With abstain=True the label becomes REVIEW instead (the old behaviour).

No training happens anywhere: weights are pretrained, text embeddings are computed once from
prompt text, and mode weights / thresholds are chosen on the benchmark TUNE split only.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .mapper import REVIEW, Taxonomy, map_probs, softmax
from .preprocess import PreprocessSpec, load_rgb, preprocess_views

ROOT = Path(__file__).resolve().parents[2]
CLIP_DIR = ROOT / "taxonomies" / "clip"


class ModeError(ValueError):
    pass


def resolve(p: Union[str, Path], base: Path = ROOT) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (base / p)


def model_meta(pte: Path) -> dict:
    """Sidecar JSON next to a .pte (models/x.pte -> models/x.json). Missing = ImageNet defaults."""
    side = pte.with_suffix(".json")
    if side.exists():
        return json.loads(side.read_text())
    return {"kind": "imagenet"}


def load_mode(path_or_dict: Union[str, Path, dict]) -> dict:
    if isinstance(path_or_dict, dict):
        mode = dict(path_or_dict)
    else:
        p = Path(path_or_dict)
        if not p.exists():
            cand = ROOT / "modes" / f"{p.name}.json"
            if not cand.exists():
                cand = ROOT / "modes" / p.name
            p = cand
        if not p.exists():
            raise ModeError(f"mode {path_or_dict!r} not found (looked in modes/)")
        mode = json.loads(p.read_text())
        mode.setdefault("name", p.stem)
    if not mode.get("branches"):
        raise ModeError("mode needs at least one branch")
    return mode


def single_model_mode(pte: Union[str, Path]) -> dict:
    """A mode that runs one ImageNet .pte (what run_triage.py --pte does)."""
    pte = Path(pte)
    return {"name": pte.stem, "views": ["orig"],
            "branches": [{"kind": "imagenet", "models": [{"pte": str(pte)}]}]}


def clip_embeddings_path(tax: Taxonomy, clip_id: str) -> Path:
    if tax.path is not None:
        return tax.path.parent / "clip" / f"{tax.name}__{clip_id}.npz"
    return CLIP_DIR / f"{tax.name}__{clip_id}.npz"


@dataclass
class LoadedModel:
    pte: Path
    meta: dict
    spec: PreprocessSpec
    method: object
    size_bytes: int

    def run(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        import torch
        t = torch.from_numpy(x)
        t0 = time.perf_counter()
        out = self.method.execute([t])[0]
        ms = (time.perf_counter() - t0) * 1000
        return out.detach().numpy().reshape(-1).astype(np.float64), ms


_RUNTIME = None


def load_model(pte: Path) -> LoadedModel:
    global _RUNTIME
    from executorch.runtime import Runtime
    if not pte.exists():
        raise ModeError(f"model file {pte} not found")
    _RUNTIME = _RUNTIME or Runtime.get()
    meta = model_meta(pte)
    method = _RUNTIME.load_program(str(pte)).load_method("forward")
    return LoadedModel(pte, meta, PreprocessSpec.from_dict(meta.get("preprocess")), method,
                       pte.stat().st_size)


@dataclass
class ClipBank:
    emb: np.ndarray          # (n_concepts, d), L2-normalised
    label_idx: np.ndarray    # (n_concepts,) index into taxonomy labels
    concepts: list[str]
    scale: float

    @classmethod
    def load(cls, path: Path, tax: Taxonomy) -> "ClipBank":
        if not path.exists():
            raise ModeError(
                f"CLIP text embeddings {path} not found. Create them with "
                f"`python scripts/clip_text.py --taxonomy {tax.path or tax.name}` (laptop) or "
                f"`scripts/new_taxonomy.py ...` (uses the offline concept bank).")
        z = np.load(path, allow_pickle=False)
        labels = [str(x) for x in z["labels"]]
        if [l for l in labels] != list(tax.labels):
            raise ModeError(f"{path} was made for labels {labels}, taxonomy has {tax.labels}. Regenerate it.")
        emb = z["emb"].astype(np.float64)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        return cls(emb, z["label_idx"].astype(int), [str(c) for c in z["concepts"]], float(z["scale"]))


def fewshot_path(tax: Taxonomy, clip_id: str) -> Path:
    """Few-shot support set next to the text embeddings: clip/<taxonomy>__<clip_id>__fewshot.npz."""
    return clip_embeddings_path(tax, clip_id).with_name(f"{tax.name}__{clip_id}__fewshot.npz")


@dataclass
class FewShotSet:
    """Labelled example images, stored as L2-normalised CLIP image embeddings (no weights change).

    Scoring is a training-free kernel vote (Tip-Adapter style): every example votes for its label with
    weight exp(-beta * (1 - cos(image, example))); with k > 0 only the k most similar examples vote.
    The votes are normalised to sum to 1, so they fuse with the zero-shot text scores like any branch.
    """
    emb: np.ndarray          # (n_examples, d), L2-normalised
    label_idx: np.ndarray    # (n_examples,) index into taxonomy labels
    files: list[str]

    @classmethod
    def load(cls, path: Path, tax: Taxonomy) -> "FewShotSet":
        if not path.exists():
            raise ModeError(
                f"few-shot examples {path} not found. Create them with "
                f"`python scripts/clip_fewshot.py build --images DIR --labels CSV --taxonomy {tax.path or tax.name}`.")
        z = np.load(path, allow_pickle=False)
        labels = [str(x) for x in z["labels"]]
        if labels != list(tax.labels):
            raise ModeError(f"{path} was made for labels {labels}, taxonomy has {tax.labels}. Regenerate it.")
        emb = z["emb"].astype(np.float64)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        idx = z["label_idx"].astype(int)
        missing = sorted(set(range(len(labels))) - set(idx.tolist()))
        if missing:
            raise ModeError(f"{path} has no examples for {[labels[i] for i in missing]}")
        return cls(emb, idx, [str(f) for f in z["files"]])


def fewshot_scores(e: np.ndarray, emb: np.ndarray, label_idx: np.ndarray, n_labels: int,
                   beta: float, k: int = 0, exclude: Optional[int] = None) -> np.ndarray:
    """Per-label scores (sum to 1) from a normalised image embedding `e` and the example embeddings.

    `exclude` drops one example (leave-one-out tuning, when the image is itself an example).
    """
    sim = emb @ e
    w = np.exp(-beta * (1.0 - sim))
    if exclude is not None:
        w[exclude] = 0.0
    if k and k < len(w):
        w[np.argsort(-w, kind="stable")[k:]] = 0.0
    s = np.zeros(n_labels)
    np.add.at(s, label_idx, w)
    tot = s.sum()
    return s / tot if tot > 0 else np.full(n_labels, 1.0 / n_labels)


def head_path(tax: Taxonomy, clip_id: str) -> Path:
    """Trained linear head next to the text embeddings: clip/<taxonomy>__<clip_id>__head.npz."""
    return clip_embeddings_path(tax, clip_id).with_name(f"{tax.name}__{clip_id}__head.npz")


@dataclass
class LinearHead:
    """A small classifier trained on CLIP image embeddings (scripts/clip_head.py): p = softmax(W e + b).

    The CLIP network is unchanged; only W (n_labels x d) and b are learned from labelled photos.
    """
    W: np.ndarray
    b: np.ndarray
    info: dict

    @classmethod
    def load(cls, path: Path, tax: Taxonomy, dim: Optional[int] = None) -> "LinearHead":
        if not path.exists():
            raise ModeError(
                f"trained classifier {path} not found. Train it with "
                f"`python scripts/clip_head.py train --images DIR --labels CSV --taxonomy {tax.path or tax.name}`.")
        z = np.load(path, allow_pickle=False)
        labels = [str(x) for x in z["labels"]]
        if labels != list(tax.labels):
            raise ModeError(f"{path} was trained for labels {labels}, taxonomy has {tax.labels}. Retrain it.")
        W, b = z["W"].astype(np.float64), z["b"].astype(np.float64)
        if W.shape[0] != len(labels) or b.shape != (len(labels),) or (dim and W.shape[1] != dim):
            raise ModeError(f"{path} has the wrong shape W{W.shape} b{b.shape}. Retrain it.")
        info = {k: (z[k].item() if z[k].ndim == 0 else z[k].tolist()) for k in z.files if k not in ("W", "b", "labels")}
        return cls(W, b, info)

    def scores(self, e: np.ndarray) -> np.ndarray:
        return softmax(self.W @ e + self.b)


@dataclass
class Result:
    label: str
    best_category: str
    confidence: float
    margin: float
    scores: dict
    low_confidence: bool
    reason: str
    unmapped_mass: float
    topk: list                       # [(name, prob)] fine classes or CLIP concepts
    infer_ms: float                  # sum of execute() time of all models x views
    preprocess_ms: float
    branch_scores: list = field(default_factory=list)
    top1_baseline: Optional[str] = None


class Pipeline:
    def __init__(self, mode: Union[str, Path, dict], tax: Taxonomy, abstain: bool = False, loader=None,
                 fewshot_file: Optional[Path] = None):
        """loader(pte) -> model with .pte/.meta/.spec/.size_bytes/.run(x); default: ExecuTorch Python runtime.
        drybin.cpp_engine.load_model runs the same .pte through the C++ runner instead (no PyTorch).
        fewshot_file: use this example set instead of taxonomies/clip/<taxonomy>__<clip_id>__fewshot.npz
        (the web app's set with the user's corrections added)."""
        loader = loader or load_model
        self.mode = load_mode(mode)
        self.tax = tax
        self.abstain = abstain
        self.views = tuple(self.mode.get("views", ["orig"]))
        self.tau_conf = float(self.mode.get("tau_conf", tax.tau_conf))
        self.tau_margin = float(self.mode.get("tau_margin", tax.tau_margin))
        self.top_k = int(self.mode.get("top_k", tax.top_k))
        self.branches = []
        cache: dict[Path, LoadedModel] = {}

        def get(p):
            p = resolve(p).resolve()
            if p not in cache:
                cache[p] = loader(p)
            return cache[p]

        for b in self.mode["branches"]:
            kind = b.get("kind", "imagenet")
            w = float(b.get("weight", 1.0))
            if kind == "imagenet":
                models = [(get(m["pte"]), float(m.get("weight", 1.0))) for m in b["models"]]
                for m, _ in models:
                    if m.meta.get("kind", "imagenet") != "imagenet":
                        raise ModeError(f"{m.pte.name} is not an ImageNet classifier")
                self.branches.append({"kind": kind, "weight": w, "models": models})
            elif kind == "clip":
                m = get(b["pte"])
                clip_id = m.meta.get("clip_id")
                if m.meta.get("kind") != "clip_image" or not clip_id:
                    raise ModeError(f"{m.pte.name} has no CLIP sidecar (kind clip_image + clip_id)")
                bank = ClipBank.load(clip_embeddings_path(tax, clip_id), tax)
                if "scale" in b:
                    bank.scale = float(b["scale"])
                br = {"kind": kind, "weight": w, "model": m, "bank": bank}
                fs = b.get("fewshot")
                if fs:   # {"alpha": 0..1, "beta": >0, "k": 0 = all examples}
                    alpha = float(fs.get("alpha", 0.5))
                    if not 0.0 <= alpha <= 1.0:
                        raise ModeError(f"fewshot alpha must be in 0..1, got {alpha}")
                    br["fewshot"] = {"set": FewShotSet.load(fewshot_file or fewshot_path(tax, clip_id), tax),
                                     "alpha": alpha,
                                     "beta": float(fs.get("beta", 5.0)), "k": int(fs.get("k", 0))}
                hd = b.get("head")
                if hd:   # {"alpha": 0..1}: weight of the trained classifier vs the zero-shot text score
                    alpha = float(hd.get("alpha", 1.0))
                    if not 0.0 <= alpha <= 1.0:
                        raise ModeError(f"head alpha must be in 0..1, got {alpha}")
                    br["head"] = {"head": LinearHead.load(head_path(tax, clip_id), tax, m.meta.get("embedding_dim")),
                                  "alpha": alpha}
                self.branches.append(br)
            else:
                raise ModeError(f"unknown branch kind {kind!r}")
        self.models = list(cache.values())
        self.size_bytes = sum(m.size_bytes for m in self.models)

    @property
    def name(self) -> str:
        return self.mode.get("name", "mode")

    def warmup(self, n: int = 5) -> None:
        for m in self.models:
            x = np.zeros((1, 3, m.spec.crop, m.spec.crop), np.float32)
            for _ in range(n):
                m.run(x)

    # --------------------------------------------------------------------------------------
    def classify(self, path: Union[str, Path], keep_raw: bool = False) -> Result:
        t0 = time.perf_counter()
        im = load_rgb(path)
        views_by_spec: dict[PreprocessSpec, list[np.ndarray]] = {}
        for m in self.models:
            if m.spec not in views_by_spec:
                views_by_spec[m.spec] = preprocess_views(im, m.spec, self.views)
        pre_ms = (time.perf_counter() - t0) * 1000

        infer_ms = 0.0
        outputs: dict[Path, list[np.ndarray]] = {}
        for m in self.models:
            outs = []
            for x in views_by_spec[m.spec]:
                y, ms = m.run(x)
                infer_ms += ms
                outs.append(y)
            outputs[m.pte] = outs
        res = self.score(outputs)
        res.infer_ms, res.preprocess_ms = infer_ms, pre_ms
        if keep_raw:
            res.raw = outputs  # type: ignore[attr-defined]
        return res

    def score(self, outputs: dict) -> Result:
        """Combine raw model outputs ({pte: [output per view]}) into a decision. Pure numpy."""
        tax = self.tax
        fused = np.zeros(len(tax.labels))
        wsum = 0.0
        topk, unmapped, branch_scores, baseline = None, 0.0, [], None
        for b in self.branches:
            if b["kind"] == "imagenet":
                probs, tw = np.zeros(1000), 0.0
                for m, w in b["models"]:
                    p = np.mean([softmax(y) for y in outputs[m.pte]], axis=0)
                    probs += w * p
                    tw += w
                probs /= tw
                r = map_probs(probs, tax, self.top_k)
                s = np.array([r.scores[l] for l in tax.labels])
                if topk is None:
                    topk = [(n, p) for _, n, p in r.topk]
                    unmapped = r.unmapped_mass
                    i = int(np.argmax(probs))
                    baseline = tax.category_of(i) or "UNMAPPED"
            else:
                bank = b["bank"]
                e = np.mean([y / np.linalg.norm(y) for y in outputs[b["model"].pte]], axis=0)
                e /= np.linalg.norm(e)
                p = softmax(bank.scale * (bank.emb @ e))
                s = np.zeros(len(tax.labels))
                np.add.at(s, bank.label_idx, p)
                fs = b.get("fewshot")
                if fs:
                    fset = fs["set"]
                    s_fs = fewshot_scores(e, fset.emb, fset.label_idx, len(tax.labels), fs["beta"], fs["k"])
                    s = (1.0 - fs["alpha"]) * s + fs["alpha"] * s_fs
                hd = b.get("head")
                if hd:
                    s = (1.0 - hd["alpha"]) * s + hd["alpha"] * hd["head"].scores(e)
                if topk is None:
                    o = np.argsort(-p)[:self.top_k]
                    topk = [(bank.concepts[i], float(p[i])) for i in o]
            branch_scores.append(s)
            fused += b["weight"] * s
            wsum += b["weight"]
        fused /= wsum
        scores = {l: float(v) for l, v in zip(tax.labels, fused)}
        order = sorted(range(len(tax.labels)), key=lambda i: (-fused[i], i))
        best, second = tax.labels[order[0]], tax.labels[order[1]]
        conf, margin = scores[best], scores[best] - scores[second]
        reasons = []
        if conf < self.tau_conf:
            reasons.append(f"score {conf:.2f} < tau_conf {self.tau_conf:.2f}")
        if margin < self.tau_margin:
            reasons.append(f"margin {margin:.2f} < tau_margin {self.tau_margin:.2f}")
        low = bool(reasons)
        label = REVIEW if (low and self.abstain) else best
        return Result(label=label, best_category=best, confidence=conf, margin=margin, scores=scores,
                      low_confidence=low, reason="; ".join(reasons), unmapped_mass=unmapped,
                      topk=topk or [], infer_ms=0.0, preprocess_ms=0.0, branch_scores=branch_scores,
                      top1_baseline=baseline)
