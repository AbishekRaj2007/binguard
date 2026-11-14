#!/usr/bin/env python3
"""Precompute CLIP text embeddings (laptop) so the Pi only runs the image encoder + a dot product.

    # embeddings for a taxonomy's "clip" block -> taxonomies/clip/<taxonomy>__<clip_id>.npz
    python scripts/clip_text.py --taxonomy taxonomies/wet_dry.json --clip-id mobileclip2_s0

    # offline concept bank for scripts/new_taxonomy.py (every concept in taxonomies/groups.json)
    python scripts/clip_text.py --bank --clip-id mobileclip2_s0

Taxonomy "clip" block:
    "clip": {"concepts": {"Wet": ["food scraps", "fruit peels", ...], "Dry": [...]},
             "templates": ["a photo of {}.", ...],      # optional, default TEMPLATES below
             "scale": 100}                              # optional softmax temperature
Each concept embedding = mean of the L2-normalised text embeddings over all templates.
At run time: p(concept) = softmax(scale * cos(image, concept)); S_label = sum of its concepts' p.
No training: this is plain zero-shot CLIP with prompt text we wrote.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap

_bootstrap.ensure(("numpy", "torch", "open_clip", "timm"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = _bootstrap.ROOT
TEMPLATES = ["a photo of {}.", "a photo of {} in the trash.", "a close-up photo of {}.",
             "a photo of discarded {}.", "a photo of {} at a waste sorting facility."]


def clip_sidecar(clip_id: str) -> dict:
    for v in ("fp32", "int8"):
        p = ROOT / "models" / f"{clip_id}_{v}.json"
        if p.exists():
            return json.loads(p.read_text())
    raise SystemExit(f"no models/{clip_id}_fp32.json; run scripts/export_clip.py first")


_MODEL = {}


def encoder(clip_id: str):
    if clip_id not in _MODEL:
        import open_clip
        name, pretrained = clip_sidecar(clip_id)["open_clip"]
        model, _, _ = open_clip.create_model_and_transforms(name, pretrained=pretrained)
        _MODEL[clip_id] = (model.eval(), open_clip.get_tokenizer(name))
    return _MODEL[clip_id]


def embed_concepts(clip_id: str, concepts: list[str], templates=TEMPLATES) -> np.ndarray:
    model, tok = encoder(clip_id)
    out = []
    with torch.no_grad():
        for c in concepts:
            t = model.encode_text(tok([tpl.format(c) for tpl in templates]))
            t = torch.nn.functional.normalize(t, dim=-1).mean(0)
            out.append(torch.nn.functional.normalize(t, dim=0).numpy())
    return np.stack(out).astype(np.float32)


def write_taxonomy_embeddings(tax_path: Path, clip_id: str, extra: dict | None = None) -> Path:
    spec = json.loads(tax_path.read_text())
    block = spec.get("clip")
    if not block or "concepts" not in block:
        raise SystemExit(f"{tax_path} has no \"clip\": {{\"concepts\": ...}} block")
    labels = spec["labels"]
    templates = block.get("templates", TEMPLATES)
    concepts, idx = [], []
    for i, lab in enumerate(labels):
        for c in block["concepts"].get(lab, []) + (extra or {}).get(lab, []):
            concepts.append(c)
            idx.append(i)
    if sorted(set(idx)) != list(range(len(labels))):
        raise SystemExit(f"every label needs at least one CLIP concept in {tax_path}")
    emb = embed_concepts(clip_id, concepts, templates)
    out = tax_path.parent / "clip" / f"{tax_path.stem}__{clip_id}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, emb=emb, label_idx=np.array(idx), concepts=np.array(concepts), labels=np.array(labels),
             scale=np.array(float(block.get("scale", 100.0))))
    return out


def write_bank(clip_id: str) -> Path:
    groups = json.loads((ROOT / "taxonomies" / "groups.json").read_text())
    concepts = sorted({c for cs in groups.get("clip_concepts", {}).values() for c in cs})
    emb = embed_concepts(clip_id, concepts)
    out = ROOT / "taxonomies" / "clip" / f"concept_bank__{clip_id}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, emb=emb, concepts=np.array(concepts))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--taxonomy", nargs="*", default=[])
    ap.add_argument("--clip-id", default="mobileclip2_s0")
    ap.add_argument("--bank", action="store_true", help="(re)build the offline concept bank")
    a = ap.parse_args()
    if not a.taxonomy and not a.bank:
        ap.error("give --taxonomy and/or --bank")
    for t in a.taxonomy:
        print("wrote", write_taxonomy_embeddings(Path(t), a.clip_id))
    if a.bank:
        print("wrote", write_bank(a.clip_id))


if __name__ == "__main__":
    main()
