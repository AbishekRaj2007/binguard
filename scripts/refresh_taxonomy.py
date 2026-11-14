#!/usr/bin/env python3
"""After editing a taxonomy JSON, rebuild its CLIP file so the change takes effect. Works offline (Pi).

    python scripts/refresh_taxonomy.py taxonomies/recyclable.json

Typical edit: move "a plastic bottle" from "Recyclable" to "Non-Recyclable" in the "clip" -> "concepts"
lists (and the ImageNet names such as "water bottle" in "map"), then run this. It:

  1. validates the file (unknown ImageNet names, a class in two categories, ... fail loudly);
  2. rebuilds taxonomies/clip/<name>__<clip_id>.npz. Each description's embedding is found, in order, in:
       - the file's current .npz (a description that only MOVED between categories needs nothing new),
       - the offline concept bank (taxonomies/clip/concept_bank__<clip_id>.npz, ~85 common phrases),
       - open_clip, if installed (laptop: `pip install -r requirements-clip.txt`) for brand-new wording;
     a description found nowhere is reported and skipped;
  3. warns if the few-shot examples / trained classifier were made for different labels (rebuild them);
     note they learned the OLD rule from their labelled photos, so for a rule change use mode `accurate`,
     or relabel the photos and rebuild them.
Restart the web app afterwards (it keeps loaded modes in memory).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import _bootstrap

_bootstrap.ensure(("numpy",))

import numpy as np  # noqa: E402

from drybin.mapper import TaxonomyError, load_taxonomy  # noqa: E402
from drybin.pipeline import clip_embeddings_path, fewshot_path, head_path  # noqa: E402

ROOT = _bootstrap.ROOT


def known_embeddings(paths) -> dict[str, np.ndarray]:
    found = {}
    for p in paths:
        if p.exists():
            z = np.load(p, allow_pickle=False)
            for c, e in zip(z["concepts"], z["emb"]):
                found.setdefault(str(c), np.asarray(e, np.float32))
    return found


def refresh(tax_path: Path, clip_id: str = "mobileclip2_s0", fresh: bool = False) -> dict:
    tax = load_taxonomy(tax_path)          # raises TaxonomyError with a helpful message
    spec = json.loads(tax_path.read_text())
    block = spec.get("clip") or {}
    concepts = block.get("concepts")
    if not concepts:
        raise SystemExit(f"{tax_path} has no \"clip\": {{\"concepts\": ...}} block (CLIP modes unavailable)")
    out = clip_embeddings_path(tax, clip_id)
    bank = ROOT / "taxonomies" / "clip" / f"concept_bank__{clip_id}.npz"
    known = {} if fresh else known_embeddings([out, bank])
    wanted = [(i, c) for i, lab in enumerate(tax.labels) for c in concepts.get(lab, [])]
    new = sorted({c for _, c in wanted if c not in known})
    source = "existing embeddings + offline concept bank"
    if new and importlib.util.find_spec("open_clip"):
        import clip_text
        templates = block.get("templates", clip_text.TEMPLATES)
        for c, e in zip(new, clip_text.embed_concepts(clip_id, new, templates)):
            known[c] = e
        source += f" + open_clip for {len(new)} new description(s)"
    missing = sorted({c for _, c in wanted if c not in known})
    keep = [(i, c) for i, c in wanted if c in known]
    empty = [lab for i, lab in enumerate(tax.labels) if not any(j == i for j, _ in keep)]
    if empty:
        raise SystemExit(f"no usable CLIP description for {empty}. Missing (need open_clip on a laptop, or use "
                         f"phrases from the concept bank: scripts/refresh_taxonomy.py --bank): {missing}")
    np.savez(out, emb=np.stack([known[c] for _, c in keep]), label_idx=np.array([i for i, _ in keep]),
             concepts=np.array([c for _, c in keep]), labels=np.array(tax.labels),
             scale=np.array(float(block.get("scale", 100.0))))
    warnings = []
    for kind, p in (("few-shot examples", fewshot_path(tax, clip_id)), ("trained classifier", head_path(tax, clip_id))):
        if p.exists():
            labels = [str(x) for x in np.load(p)["labels"]]
            if labels != tax.labels:
                warnings.append(f"{kind} {p.name} has labels {labels}, taxonomy has {tax.labels}: rebuild it")
            else:
                warnings.append(f"{kind} {p.name} still reflects its labelled photos (the old rule, if you moved "
                                f"items): use mode `accurate` for rule changes, or relabel the photos and rebuild it")
    return {"out": out, "n": len(keep), "per_label": {l: sum(1 for i, _ in keep if i == k) for k, l in enumerate(tax.labels)},
            "missing": missing, "source": source, "warnings": warnings}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("taxonomy", nargs="?", help="taxonomy JSON you edited")
    ap.add_argument("--clip-id", default="mobileclip2_s0")
    ap.add_argument("--fresh", action="store_true", help="recompute every description with open_clip (laptop)")
    ap.add_argument("--bank", action="store_true", help="list the descriptions available offline")
    a = ap.parse_args()
    if a.bank:
        z = np.load(ROOT / "taxonomies" / "clip" / f"concept_bank__{a.clip_id}.npz")
        print("\n".join(sorted(str(c) for c in z["concepts"])))
        return
    if not a.taxonomy:
        ap.error("give the taxonomy JSON (or --bank)")
    try:
        r = refresh(Path(a.taxonomy), a.clip_id, a.fresh)
    except TaxonomyError as e:
        sys.exit(f"ERROR: {e}")
    print(f"wrote {r['out']}: {r['n']} descriptions {r['per_label']} ({r['source']})")
    if r["missing"]:
        print(f"SKIPPED (no embedding offline; reword with a bank phrase, or run on a laptop with open_clip): "
              f"{r['missing']}")
    for w in r["warnings"]:
        print("NOTE:", w)
    print("Restart the web app to load the change.")


if __name__ == "__main__":
    main()
