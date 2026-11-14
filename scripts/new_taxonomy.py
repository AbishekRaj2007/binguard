#!/usr/bin/env python3
"""Create a taxonomy JSON for ANY organiser label set in one command.

Automatic (guesses material groups from the label names):
    python scripts/new_taxonomy.py --labels "Organic" "Recyclable" "Reject" --out taxonomies/day.json

Explicit (you choose which material groups go into each label):
    python scripts/new_taxonomy.py --labels Biodegradable "Non-Biodegradable" \
        --assign "Biodegradable=food,garden" \
        --assign "Non-Biodegradable=plastic,paper,glass,metal,multilayer" \
        --out taxonomies/day.json

Groups live in taxonomies/groups.json:
    food garden plastic paper soiled_paper glass metal multilayer sanitary
    textile ceramic_cup ewaste hazardous
The generated file is validated (every keyword resolved) before it is written.
Edit it afterwards to add/remove individual ImageNet classes
(find names with scripts/search_labels.py).

CLIP (recommended mode): the taxonomy also gets a "clip" block with concept prompts from the same
groups, and taxonomies/clip/<name>__<clip_id>.npz with their text embeddings:
  * laptop with open_clip installed  -> embeddings computed fresh, plus "<label> waste" as a prompt
  * Pi / offline                      -> embeddings looked up in the precomputed concept bank
                                        (taxonomies/clip/concept_bank__<clip_id>.npz)
Use --no-clip to skip.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from drybin.mapper import TaxonomyError, build_taxonomy

GROUPS_FILE = Path(_bootstrap.ROOT) / "taxonomies" / "groups.json"
FILLER = {"waste", "wastes", "item", "items", "bin", "material", "materials", "trash", "garbage", "the", "and"}
NEGATIONS = {"non", "not", "un"}


def label_forms(label: str) -> tuple[str, set]:
    tokens = [t for t in re.split(r"[^a-z0-9]+", label.lower()) if t and t not in FILLER]
    return "".join(tokens), set(tokens)


def synonym_rank(label: str, synonyms: list[str]):
    """Index of the first synonym that matches this label, or None."""
    joined, tokens = label_forms(label)
    for rank, syn in enumerate(synonyms):
        if syn == joined:
            return rank
        if syn in tokens and not (tokens & NEGATIONS):
            return rank
    return None


def auto_assign(labels, synonyms: dict) -> dict:
    assign = {l: [] for l in labels}
    for group, syns in synonyms.items():
        ranked = [(r, i, l) for i, l in enumerate(labels)
                  if (r := synonym_rank(l, syns)) is not None]
        if ranked:
            _, _, winner = min(ranked)
            assign[winner].append(group)
    return assign


def write_clip_embeddings(tax_path: Path, labels: list, clip_id: str) -> str:
    """Fresh embeddings with open_clip if available (adds '<label> waste' prompts), else concept bank."""
    import importlib.util
    import numpy as np
    root = Path(_bootstrap.ROOT)
    if importlib.util.find_spec("open_clip") and (root / "models" / f"{clip_id}_fp32.json").exists():
        import clip_text
        extra = {lab: [f"{lab.lower()} waste"] for lab in labels}
        out = clip_text.write_taxonomy_embeddings(tax_path, clip_id, extra=extra)
        return f"wrote {out} (fresh, open_clip; includes label-name prompts)"
    bank_p = root / "taxonomies" / "clip" / f"concept_bank__{clip_id}.npz"
    if not bank_p.exists():
        return f"SKIPPED: no open_clip and no concept bank {bank_p} (recommended mode unavailable; use --mode fast)"
    bank = np.load(bank_p)
    index = {str(c): i for i, c in enumerate(bank["concepts"])}
    spec = json.loads(tax_path.read_text())
    emb, idx, names, missing = [], [], [], []
    for i, lab in enumerate(labels):
        for c in spec["clip"]["concepts"][lab]:
            if c in index:
                emb.append(bank["emb"][index[c]])
                idx.append(i)
                names.append(c)
            else:
                missing.append(c)
    if sorted(set(idx)) != list(range(len(labels))):
        return "SKIPPED: some labels have no concept in the offline bank (recommended mode unavailable)"
    out = tax_path.parent / "clip" / f"{tax_path.stem}__{clip_id}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, emb=np.stack(emb), label_idx=np.array(idx), concepts=np.array(names),
             labels=np.array(labels), scale=np.array(100.0))
    return f"wrote {out} (offline concept bank{', missing ' + str(missing) if missing else ''})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", nargs="+", required=True, help="organiser category names, exactly as given")
    ap.add_argument("--assign", action="append", default=[],
                    help='"Label=group1,group2" (overrides the automatic guess for that label)')
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--tau-conf", type=float, default=0.35)
    ap.add_argument("--tau-margin", type=float, default=0.10)
    ap.add_argument("--clip-id", default="mobileclip2_s0", help="CLIP model id for the text embeddings")
    ap.add_argument("--no-clip", action="store_true", help="do not create CLIP concepts / embeddings")
    a = ap.parse_args()

    spec = json.loads(GROUPS_FILE.read_text(encoding="utf-8"))
    groups, synonyms = spec["groups"], spec["synonyms"]
    assign = auto_assign(a.labels, synonyms)
    for item in a.assign:
        if "=" not in item:
            sys.exit(f"--assign must look like Label=group1,group2 (got {item!r})")
        lab, gs = item.split("=", 1)
        if lab not in a.labels:
            sys.exit(f"--assign label {lab!r} is not one of --labels {a.labels}")
        chosen = [g.strip() for g in gs.split(",") if g.strip()]
        bad = [g for g in chosen if g not in groups]
        if bad:
            sys.exit(f"unknown group(s) {bad}. Valid groups: {', '.join(groups)}")
        for other in assign:          # a group belongs to one label only
            assign[other] = [g for g in assign[other] if g not in chosen]
        assign[lab] = chosen

    empty = [l for l, gs in assign.items() if not gs]
    if empty:
        sys.exit(f"Could not guess groups for {empty}. Add e.g. --assign \"{empty[0]}=plastic,paper\".\n"
                 f"Valid groups: {', '.join(groups)}")

    cmap, seen = {}, {}
    for lab in a.labels:
        kws = []
        for g in assign[lab]:
            for kw in groups[g]:
                k = kw.lower()
                if k in seen and seen[k] != lab:
                    print(f"  note: '{kw}' already in {seen[k]}, not adding to {lab}")
                    continue
                if k not in seen:
                    seen[k] = lab
                    kws.append(kw)
        cmap[lab] = {"groups": assign[lab], "keywords": kws}

    tax = {"description": f"Generated by new_taxonomy.py for labels {a.labels}",
           "labels": a.labels, "top_k": a.top_k, "tau_conf": a.tau_conf,
           "tau_margin": a.tau_margin, "map": cmap}
    clip_concepts = spec.get("clip_concepts", {})
    if not a.no_clip:
        concepts, seen_c = {}, set()
        for lab in a.labels:
            concepts[lab] = []
            for g in assign[lab]:
                for c in clip_concepts.get(g, []):
                    if c not in seen_c:
                        seen_c.add(c)
                        concepts[lab].append(c)
        tax["clip"] = {"concepts": concepts, "scale": 100}
    try:
        t = build_taxonomy(tax)
    except TaxonomyError as e:
        sys.exit(f"Generated taxonomy is invalid: {e}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(tax, indent=2) + "\n", encoding="utf-8")
    for lab in a.labels:
        n_clip = len(tax.get("clip", {}).get("concepts", {}).get(lab, []))
        print(f"  {lab:20s} <- groups {assign[lab]}  ({len(t.indices[lab])} ImageNet classes, {n_clip} CLIP prompts)")
    if not a.no_clip:
        print("  CLIP:", write_clip_embeddings(Path(a.out), a.labels, a.clip_id))
    print(f"Wrote {a.out}. Check the groups above make sense, then run with --taxonomy {a.out}")


if __name__ == "__main__":
    main()
