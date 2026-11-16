#!/usr/bin/env python3
"""Review user-reported items and add approved phrases to MobileCLIP2-S0's taxonomy.

    python scripts/review_new_items.py list wet_dry
    python scripts/review_new_items.py approve wet_dry PHOTO_KEY --phrase "a toothpaste tube"
    python scripts/review_new_items.py reject wet_dry PHOTO_KEY

Run on the Mac if a new phrase needs open_clip. Approval changes the taxonomy JSON and its
MobileCLIP2-S0 text-vector sidecar; restart the web app, then redeploy both files to the Pi.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import _bootstrap

_bootstrap.ensure(("numpy",))
import numpy as np  # noqa: E402

from drybin.mapper import load_taxonomy  # noqa: E402
from drybin.pipeline import clip_embeddings_path  # noqa: E402

ROOT = _bootstrap.ROOT
CLIP_ID = "mobileclip2_s0"


def approve(taxonomy: str, key: str, phrase: str | None = None, feedback_root: Path | None = None,
            tax_root: Path | None = None) -> dict:
    feedback_root = feedback_root or ROOT / "feedback"
    tax_root = tax_root or ROOT / "taxonomies"
    tax_path = tax_root / f"{taxonomy}.json"
    tax = load_taxonomy(tax_path)
    proposals_path = feedback_root / taxonomy / "proposals.json"
    proposals = json.loads(proposals_path.read_text(encoding="utf-8"))
    entry = next((p for p in proposals if p["key"] == key and p["status"] == "pending"), None)
    if entry is None:
        raise ValueError("pending proposal not found")
    phrase = " ".join((phrase or entry["name"]).split())
    if not 2 <= len(phrase) <= 80 or any(ord(c) < 32 for c in phrase):
        raise ValueError("description must be 2-80 printable characters")
    sidecar = clip_embeddings_path(tax, CLIP_ID)
    if not sidecar.exists():
        raise ValueError(f"missing {sidecar}")
    spec = json.loads(tax_path.read_text(encoding="utf-8"))
    concepts = spec["clip"]["concepts"]
    label = entry["label"]
    for other, names in concepts.items():
        if phrase in names and other != label:
            raise ValueError(f"{phrase!r} is already assigned to {other}; review the rule manually")

    with np.load(sidecar, allow_pickle=False) as z:
        current = {k: z[k].copy() for k in z.files}
    if [str(x) for x in current["labels"]] != tax.labels:
        raise ValueError("CLIP sidecar labels differ from taxonomy")
    if phrase not in concepts[label]:
        bank = tax_root / "clip" / f"concept_bank__{CLIP_ID}.npz"
        vector = None
        with np.load(bank, allow_pickle=False) as z:
            for c, e in zip(z["concepts"], z["emb"]):
                if str(c) == phrase:
                    vector = np.asarray(e, dtype=np.float32)
                    break
        if vector is None:
            if importlib.util.find_spec("open_clip") is None:
                raise ValueError("new phrase needs open_clip on the Mac (pip install -r requirements-clip.txt); "
                                 "proposal remains pending")
            import clip_text
            vector = np.asarray(clip_text.embed_concepts(
                CLIP_ID, [phrase], spec["clip"].get("templates", clip_text.TEMPLATES))[0], dtype=np.float32)
        if vector.shape != current["emb"].shape[1:]:
            raise ValueError("text embedding dimension does not match the MobileCLIP2-S0 sidecar")
        concepts[label].append(phrase)
        current["emb"] = np.concatenate([current["emb"], vector[None, :]])
        current["label_idx"] = np.append(current["label_idx"], tax.labels.index(label))
        current["concepts"] = np.append(current["concepts"], phrase)

    entry["status"] = "approved"
    entry["phrase"] = phrase
    tax_tmp = tax_path.with_suffix(".json.tmp")
    bank_tmp = sidecar.with_suffix(".npz.tmp")
    proposal_tmp = proposals_path.with_suffix(".json.tmp")
    try:
        tax_tmp.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with bank_tmp.open("wb") as f:
            np.savez(f, **current)
        proposal_tmp.write_text(json.dumps(proposals, indent=2) + "\n", encoding="utf-8")
        # All input and output are ready before replacing any live file.
        tax_tmp.replace(tax_path)
        bank_tmp.replace(sidecar)
        proposal_tmp.replace(proposals_path)
    finally:
        for tmp in (tax_tmp, bank_tmp, proposal_tmp):
            tmp.unlink(missing_ok=True)
    return entry


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["list", "approve", "reject"])
    ap.add_argument("taxonomy")
    ap.add_argument("key", nargs="?")
    ap.add_argument("--phrase", help="reviewed CLIP description (defaults to the reported item name)")
    args = ap.parse_args()
    tax = load_taxonomy(ROOT / "taxonomies" / f"{args.taxonomy}.json")
    path = ROOT / "feedback" / tax.name / "proposals.json"
    proposals = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if args.action == "list":
        for p in proposals:
            print(f"{p['status']:8} {p['key']}  {p['name']} -> {p['label']}  "
                  f"photo: feedback/{tax.name}/images/{p['key']}.jpg")
        if not proposals:
            print("No reported items.")
        return
    if not args.key:
        ap.error("approve/reject requires PHOTO_KEY")
    if args.action == "approve":
        print("Approved:", approve(tax.name, args.key, args.phrase))
        return
    entry = next((p for p in proposals if p["key"] == args.key and p["status"] == "pending"), None)
    if entry is None:
        ap.error("pending proposal not found")
    entry["status"] = "rejected"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(proposals, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print("Rejected:", entry)


if __name__ == "__main__":
    main()
