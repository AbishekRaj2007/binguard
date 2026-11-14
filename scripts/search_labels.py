#!/usr/bin/env python3
"""Find ImageNet class names by keyword (to build or edit a taxonomy).

    python scripts/search_labels.py bottle can paper
    python scripts/search_labels.py --all                 # list all 1000 classes
    python scripts/search_labels.py bag --taxonomy taxonomies/wet_dry.json

Shows the class index, exact name (copy this into the taxonomy) and, with
--taxonomy, which category the class currently belongs to.
"""
import argparse

import _bootstrap  # noqa: F401  (adds src/ to sys.path)
from drybin.mapper import load_class_names, load_taxonomy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("words", nargs="*", help="case-insensitive substrings to search for")
    ap.add_argument("--all", action="store_true", help="print every class")
    ap.add_argument("--taxonomy", help="also show the category each match is mapped to")
    a = ap.parse_args()
    if not a.words and not a.all:
        ap.error("give at least one word, or --all")
    names = load_class_names()
    tax = load_taxonomy(a.taxonomy, names) if a.taxonomy else None
    hits = [(i, n) for i, n in enumerate(names)
            if a.all or any(w.lower() in n.lower() for w in a.words)]
    for i, n in hits:
        cat = (tax.category_of(i) or "-") if tax else ""
        print(f"{i:4d}  {n:32s} {cat}")
    print(f"\n{len(hits)} match(es). Copy the exact name (in quotes) into a taxonomy's keywords list.")


if __name__ == "__main__":
    main()
