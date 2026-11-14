#!/usr/bin/env python3
"""Download the open waste datasets and build the honest TUNE / TEST benchmark splits.

    python scripts/download_benchmark.py              # download (if needed) + extract sampled images
    python scripts/download_benchmark.py --rebuild-splits   # re-sample manifests (changes the benchmark!)

Datasets (no login needed; see benchmarks/SOURCES.md for licences):
  * RealWaste (UCI #908): real landfill photos, 9 classes incl. Food Organics + Vegetation
  * TrashNet (garythung/trashnet on Hugging Face, resized version): studio photos, 6 classes

The images are NOT committed (gitignored under benchmarks/data/). The split manifests in
benchmarks/splits/*.csv ARE committed, so everyone evaluates on exactly the same images.

Split rule (fixed seed): every source image is assigned to TUNE or TEST *once*, globally, by a
seeded hash, before any label-set sampling. So an image can never be in TUNE for one label set and
TEST for another. TEST is for reporting only: never look at it while editing taxonomies or thresholds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
RAW = BENCH / "data" / "raw"
IMAGES = BENCH / "data" / "images"
SPLITS = BENCH / "splits"
SEED = 2026
UA = {"User-Agent": "DryBinGuard-benchmark/1.0"}

DATASETS = {
    "realwaste": {
        "url": "https://archive.ics.uci.edu/static/public/908/realwaste.zip",
        "sha256": "1ede08b32358ee62065bcc1c8cb47a2ece04e8dff5b1fb53342bb8750895b2f3",
        "prefix": "realwaste-main/RealWaste/",
    },
    "trashnet": {
        "url": "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip",
        "sha256": "c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c",
        "prefix": "dataset-resized/",
    },
}

# label set -> label -> list of (dataset, source class, images per split)
# 150 + 150 per label per split  => 300 TUNE + 300 TEST images per label set.
LABEL_SETS = {
    "wet_dry": {
        "Wet": [("realwaste", "Food Organics", 75), ("realwaste", "Vegetation", 75)],
        "Dry": [("realwaste", "Cardboard", 13), ("realwaste", "Glass", 13), ("realwaste", "Metal", 13),
                ("realwaste", "Paper", 13), ("realwaste", "Plastic", 13), ("realwaste", "Textile Trash", 12),
                ("trashnet", "cardboard", 12), ("trashnet", "glass", 12), ("trashnet", "metal", 12),
                ("trashnet", "paper", 12), ("trashnet", "plastic", 12), ("trashnet", "trash", 13)],
    },
    "recyclable": {
        "Recyclable": [("realwaste", "Cardboard", 15), ("realwaste", "Glass", 15), ("realwaste", "Metal", 15),
                       ("realwaste", "Paper", 15), ("realwaste", "Plastic", 15), ("trashnet", "cardboard", 15),
                       ("trashnet", "glass", 15), ("trashnet", "metal", 15), ("trashnet", "paper", 15),
                       ("trashnet", "plastic", 15)],
        "Non-Recyclable": [("realwaste", "Food Organics", 38), ("realwaste", "Vegetation", 37),
                           ("realwaste", "Textile Trash", 25), ("realwaste", "Miscellaneous Trash", 25),
                           ("trashnet", "trash", 25)],
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str) -> Path:
    info = DATASETS[name]
    RAW.mkdir(parents=True, exist_ok=True)
    dst = RAW / f"{name}.zip"
    if dst.exists() and sha256(dst) == info["sha256"]:
        return dst
    print(f"downloading {name} from {info['url']} ...", flush=True)
    tmp = dst.with_suffix(".part")
    with urllib.request.urlopen(urllib.request.Request(info["url"], headers=UA), timeout=120) as r, \
            open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    got = sha256(tmp)
    if got != info["sha256"]:
        tmp.unlink()
        sys.exit(f"{name}: checksum mismatch ({got}). The upstream file changed; update DATASETS.")
    tmp.rename(dst)
    return dst


def list_images(zf: zipfile.ZipFile, prefix: str) -> dict[str, list[str]]:
    by_class = defaultdict(list)
    for n in zf.namelist():
        if not n.startswith(prefix) or "__MACOSX" in n or not n.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        parts = n[len(prefix):].split("/")
        if len(parts) == 2:
            by_class[parts[0]].append(parts[1])
    return {k: sorted(v) for k, v in by_class.items()}


def split_of(dataset: str, cls: str, file: str) -> str:
    h = hashlib.sha1(f"{SEED}:{dataset}/{cls}/{file}".encode()).digest()
    return "tune" if h[0] % 2 == 0 else "test"


def build_splits(zips: dict) -> None:
    pools = defaultdict(list)          # (dataset, class, split) -> files
    for ds, zf in zips.items():
        for cls, files in list_images(zf, DATASETS[ds]["prefix"]).items():
            for f in files:
                pools[(ds, cls, split_of(ds, cls, f))].append(f)
    SPLITS.mkdir(parents=True, exist_ok=True)
    for ls, labels in LABEL_SETS.items():
        for split in ("tune", "test"):
            rows = []
            for label, sources in labels.items():
                for ds, cls, n in sources:
                    pool = pools[(ds, cls, split)]
                    if len(pool) < n:
                        sys.exit(f"not enough images in {ds}/{cls}/{split}: {len(pool)} < {n}")
                    rng = random.Random(f"{SEED}:{ls}:{split}:{ds}:{cls}")
                    for f in sorted(rng.sample(pool, n)):
                        rows.append({"filename": f"{ds}/{cls}/{f}", "label": label,
                                     "dataset": ds, "source_class": cls})
            out = SPLITS / f"{ls}_{split}.csv"
            with open(out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["filename", "label", "dataset", "source_class"])
                w.writeheader()
                w.writerows(rows)
            print(f"wrote {out.relative_to(ROOT)} ({len(rows)} images)")


def read_manifest(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def extract(zips: dict) -> int:
    needed = set()
    for m in SPLITS.glob("*.csv"):
        needed |= {r["filename"] for r in read_manifest(m)}
    n = 0
    for rel in sorted(needed):
        ds, cls, f = rel.split("/", 2)
        dst = IMAGES / rel
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(zips[ds].read(f"{DATASETS[ds]['prefix']}{cls}/{f}"))
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild-splits", action="store_true", help="re-sample the split manifests")
    a = ap.parse_args()
    zips = {ds: zipfile.ZipFile(download(ds)) for ds in DATASETS}
    if a.rebuild_splits or not any(SPLITS.glob("*.csv")):
        build_splits(zips)
    n = extract(zips)
    total = sum(1 for _ in IMAGES.rglob("*.jpg"))
    print(f"extracted {n} new images; {total} benchmark images in {IMAGES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
