#!/usr/bin/env python3
"""Build a small, reproducible single-object TACO stress set (no model tuning)."""
import csv
import json
import random
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

annotations = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
images = out / 'images'
images.mkdir(parents=True, exist_ok=True)
by_image = defaultdict(list)
for ann in annotations['annotations']:
    by_image[ann['image_id']].append(ann)

# Clear material examples. Local recycling rules can differ, so treat these
# labels as a challenge-set convention, not universal disposal instructions.
groups = {
    'Recyclable': [5, 6, 12, 33],  # clear bottle, glass bottle, can, paper
    'Non-Recyclable': [31, 42, 57, 59],  # tissue, crisp packet, foam, cigarette
}
rng = random.Random(42)
rows = []
for label, category_ids in groups.items():
    for category_id in category_ids:
        candidates = []
        for image in annotations['images']:
            ann = by_image[image['id']]
            if len(ann) != 1 or ann[0]['category_id'] != category_id:
                continue
            fraction = ann[0]['area'] / (image['width'] * image['height'])
            if 0.01 <= fraction <= 0.5 and image.get('flickr_640_url'):
                candidates.append((image, fraction))
        rng.shuffle(candidates)
        for image, fraction in candidates[:2]:
            name = f"taco_{image['id']:04d}.jpg"
            # The original TACO image host currently returns HTTP 403. This
            # public mirror retains the dataset's batch and filename layout.
            mirror_name = image['file_name'].replace('/', '_')
            url = f'https://huggingface.co/datasets/pictograph/taco/resolve/main/train/{mirror_name}'
            try:
                urllib.request.urlretrieve(url, images / name)
            except Exception as exc:
                print(f'SKIP {name}: {exc}', file=sys.stderr)
                continue
            rows.append((name, label, category_id, round(fraction, 4), url))

with (out / 'labels.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['filename', 'label'])
    writer.writerows((name, label) for name, label, *_ in rows)
with (out / 'manifest.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['filename', 'label', 'taco_category_id', 'object_area_fraction', 'source_url'])
    writer.writerows(rows)
print(f'Downloaded {len(rows)} images to {images}')
