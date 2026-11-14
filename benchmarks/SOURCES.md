# Benchmark datasets, licences and label mapping

The benchmark images are **downloaded by `scripts/download_benchmark.py`, not committed**. They're
gitignored under `benchmarks/data/`. Only the split manifests (`benchmarks/splits/*.csv`, listing which file
is in which split) are committed, so everyone evaluates on exactly the same images. Neither download needs
a login.

| Dataset | What it is | Source | Licence | SHA-256 of the zip |
|---|---|---|---|---|
| **RealWaste** | 4,752 photos of real waste on a conveyor at a landfill / resource-recovery facility (Wollongong, Australia), 9 classes | UCI Machine Learning Repository #908, `https://archive.ics.uci.edu/static/public/908/realwaste.zip` (688 MB). Paper: Single et al., *RealWaste*, Information 14(12):633, 2023 | UCI lists **CC BY 4.0**; the dataset README says **CC BY-NC-SA 4.0**. We follow the stricter one: images are used only for non-commercial evaluation and never redistributed. | `1ede08b3…95b2f3` |
| **TrashNet** | 2,527 studio photos of single items on a white board, 6 classes | `garythung/trashnet` on Hugging Face, `dataset-resized.zip` (43 MB) | **MIT** | `c060e8ab…a8b8c` |

## Label mapping

| Benchmark label | RealWaste classes | TrashNet classes |
|---|---|---|
| **Wet** | Food Organics, Vegetation | — |
| **Dry** | Cardboard, Glass, Metal, Paper, Plastic, Textile Trash | cardboard, glass, metal, paper, plastic, trash |
| **Recyclable** | Cardboard, Glass, Metal, Paper, Plastic | cardboard, glass, metal, paper, plastic |
| **Non-Recyclable** | Food Organics, Vegetation, Textile Trash, Miscellaneous Trash | trash |

Decisions:
- **RealWaste "Miscellaneous Trash" is excluded from Wet/Dry.** It's mixed and unlabeled, so it could be
  either.
- **Textile counts as Non-Recyclable.** Most Indian MRFs don't recover it.
- **Plastic counts as Recyclable,** because both datasets label it that way, even though thin film often
  isn't recovered in practice.

## Sampling and split

- **Global split first.** Every source image is assigned to **TUNE** or **TEST** once, by a seeded hash
  (seed 2026), before any per-label-set sampling. So no image is in TUNE for one label set and TEST for
  the other. This is verified: the overlap is 0.
- **Per label set:** 150 images per label per split, spread evenly over the source classes in the table
  above. That gives 300 TUNE and 300 TEST images for Wet/Dry, and the same again for Recyclable.
- **TUNE** was used for every decision: taxonomy and prompt edits, top-k, ensemble weights, TTA,
  thresholds, and INT8 agreement checks. **TEST** was run only after a configuration was frozen, and its
  numbers are only reported, never used to choose. The full log is in [TUNING.md](TUNING.md).

## Caveats

- Wet images come only from RealWaste (landfill conveyor photos). TrashNet has no food class.
- 300 images per label set gives a 95% confidence interval of about ±3–4 points on accuracy, so
  differences of 1–2 points are noise.
- Neither dataset is Indian household waste. The organisers' images on the day will look different.
