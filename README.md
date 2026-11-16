# Dry-Bin Guard: offline waste triage with ExecuTorch on Raspberry Pi

[![CI](https://github.com/AbishekRaj2007/binguard/actions/workflows/ci.yml/badge.svg)](https://github.com/AbishekRaj2007/binguard/actions/workflows/ci.yml)

Dry-Bin Guard is our entry for **Namma AI Hackathon (nasscom CoE IoT & AI + Arm), Problem Statement 3:
edge-based waste sorting with ExecuTorch on Raspberry Pi**. The design is summarised in
[`docs/PROPOSAL_SUMMARY.md`](docs/PROPOSAL_SUMMARY.md).

**Pretrained** image encoders run **fully offline** through **ExecuTorch + XNNPACK**
and sort each image into the organisers' own categories, for example *Wet / Dry* or *Recyclable /
Non-Recyclable*. The optional `accurate_trained` mode fits a small classifier on frozen MobileCLIP
features; it does not fine-tune the base encoder. There's no cloud.

- **ImageNet classifiers** predict things like "banana" or "water bottle". Our **Confidence-Weighted
  Ontology Mapper** adds up the probabilities of every fine class belonging to each category, using a
  small JSON file.
- **Zero-shot CLIP** (MobileCLIP2-S0) compares the photo with short text descriptions ("food scraps",
  "a flattened cardboard box"). The text is turned into numbers once, on the laptop.
- **Every image gets an answer** (its best category). A separate **low-confidence flag** marks the ones a
  human should double-check. `--abstain` brings back the old behaviour of answering "REVIEW" instead.

<p align="center">
<img src="docs/img/sample_success.jpg" width="300" alt="confident correct prediction">
<img src="docs/img/sample_review.jpg" width="300" alt="low-confidence prediction with amber frame">
</p>

---

## Modes: which one to run

| Mode | What runs | Honest TEST accuracy (Wet/Dry · Recyclable) | Laptop / CI ARM64 latency | Size | When to use |
|---|---|---|---|---|---|
| **`recommended`** (default) | ResNet-50 INT8 + mapper over all classes | **91.3% · 76.3%** (mean 83.8%) | 4.9 ms / 26 ms | 25.9 MB | Most accurate configuration inside the Pi 5 budget under our (pessimistic) 5× estimate |
| **`accurate`** | zero-shot MobileCLIP2-S0 (FP32) | **97.0% · 87.0%** (mean 92.0%) | 17 ms / 95 ms | 45.5 MB | Best accuracy; measured at about 95 ms on our Pi 5 |
| **`accurate_fewshot`** (new) | `accurate` + a vote from 300 labelled example photos (no training) | **99.0% · 90.0%** (mean 94.5%) | 17 ms / ~95 ms (same model as `accurate`) | 45.5 MB + 0.3 MB examples | Best accuracy. Same Pi rule as `accurate`. Examples are from the benchmark datasets: rebuild them from photos like the organisers' for the day (see below) |
| **`accurate_trained`** (new) | `accurate`'s CLIP features + a 4 kB classifier trained on labelled photos: **the model decides**, no rules file | **99.0% · 89.7%** (mean 94.3%) | same as `accurate` | 45.5 MB + 6 kB | When you have labelled photos (≥ 25 per label, ideally 50+) that look like the organisers' items, labelled by their rules |
| **`fast`** (fallback) | MobileNetV2 INT8 + top-5 mapper (the original pipeline) | 85.7% · 59.7% (mean 72.7%) | 2 ms / 4 ms | 3.8 MB | Fast and safe fallback; tiny |

The numbers come from an **honest held-out benchmark**: 600 TEST images from two public waste datasets
(RealWaste and TrashNet) that were never looked at while choosing anything. Full table, per-class accuracy
and confusion matrices: **[benchmarks/LEADERBOARD.md](benchmarks/LEADERBOARD.md)**. How it was tuned:
[benchmarks/TUNING.md](benchmarks/TUNING.md).

**About the Pi budget.** The original planning estimate was 5× CI ARM64 latency, which put CLIP above
the 150 ms budget. We have since measured MobileCLIP2-S0 FP32 on the real Pi 5 at about **95 ms per
image** for model execution (see [Pi challenge measurements](docs/PI_CHALLENGE_AND_PITCH.md)).
The web app can select `accurate` directly; without `--mode`, it starts with the first ready mode
(currently `accurate_fewshot` for the built-in Wet/Dry taxonomy).

---

## How this maps to the hackathon deliverables

| Hackathon deliverable | Where it is |
|---|---|
| Verified pretrained model running offline via ExecuTorch on the Pi | `models/*.pte` (torchvision ResNet-50 / MobileNetV2 INT8, MobileCLIP2-S0, plus Arm-verified ResNet-18/50 from huggingface.co/Arm), run by `scripts/run_triage.py` (Python) or `cpp/drybin_runner` (C++) |
| Predicted category for each image | `predictions.csv` (pred, `low_confidence`, confidence, top-3 classes/concepts) and the terminal log |
| Results table: prediction vs label, total correct, accuracy | `results.md` (made by `scripts/report.py`) |
| At least 2 sample outputs | `annotated/*.jpg` (green = correct, red = wrong, amber frame = low confidence) |
| Model name, inference time per image, model size, memory | `benchmark.json`, `results.md`, [LEADERBOARD.md](benchmarks/LEADERBOARD.md); C++ footprint in `outputs/cpp_runner.json` |
| 2-minute scenario pitch | [`docs/PITCH.md`](docs/PITCH.md) |
| Live demo for the judges (extra) | **Web app** with live camera and photo upload: `python tasks.py web` (see [Live web app](#live-web-app-judge-demo)) |
| *Not required:* training, robotics | Base-model fine-tuning and robotics are not built; an optional small classifier can be trained on frozen features |

---

## Quickstart (any laptop: Windows, macOS, Linux)

You need **git** and **Python 3.11, 3.12 or 3.13**. The setup step can install Python for you.

**macOS / Linux**
```bash
git clone https://github.com/AbishekRaj2007/binguard.git
cd binguard
./run.sh setup     # creates .venv and installs everything (5-10 min the first time)
./run.sh test      # all tests should pass
./run.sh demo      # recommended + accurate + fast on samples/ -> outputs/demo/results.md
```

**Windows (PowerShell)**
```powershell
git clone https://github.com/AbishekRaj2007/binguard.git
cd binguard
.\run.ps1 setup    # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\run.ps1 test
.\run.ps1 demo
```

`run.sh` and `run.ps1` are thin wrappers around **`python tasks.py <command>`**, which needs only the
Python standard library. Native Windows works because ExecuTorch 1.6 ships Windows wheels. WSL is optional.

| Command | What it does |
|---|---|
| `python tasks.py setup` | Creates `.venv` and installs `requirements.txt` (or `requirements-pi.txt` on a Pi) |
| `python tasks.py test` | Runs pytest (preprocessing, mapper, pipeline/CLIP, end-to-end runner) |
| `python tasks.py demo` | Runs `recommended`, `accurate` and `fast` on `samples/` → `outputs/demo/results.md` + `annotated/` |
| `python tasks.py demo --legacy` | The original 4-model demo with REVIEW behaviour → `outputs/demo_legacy/` |
| `python tasks.py triage --images DIR --labels CSV --taxonomy JSON --out DIR` | Your images, with `recommended` and `fast` (add `--mode accurate`, or `--mode fast` only; `--abstain` for REVIEW) |
| `python tasks.py benchmark [--split test] [--limit N]` | Honest benchmark (downloads RealWaste + TrashNet, about 730 MB) and rebuilds the leaderboard |
| `python tasks.py export [--model resnet50 \| clip \| ...]` | Re-exports `.pte` files. **Optional:** the chosen ones are committed |
| `python tasks.py slides [--results DIR]` | Builds the judge deck (`slides/dry_bin_guard.pptx` + `.pdf` + speaker script) |
| `python tasks.py web [--lan]` | Live web app: camera + photo upload, classified on this machine → http://localhost:8000 |
| `python tasks.py doctor` | Prints versions, OS and model sizes |

---

## On the Raspberry Pi

Step-by-step: [`docs/HACKATHON_DAY.md`](docs/HACKATHON_DAY.md). Commands only: [`docs/CHEATSHEET.md`](docs/CHEATSHEET.md).
```bash
bash pi/setup_pi.sh                 # or: bash pi/setup_pi.sh --offline   (uses ./wheels)
.venv/bin/python tasks.py demo      # also times all three modes on this Pi
.venv/bin/python tasks.py triage --images ~/organiser/all --labels ~/organiser/labels.csv \
    --taxonomy taxonomies/wet_dry.json --out outputs/day            # add --mode accurate if fast enough
```
Without a Pi, the Pi path is tested in four ways:
- CI on native Linux ARM64 with Python 3.11, using `pi/setup_pi.sh`
- an offline linux/arm64 Docker container (`docker/smoke_test.sh --offline`)
- the same `.pte` files on every OS
- the C++ runner built and checked on ARM64 in CI

**C++ runner (real deployment footprint, no PyTorch):** `bash cpp/build.sh && .venv/bin/python cpp/check.py
models/resnet50_int8.pte`. Measured peak RSS on CI ARM64: **14.5 MB** (MobileNetV2 INT8), **57 MB**
(ResNet-50 INT8) and **70 MB** (MobileCLIP2-S0), against about 290 MB for the Python process.

---

## Trained classifier: let the model decide (no rules file)

In the other modes the model only names the object ("a plastic bottle") and a taxonomy file maps it to a category.
`accurate_trained` instead **learns the categories from labelled photos**: the CLIP network stays unchanged, and a tiny
logistic-regression classifier (about 4 kB) is trained on its image embeddings in seconds. TEST mean 94.3%, tied with
`accurate_fewshot` and above zero-shot `accurate` (92.0%); details in [TUNING.md §10](benchmarks/TUNING.md).

It learns whatever the labels say and what the training photos look like. The committed classifiers are trained on
the benchmark TUNE photos (landfill and studio shots), and one clean photo of orange halves fooled it. For the day,
retrain on photos labelled by the organisers' rules (25+ per label; works on the Pi too):
```bash
.venv/bin/python scripts/clip_head.py train --images ~/labelled --labels ~/labelled/labels.csv --taxonomy taxonomies/day.json
```
Never train on the images you are scored on.

---

## Live web app (judge demo)

```bash
python tasks.py web            # on this machine: open http://localhost:8000
python tasks.py web --lan      # also from other devices (a judge's laptop or phone): https://<pi-address>:8000
```
A browser page that classifies **on this machine**, with no internet and no new packages (Python standard library
server, plain HTML/JS, no CDN):
- **Live camera:** point the camera at an item, held inside the square. The answer updates several times a second
  (smoothed over recent frames). **Capture** (or Space) keeps a full-resolution shot in the session.
- **Image:** drop or choose photos (several at once), or **Take a photo** on a phone.
- **Every answer** shows the category, confidence, a green frame (confident) or amber frame (a person should check),
  the per-category scores, what the model saw, and the model time.
- **Switch live** between taxonomies and models (`accurate_fewshot`, `accurate_trained`, `accurate`, `recommended`, `fast`).
- **Runtime selector:** choose ExecuTorch Python or C++ in the page. C++ is disabled until `bash cpp/build.sh`
  has built the runner on that device. Restart with `--engine cpp` for the lowest RAM: Python libraries
  already loaded in a running process remain allocated after a live switch.
- **Decided by** shows what picked the category: the rules file, example photos, or the trained classifier.
- **This session:** mark each capture ✓ or ✗ to get a live accuracy in front of the judges, and download it as CSV.

**Lower RAM with the C++ engine (same answers).** Build the C++ runner once and the app uses it automatically:
```bash
bash cpp/build.sh        # needs cmake + a C++ compiler (macOS: brew install cmake | Pi: sudo apt install -y cmake g++)
```
The ExecuTorch Python runtime imports PyTorch (~160 MB) just to pass images in. The C++ engine runs the same `.pte`
files in a small C++ process per model, and the Python side needs only NumPy and Pillow. Measured on a Mac: **about 120 MB
instead of 285 MB** for the CLIP modes (app 49 MB + model 71 MB), 66 MB for `fast`. The outputs are **bit-identical**:
on all 600 TEST images every model gives exactly the same numbers, so every mode has exactly the same accuracy. The
header shows which engine is running; without the runner the app falls back to the Python runtime
(`--engine python|cpp` to force one at startup). The Runtime menu can switch between available engines
without restarting the page. The RAM figures above are Mac measurements, not a Pi C++ measurement.

**Camera and HTTPS.** Browsers only allow the camera on `localhost` or over HTTPS. On the Pi with a monitor, open
`http://localhost:8000` in its browser. From another device, use `--lan`: it serves HTTPS with a self-signed certificate
(made once with `openssl`, kept in `.cache/web/`), so the first visit shows a warning; choose *Advanced → Proceed*.

---

## Slides (judge deck)

```bash
python tasks.py slides                              # from the latest demo + benchmark outputs
python tasks.py slides --results outputs/pi_run     # hackathon day: rebuild with the real Pi results
```
This writes `slides/dry_bin_guard.pptx`, `slides/dry_bin_guard.pdf` (needs LibreOffice) and
`slides/SPEAKER_SCRIPT.md`:
- **8 main slides** for the 2-minute talk, plus backup slides for Q&A.
- **Word-for-word speaker notes**, saying which teammate speaks when.
- **Every number** is read from the results/benchmark files and verified on the slides. They're listed
  with their source in `slides/deck_numbers.json`.
- **Without `--results`**, the live-results slide is labelled "Laptop/CI results — Pi results added on the day".
- **Team, member and college names** come from `slides/team.json`.

**Keep `slides/dry_bin_guard.pdf` on a pen drive** in case the venue PC has no PowerPoint.

PDF needs LibreOffice:
- macOS: `brew install --cask libreoffice`
- Windows: `winget install TheDocumentFoundation.LibreOffice`
- Linux/Pi: `sudo apt install libreoffice-impress`

Without it you still get the `.pptx`.

---

## Reading the results

`outputs/<run>/results.md` contains:
- **Summary**:
  - **forced-decision accuracy** (the primary number)
  - the low-confidence flag rate and accuracy on the confident images
  - accuracy if flagged images were sent to REVIEW
  - the top-1 baseline
- **Model and performance**: size, median/p95 latency (summed over all models of the mode), and peak memory.
- **Per-image table** with a ⚠️ in the low-confidence column.
- **Mode comparison table**.
- **Sample outputs**: a clear success, a failure if there is one, and a low-confidence case.

**Confidence** is the winning category's summed probability. **Low confidence** means confidence < τ_conf
(0.35) or a margin to the runner-up < τ_margin (0.10). **Unmapped mass** (ImageNet modes only) is
probability on classes in no category.

---

## Adding a new taxonomy (for whatever labels the organisers give)

A taxonomy is one JSON file. It lists the ImageNet classes per category (for `recommended` and `fast`)
and the CLIP concept prompts per category (for `accurate`). You never change code.

Built-in choices include `taxonomies/wet_dry.json`, `taxonomies/recyclable.json`, and
`taxonomies/biodegradable.json`. The last uses food, garden waste, and ordinary
paper for Biodegradable; plastic, glass, metal, mixed packaging, sanitary waste,
ceramics, electronics, and hazardous items for Non-Biodegradable. Coated paper,
textiles, and mixed materials need the organisers' specific rule. The web app
lists this taxonomy automatically. On the Raspberry Pi 5, MobileCLIP2-S0 FP32
classified 71/75 held-out TrashNet photos correctly (94.7%): 15/15 cardboard,
15/15 glass, 15/15 metal, 11/15 paper, and 15/15 plastic. It classified 11/13
cluttered TACO photos correctly (84.6%); in the two misses, background leaves
dominated the small target item. These tests do not include food or garden waste
or the organisers' supplied images. Test those before claiming accuracy for the
hackathon task. The category confidence is a relative prompt score, not a
calibrated probability of correctness.

`taxonomies/india_four_stream.json` is an **experimental** Wet/Dry/Sanitary/Special Care
configuration. Its available diagnostic covered Dry images only; it has no measured accuracy for
the other three streams. See [four-stream feasibility](docs/FOUR_STREAM_FEASIBILITY.md) before
using it for any sorting decision.

**1. Generate one from the label names** (works offline on the Pi too):
```bash
.venv/bin/python scripts/new_taxonomy.py --labels "Organic" "Inorganic" --out taxonomies/day.json
```
It guesses material groups from the names (food, garden, plastic, paper, glass, metal, multilayer,
sanitary, …; see `taxonomies/groups.json`), prints what it chose, and writes:
- `taxonomies/day.json`, with ImageNet keywords **and** CLIP prompts
- `taxonomies/clip/day__mobileclip2_s0.npz`, the CLIP text embeddings. On a laptop with
  `requirements-clip.txt` installed they're computed fresh, including the label names. On the Pi they come
  from the precomputed **concept bank**.

If it guesses wrong, assign groups yourself:
```bash
.venv/bin/python scripts/new_taxonomy.py --labels Organic Plastic Paper Other \
    --assign "Organic=food,garden" --assign "Plastic=plastic" --assign "Paper=paper,soiled_paper" \
    --assign "Other=glass,metal,multilayer,sanitary,textile" --out taxonomies/day.json
```

**2. Fine-tune by hand (optional).**
- ImageNet keywords: find names with `scripts/search_labels.py bottle can paper`.
- CLIP prompts: edit `"clip": {"concepts": ...}`, then run
  `python scripts/refresh_taxonomy.py taxonomies/day.json`. Works offline (Pi) for phrases moved between
  categories or taken from the built-in list (`--bank`); brand-new wording needs a laptop with
  `requirements-clip.txt`.

**Report an item missing from the descriptions.** In the web app, capture a photo, select
**Item missing? Report it**, enter an object name, and choose its correct bin. The photo and
correct bin are saved under `feedback/<taxonomy>/`; the name goes into `proposals.json` as
**pending**. The chosen bin can be used by **Teach** as an example immediately, but the new
object description does **not** change the taxonomy until a person reviews it:

```bash
python scripts/review_new_items.py list wet_dry
python scripts/review_new_items.py approve wet_dry PHOTO_KEY --phrase "a toothpaste tube"
# or: python scripts/review_new_items.py reject wet_dry PHOTO_KEY
```

On the Pi, list reports with `.venv/bin/python scripts/review_new_items.py list wet_dry`.
If a proposed phrase is in the offline concept bank, approve it there. For a new phrase,
copy the Pi's reports to the Mac before review (from the Mac checkout):

```bash
rsync -av sanjay@namma-ai-pi.local:/home/sanjay/binguard/feedback/ feedback/
python scripts/review_new_items.py list wet_dry
```

Use the Pi's IP in place of `namma-ai-pi.local` if name resolution fails. Inspect the saved
photo before approval. Approval updates the taxonomy JSON and the
`mobileclip2_s0` CLIP text vectors together. A phrase in the offline concept bank works on
the Pi; a genuinely new phrase needs `requirements-clip.txt` on the Mac. If its vector cannot
be made, approval fails and the proposal remains pending. Restart the web app and redeploy
the updated JSON and `.npz` to use the new description on the Pi. `pi/deploy_from_mac.sh`
preserves the Pi's `feedback/` directory, so its captured photos and pending reports remain
there. Other CLIP model variants
need their own text vectors refreshed separately. This is human-reviewed vocabulary growth,
not model weight training. A CLIP category score alone cannot reliably tell whether an object
was absent from the vocabulary, so users can explicitly report an unknown item.

**3. Run with it:** `--taxonomy taxonomies/day.json`. The label names must match the CSV. Case, spaces
and hyphens are ignored.

The loader fails loudly on typos (with a "Did you mean…?" suggestion), on a class listed in two
categories, and on missing CLIP embeddings.

---

## Few-shot CLIP: teach it with example photos (no training)

`accurate_fewshot` runs the same CLIP model as `accurate`, and also compares each photo with labelled example
photos stored as embeddings in `taxonomies/clip/<taxonomy>__mobileclip2_s0__fewshot.npz`. On the honest TEST split it
lifts the mean from 92.0% to **94.5%** (Recyclable 87.0% → 90.0%) at the same speed. Settings were chosen by
leave-one-out on TUNE ([TUNING.md §9](benchmarks/TUNING.md)).

The committed example sets come from the benchmark TUNE images (public datasets, not Indian household waste). For the
day, build them from photos like the organisers' (a few dozen per label; works on the Pi too):
```bash
.venv/bin/python scripts/clip_fewshot.py build --images ~/examples --labels ~/examples/labels.csv \
    --taxonomy taxonomies/day.json
.venv/bin/python tasks.py triage --mode accurate_fewshot accurate ... 
```
Never use the images you are scored on as examples.

---

## Changing parameters (judges' requests)

Every behaviour is a plain-text setting: which items count as which category, how careful the
"unsure" flag is, which model runs, how much the example photos count. **[docs/PARAMETERS.md](docs/PARAMETERS.md)**
explains each one with the exact file, field, command, time needed and whether it works offline, plus
measured effects and a rehearsal checklist.

---

## Repository layout

```
modes/                  recommended.json, accurate.json, fast.json  (which models + how they combine)
models/                 committed .pte files + sidecar .json (preprocessing, source) + delegation reports
web/                    live web app page (index.html, app.js, style.css); server: scripts/web_app.py
src/drybin/             preprocess.py (shared + TTA views), mapper.py, pipeline.py (modes, ensembles, CLIP), telemetry.py
scripts/run_triage.py   runner (laptop + Pi): predictions.csv + benchmark.json
scripts/report.py       results.md + annotated images
scripts/export.py       torchvision -> torch.export -> PT2E INT8 -> XNNPACK -> .pte
scripts/export_clip.py  MobileCLIP image encoder -> .pte;  scripts/clip_text.py: text embeddings
scripts/new_taxonomy.py, search_labels.py   taxonomies for any label set
scripts/download_benchmark.py, benchmark.py, tune.py, leaderboard.py   honest benchmark
benchmarks/             splits (committed), results, LEADERBOARD.md, TUNING.md, SOURCES.md (data not committed)
taxonomies/             wet_dry.json, recyclable.json, groups.json, clip/*.npz
cpp/                    minimal C++ runner against the prebuilt ExecuTorch runtime in the wheel
samples/, calib/        26 CC-licensed demo images; 95 calibration-only images
pi/, docker/            Pi installer (online/offline), linux/arm64 smoke test
docs/                   runbook, cheatsheet, how-it-works, pitch, team roles, measured results
```

Models not committed (over 100 MB, or not recommended) can be re-created with `scripts/export.py` /
`scripts/export_clip.py`: ResNet-50 FP32, ResNet-18 FP32, MobileCLIP-S1/S2, and the collapsed INT8
exports.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No matching distribution found for executorch` | You need 64-bit Python 3.11–3.13. Run `python tasks.py doctor`. On the Pi, `uname -m` must print `aarch64`. |
| `python` not found (Windows) | `winget install -e --id Python.Python.3.12`, then open a **new** terminal. |
| `run.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or run `python tasks.py setup`. |
| Several GB of `nvidia-*` packages on Linux or the Pi | PyPI's Linux torch wheels are CUDA builds. `tasks.py` and `requirements-pi.txt` use the PyTorch CPU index. |
| `Labels [...] are not in taxonomy` | Your CSV labels don't match the taxonomy. Make one with `scripts/new_taxonomy.py`. |
| `WARNING: skipping mode 'accurate': no CLIP text embeddings` | The taxonomy has no `.npz`. Create it with `scripts/new_taxonomy.py`, or with `scripts/clip_text.py` on a laptop. The other modes still run. |
| `unknown ImageNet class 'xyz'` | A typo in the taxonomy. Use the suggested name or `scripts/search_labels.py`. |
| Many low-confidence flags in ImageNet modes | The objects aren't well covered by ImageNet. Try `--mode accurate` (CLIP), or add classes from the `top3` column. |
| Pi has no internet | `bash scripts/download_wheels.sh` on a laptop, copy the repo including `wheels/`, then `bash pi/setup_pi.sh --offline`. |
| Latency jumps around on the Pi | Performance governor (see HACKATHON_DAY), heatsink or fan; report the **median**. |

**Known limitations.**
- **Some INT8 exports collapse.** MobileNetV3-Small, EfficientNet-B0 and MobileCLIP2-S0 all collapse
  under PT2E INT8: their predictions stop matching FP32. Those INT8 files are discarded; FP32 is used
  where it fits.
- **The datasets aren't Indian household waste.** Accuracy on the organisers' images will differ.
- **No multi-object detection.** The optional YOLO detector was not built (time). See HOW_IT_WORKS.

---

## Licence

Code: MIT ([LICENSE](LICENSE)). Images in `samples/` and `calib/` keep their own Creative Commons /
public-domain licences ([`samples/SOURCES.md`](samples/SOURCES.md)). Benchmark data is downloaded, not
redistributed ([`benchmarks/SOURCES.md`](benchmarks/SOURCES.md)). Weights:
- torchvision (BSD-3-Clause)
- Arm-optimised ResNets from huggingface.co/Arm (Apache-2.0)
- **MobileCLIP2-S0** (`timm/MobileCLIP2-S0-OpenCLIP`): Apple **AMLR licence**, i.e. research and
  non-commercial use only. That's fine for this hackathon prototype; a commercial product would need
  the `recommended` (torchvision, BSD) or `fast` mode, or another CLIP checkpoint.
