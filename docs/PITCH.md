# 2-minute pitch

Fill in the `[blanks]` from `outputs/day/results.md` after the run on the Pi. Numbers in *(italics)* are
our measured benchmark numbers (laptop and CI, see [LEADERBOARD](../benchmarks/LEADERBOARD.md)). **Never
present laptop numbers as Pi numbers.**

---

**1. Hook (15 s)**
> "One banana peel in a dry bin can spoil a whole bale of recyclables. And then someone sorts that by hand."

**2. Problem (20 s)**
> "Segregation fails at the source. The places where it matters, like basement MRFs, hostel messes and
> apartment collection points, usually have no Wi-Fi, so cloud AI isn't an option. And nobody wants photos
> of their rubbish uploaded."

**3. Solution (30 s)**
> "Dry-Bin Guard runs pretrained models through ExecuTorch with the XNNPACK backend on this Raspberry Pi.
> It's fully offline. The live zero-shot mode uses pretrained weights without training the base model.
> We tried two ideas. One: an ImageNet classifier, quantised to
> 8-bit, plus our Confidence-Weighted Ontology Mapper, which adds up the probabilities of every object that
> belongs to *your* category. Two: zero-shot CLIP, which compares the photo with short descriptions we
> wrote, like 'food scraps' or 'a flattened cardboard box'. Every image gets an answer, and unsure ones are
> flagged for a human. New categories? One command makes a new JSON file and text embeddings, with no new
> model."

**4. Proof (35 s)** *(run it live: `tasks.py triage …`, then show results.md and two images)*
> "We didn't just test on our own photos. We built an honest benchmark: 600 held-out photos from two public
> waste datasets, never used for any decision. There, the original pipeline got 73% on average. Our CLIP
> mode gets 97% Wet/Dry and 87% Recyclable. On your [N] images, [mode] got **[X] / [N] correct, that's
> [accuracy]%**, with [F] flagged as low confidence. Each image takes **[median] ms** on this Pi, the
> model is **[size] MB**, and a plain C++ runner needs only **[C++ RSS] MB** of RAM. Here's a success:
> [image]. And here's a flagged one: the model wasn't sure, so it asked a human."

*(Rehearsal numbers:*
- *`accurate` (CLIP): TEST 97.0% / 87.0%, about 17 ms on the laptop, 95 ms on CI ARM64, 45.5 MB.*
- *`recommended` (ResNet-50 INT8): 91.3% / 76.3%, 4.9 ms on the laptop, 26 ms on CI ARM64, 25.9 MB.*
- *C++ runner RSS: 57 MB (ResNet-50), 70 MB (CLIP), 14.5 MB (MobileNetV2).)*

**5. Impact and next step (20 s)**
> "This helps sanitation workers, who sort less contaminated waste by hand; MRF operators, who get
> cleaner, higher-value bales; and hostel and apartment managers, who can see where segregation fails.
> A Pi costs less than a year of cloud fees, and no photo ever leaves the building. Next would be a camera
> trigger above the bin and per-bin contamination logs."

---

## Fill-in sheet

| Blank | Where to find it | Value |
|---|---|---|
| mode used | HACKATHON_DAY step 4b | |
| N, X, accuracy | results.md → Summary (forced-decision accuracy) | |
| F (flagged), accuracy on confident | results.md → Summary | |
| median latency, size | results.md → Model and performance | |
| peak RSS (Python) / C++ RSS | results.md / `outputs/cpp_runner.json` | |
| Pi model / RAM / OS | first line of results.md | |
| success image / flagged image | results.md → Sample outputs | |

---

## Likely judge questions

**Is this training?**
The live `accurate` mode does not train MobileCLIP2: it uses Apple's published weights, our taxonomy
JSON, and prepared text embeddings. The optional `accurate_trained` mode trains a small logistic-regression
classifier on frozen MobileCLIP image features; `scripts/clip_head.py` is its training file. Neither mode
fine-tunes MobileCLIP2's image encoder. Our public benchmark has separate TUNE and TEST splits; only
the latter supplies the reported test accuracy.

**Why CLIP?**
On real waste photos, ImageNet's 1000 classes often don't contain the object. There's no "crumpled
wrapper" or "food scraps" class, so the mapper guesses from look-alikes. CLIP understands free text, so we
can describe the waste directly. On our held-out TEST set it was +5.7 points on Wet/Dry and +10.7 points
on Recyclable over our recommended ResNet-50 INT8 mode. The best ImageNet model of any size was still
about 5 and 10 points behind. And for organiser labels we've never seen, it adapts through
sentences, without retraining.

**Why use CLIP on the Pi when the planning estimate exceeded the budget?**
The planning rule estimated Pi latency at 5× CI ARM64, or about 470 ms for CLIP. We then measured
MobileCLIP2-S0 on the actual Pi 5 at about 95 ms of model inference per photo, below the 150 ms target.
Use that real measurement when explaining the choice; the default mode remains conservative for an
unmeasured device.

**Why not an ensemble or test-time augmentation?**
We measured both. Ensembles of CLIP and ResNets gained under 1 point for 2–3× the time; flipping or
cropping the image gained within ±1 point for 2–7× the time. On 300 test images, ±3 points is noise. It
wasn't worth it, and the numbers are in `benchmarks/TUNING.md`.

**Isn't the mapper just a lookup table?**
It's probability aggregation. On the benchmark, summing over all mapped classes beat the top-1 lookup by
a wide margin (ResNet-50 INT8: 83.8% vs about 38% mean). The flag adds a "please check" signal.

**How did you choose thresholds, prompts and weights?**
On the TUNE split only, never on TEST and never on your images. TUNE and TEST scores agree within a few
points, which shows we didn't overfit.

**What does INT8 cost you?**
ResNet-50: about 4× smaller (102 → 26 MB), about 1.5× faster on the laptop, and the same benchmark
accuracy within noise (83.8% vs 84.3% mean).
But INT8 *broke* MobileNetV3, EfficientNet-B0 and CLIP (their outputs stopped matching FP32), so we check
agreement on every model and discard collapsed ones.

**What fails?**
- Recyclable vs Non-Recyclable is harder than Wet/Dry: dirty cardboard and printed packaging look like
  chip packets.
- Things ImageNet doesn't know get flagged.
- Show a red or amber image and its top-3.

**How much of the graph runs on XNNPACK?**
- ResNet-50 INT8: 99.7% of operators.
- MobileNetV2 INT8: 99.7%.
- CLIP FP32: 86%. The rest are small reshapes.

**Why is Python memory about 290 MB?**
The Python runner imports PyTorch and other libraries, so process RAM exceeds the 45.5 MB model file.
The optional C++ runner uses ExecuTorch without PyTorch; separate CI ARM64 model-process measurements
were 57 MB for ResNet-50 INT8 and 14.5 MB for MobileNetV2 INT8. Do not quote them as Pi web-app RAM.

**Did you calibrate on the test images?**
No. INT8 calibration used 95 separate Creative Commons images (`calib/`), and the benchmark TEST images
were never used for anything but reporting.

**Does it really run offline?**
Yes. After install, unplug the network and run `tasks.py triage`. Weights are inside the `.pte`, and the
CLIP text embeddings are a local `.npz`.
