# How it works (plain English)

Read this once and every teammate can answer the judges' technical questions.

## The big picture

```
LAPTOP (once, ahead of time)                          RASPBERRY PI (offline, on the day)
torchvision MobileNetV2 (pretrained)                  organiser image
   │ torch.export   -> a clean graph of the model        │ preprocess (resize 256, crop 224, normalise)
   │ PT2E INT8      -> weights/activations to 8-bit       │ ExecuTorch runtime + XNNPACK (Arm NEON)
   │ XNNPACK lower  -> mark ops for the fast CPU library  │ 1000 ImageNet probabilities
   ▼ to_executorch  -> mobilenet_v2_int8.pte  ─────────►  │ Ontology mapper (taxonomy JSON)
                       (3.76 MB file, the only thing     ▼
                        that crosses to the Pi)          best category + low-confidence flag
```

## What is ExecuTorch?

PyTorch is great for research, but it's big. ExecuTorch is PyTorch's **runtime for phones, embedded
boards and edge devices**. You convert ("export") a model on a powerful machine into one compact file.
A small C++ runtime then executes that file on the device, with no Python model code and no internet.

We use ExecuTorch's **Python bindings** on the Pi (`from executorch.runtime import Runtime`) because it's
easiest. The same `.pte` file would also run from a pure C++ program.

## What is a `.pte` file?

"PyTorch ExecuTorch" program. It's a single file (FlatBuffer format) containing:
- the model's computation graph, already simplified,
- the weights (FP32, or INT8 in the quantised file),
- pre-compiled **delegate blobs**: the parts handed to XNNPACK.

It's like a compiled `.exe` for neural networks: you don't need the training code, torchvision or the
`.pth` weights to run it.

## What is XNNPACK?

A highly optimised library of neural-network operators (convolution, matrix multiply, add, pooling …)
for CPUs. On the Pi's Arm Cortex-A76 cores it uses **NEON SIMD instructions**, which process 16 bytes at
once. "Lowering to XNNPACK" means ExecuTorch hands those operators to XNNPACK instead of running its
slow generic kernels.

**Delegation %** = how many operators ended up inside XNNPACK. For MobileNetV2 it's **99.5–99.7%**. The
only op left outside is a trivial `getitem` that unpacks the output. See `models/*_delegation.txt`.

## What is INT8 quantisation?

Normal models store every weight as a 32-bit float. **INT8** stores them as 8-bit integers plus a scale
factor:

`real_value ≈ scale × (int8_value − zero_point)`

- **4× smaller** file (MobileNetV2: 13.99 MB → 3.76 MB).
- **Faster**: integer maths and less memory traffic. On Arm, XNNPACK has special INT8 kernels.
- **Small accuracy cost:** rounding loses a little precision.

We use **PT2E static quantisation** (PyTorch 2 Export) with `XNNPACKQuantizer`:
- **Per-channel** symmetric weights: each convolution filter gets its own scale, which keeps accuracy higher.
- **Calibration:** we run 95 *non-test* images through the model, so it can measure the typical range of
  every activation and choose the scales. **We never calibrate on test images**, because that would be cheating.

*Why did MobileNetV3-Small INT8 fail?* Its INT8 output had no relation to FP32 (0/40 top-1 agreement),
already before XNNPACK lowering, so the problem is in the quantisation step. We kept the file and the
numbers as evidence, and used MobileNetV2, as the proposal's risk plan said to.

## What is the Confidence-Weighted Ontology Mapper?

ImageNet has 1000 classes like "banana", "water bottle" or "carton", but no "Wet" or "Dry". The mapper:

1. **Softmax:** turns the model's 1000 raw scores into probabilities that add up to 1.
2. **Top-k:** keeps the k most likely classes. The `fast` mode keeps 5, as in the original proposal. The
   `recommended` mode keeps all 1000, which the honest benchmark showed is clearly better on real waste
   photos.
3. **Sum per category:** for each category, adds the probabilities of the kept classes listed for it in
   the taxonomy JSON. For example, Wet = P(orange) + P(lemon) + P(banana) …
4. **Pick the biggest sum.**
5. **Flag low confidence:** if the best sum is below `tau_conf` (0.35), or beats the runner-up by less
   than `tau_margin` (0.10), the answer is kept but `low_confidence = 1` (an amber frame on the image).
   With `--abstain`, the answer becomes **REVIEW** instead (the original behaviour).
6. **Unmapped mass:** probability on classes that are in no category. A high value means "this object
   isn't in our taxonomy".

**Why not just take the top-1 class?** ImageNet spreads probability across look-alike classes. A pile of
peels might be 0.18 cauliflower + 0.14 broccoli + 0.07 zucchini. The top-1 class only has 0.18, but the
sum gives Wet = 0.51, which is a confident and correct answer. In our sample run:
- **top-1 lookup:** 21/26
- **summing, always answering:** 26/26
- **summing with REVIEW:** 20/26 accepted, all correct, and 6 REVIEW

**Why a flag instead of REVIEW?** The hackathon asks for a predicted category for every image. With
REVIEW, an unsure image counts as wrong even when the best guess was right. A flag gives both: an
answer for the results table, and a "please double-check" signal for a real bin. Here a wrong "Dry"
means contaminating a bale of recyclables. We report both numbers: forced-decision accuracy, and
accuracy on the confident images.

**Why a JSON taxonomy?** The organisers' categories are unknown until the day. Changing the JSON changes
the categories, with no retraining and no code changes. Keywords are checked against the real ImageNet
names at load time, so a typo crashes immediately with a suggestion instead of silently doing nothing.

## Honest benchmark: why our first numbers were too optimistic

The 26 sample photos were also the photos we looked at while improving the taxonomy, so a high score on
them proves little. We built a fairer test from two public datasets:
- **RealWaste:** real landfill conveyor photos.
- **TrashNet:** studio photos of single items.

The images are split, once and with a fixed seed, into:
- **TUNE (300 + 300 images):** we may look at these while choosing taxonomy edits, prompts, weights
  and settings.
- **TEST (300 + 300 images):** only run after everything is frozen, and only reported.

It's like studying with practice papers (TUNE) and then sitting an exam you've never seen (TEST). On
TEST, the original pipeline scored 85.7% Wet/Dry but only 59.7% Recyclable. Our best mode scores 97.0%
and 87.0%. The TUNE and TEST scores agree within a few points for every configuration, which shows we
didn't overfit. See `benchmarks/LEADERBOARD.md`.

## Zero-shot CLIP (the `accurate` mode)

**CLIP** was pretrained by Apple on billions of image–caption pairs. It has two halves:
- an **image encoder**, which turns a photo into a list of 512 numbers (an "embedding")
- a **text encoder**, which turns a sentence into 512 numbers in the same space

Matching pictures and sentences end up close together. "Zero-shot" means we never show it a single
labelled waste photo. We only write sentences:

1. **On the laptop, once:** for each category, we write short concepts, for example Wet = "food scraps",
   "fruit peels", "garden waste" …, and Dry = "a plastic bottle", "a flattened cardboard box" …. Each
   concept goes into a few templates ("a photo of {} in the trash", …), and the text encoder turns them
   into numbers. These are saved in a small `.npz` file (about 100 KB) in `taxonomies/clip/`.
2. **On the Pi, per image:** only the **image encoder** runs (`mobileclip2_s0_fp32.pte`, 45 MB). We
   measure how close the photo's embedding is to every concept (a dot product), turn that into
   probabilities, and sum per category. It's the same idea as the mapper, but with concepts we write
   ourselves instead of ImageNet's 1000 fixed classes.

**Why it's better:** ImageNet has no "crumpled plastic wrapper" or "food scraps" class, so the mapper
has to guess from look-alikes (a banana peel can look like a snake). CLIP understands free text, so we
describe exactly the waste we care about.

**Is this training?** The zero-shot `accurate` mode does not change model weights. Writing prompts is
like writing the taxonomy JSON. The optional `accurate_trained` mode fits a small classifier on frozen
MobileCLIP image features in `scripts/clip_head.py`; it does not fine-tune MobileCLIP. Prompt choices
were made on the TUNE split, as documented in `benchmarks/TUNING.md`.

**New labels on the day:** `scripts/new_taxonomy.py` writes the prompts and the `.npz` automatically.
- **On a laptop** with `requirements-clip.txt`, it runs the text encoder fresh.
- **On the Pi**, where there's no text encoder, it looks the concepts up in a precomputed **concept
  bank** (`taxonomies/clip/concept_bank__mobileclip2_s0.npz`).

**A newly reported object:** In the web app, a person can name an item and choose its correct bin.
The photo is saved for the optional few-shot **Teach** action; the name is only a pending taxonomy
proposal. A reviewer checks the photo and approves a description with `scripts/review_new_items.py`.
Approval appends that description and its 512-number **text embedding** to the MobileCLIP2-S0
taxonomy `.npz`. The embedding comes from the offline concept bank, or from the text encoder on a
laptop with `open_clip`. If neither can provide it, approval fails. Restart the app to load the
updated vectors. The image encoder weights do not change, and this does not prove accuracy on the
new object. A high score among existing descriptions is not a reliable unknown-object detector.

**Why FP32 and not INT8?** CLIP's INT8 version collapsed (cosine similarity 0.04 with FP32), so we use
FP32. That's why it's 45 MB and about 4× slower than ResNet-50 INT8.

## Ensembles and test-time augmentation (measured, not recommended)

- **Ensemble:** run 2–3 models and average their answers. For ImageNet models we average the softmax
  probabilities before the mapper; CLIP and ImageNet branches are combined at the category level.
  Weights were chosen on TUNE. Gain: under 1 point, for 2–3× the time.
- **Test-time augmentation (TTA):** also classify the mirrored image (flip) or 5 crops, and average.
  Gain: within ±1 point, for 2–7× the time.

Both are supported in the mode files (`"views": ["orig", "flip"]`, several `branches`), but the
leaderboard shows they aren't worth the cost here.

## Not built: a multi-object detector (YOLO)

The brief marked a YOLO11n detector, with worst-case voting for photos showing several items, as optional.
We skipped it, for three reasons:
- Both benchmark datasets show one item, or one pile, per photo.
- COCO's 80 detector classes contain almost no waste materials.
- Time went into the honest benchmark and CLIP instead.

If the organisers' images turn out to be cluttered multi-item photos, the CLIP mode still gives a
whole-image answer, and the low-confidence flag marks mixed scenes.

## Arm-verified models

Arm publishes ready-made INT8 `.pte` files on Hugging Face, tested on a real Raspberry Pi 5. Their
ResNet-50 takes 20.6 ms there. We include ResNet-18 and ResNet-50 as `arm_resnet*_int8.pte` and
benchmark them like our own exports; they score the same as ours, within noise. Their Pi 5 number is
the best evidence we have of real Pi speed: the same file takes 25.9 ms on our CI ARM64 runner.

## The C++ runner (memory without Python)

The Python runner peaks at about 290 MB, because importing PyTorch alone takes about 230 MB.
`cpp/drybin_runner` is a 100-line C++ program. It links the ExecuTorch runtime that ships in the pip
wheel, so no build from source is needed, and it runs the same `.pte`. On CI ARM64 its peak memory is
14.5 MB (MobileNetV2 INT8), 57 MB (ResNet-50 INT8) and 70 MB (CLIP), with the same speed and outputs.
That's the honest "deployment" footprint.

## Preprocessing (must be identical everywhere)

`src/drybin/preprocess.py`:
1. Rotate according to the photo's EXIF tag (phone pictures).
2. Resize so the shorter side is 256 px.
3. Take the 224×224 centre crop.
4. Scale pixels to 0–1, subtract the ImageNet mean `(0.485, 0.456, 0.406)` and divide by the std
   `(0.229, 0.224, 0.225)`.
5. Reshape to `1×3×224×224` float32.

This is exactly what the model saw during its original ImageNet training. Other models use their own
documented values, stored in each model's sidecar `.json`: ResNet-50 V2 resizes to 232, and CLIP uses a
256×256 crop with no mean/std normalisation. A test checks it matches
torchvision to within 0.00001. The same file is used for calibration, laptop runs and Pi runs.

## How we measure

- **Latency:** time of `method.execute()` only, with `time.perf_counter()`, after 5 warm-up runs (the first
  runs are slower). We report the **median** (typical) and **p95** (slow case).
- **End-to-end:** preprocessing + inference + mapping, per image, reported separately.
- **Memory:** peak RSS (`VmHWM` in `/proc/self/status` on Linux/Pi) of the whole Python process. Most of
  it is Python + PyTorch libraries, not the model. The report shows RSS before and after importing torch
  and loading the model, so you can see the split.
- **Size:** bytes of the `.pte` file.

## Glossary

| Term | Meaning |
|---|---|
| Pretrained | Base model weights learned by their original authors (torchvision or Apple); the optional trained mode fits a separate small classifier. |
| ImageNet-1k | A dataset with 1000 everyday object classes |
| MobileNetV2 | A small CNN designed for phones (3.5M parameters) |
| torch.export | Captures the model as a static graph |
| Edge | Running on the device itself, not in the cloud |
| aarch64 | 64-bit Arm. The Pi 5 with 64-bit Raspberry Pi OS. |
| Softmax | Turns scores into probabilities that sum to 1 |
| Low-confidence flag | The answer is given but marked "please double-check" |
| Abstain / REVIEW | (with `--abstain`) the system refuses to guess when unsure |
| Zero-shot | Classifying into categories the model was never trained on, using text descriptions |
| Embedding | A list of numbers that describes an image or sentence; similar things are close together |
| TUNE / TEST split | Practice images for decisions / exam images for reporting only |
