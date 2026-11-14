# Tuning log (TUNE split only)

Every decision below was made on the **TUNE** split, using `scripts/tune.py`, `scripts/benchmark.py
--split tune`, or eyeballing TUNE errors. TEST was run once per frozen configuration, for the
[leaderboard](LEADERBOARD.md). No weights were trained or fine-tuned anywhere.

## 1. Baseline (original pipeline, `fast` mode)
MobileNetV2 INT8 with the top-5 mapper scored 89.0% Wet/Dry and 58.0% Recyclable on TUNE. Most real
landfill photos had no top-5 class in the taxonomy (flag rate 72–74%). The forced decision then fell back
to the first label, which made "Wet" look better than it is.

## 2. Mapper top-k (forced decision)
Sweep over k ∈ {1, 3, 5, 10, 20, 50, 100, 1000}. A larger k always helped forced decisions. ResNet-50
INT8 on Recyclable went from 55.7% at k=5 to 73.3% at k=1000. **Chosen: k = 1000** (sum over every mapped
class) for the new ImageNet modes. The `fast` mode keeps k = 5, so the original behaviour is unchanged.

## 3. INT8 vs FP32 agreement (top-1 on TUNE images)
| Model | Agreement | Decision |
|---|---|---|
| ResNet-18 | 91.7% / 89.3% | keep |
| ResNet-50 V2 | 85.3% / 86.3% | keep |
| MobileNetV2 | 69.7% / 68.0% | keep: committed baseline, same accuracy as FP32 |
| EfficientNet-B0 | 26.3% / 25.0% | **collapsed: INT8 discarded**, FP32 benchmarked |
| MobileCLIP2-S0 (embedding cosine) | 0.04 | **collapsed: INT8 discarded**, FP32 used |
| MobileNetV3-Small (earlier) | 0/40 | collapsed |
| Arm ResNet-18 vs torchvision ResNet-18 FP32 | 91.0% / 88.7% | keep ("Arm-verified") |
| Arm ResNet-50 vs torchvision ResNet-50 V2 FP32 | 45.7% / 38.0% | different base weights (microsoft/resnet-50), so not comparable; Arm reports 79.26% ImageNet top-1 |

## 4. CLIP prompts (MobileCLIP2-S0)
- **Initial concept lists**, written from material knowledge before seeing any results: 98.3% Wet/Dry,
  82.0% Recyclable.
- **Error analysis on TUNE:** RealWaste cardboard, paper and plastic were often won by "a chip packet" or
  "a candy wrapper".
- **Iteration 2:** added 18 recyclable concepts (cardboard variants, office paper, cartons, trays, …).
  Recyclable stayed at 82.0%, but the classes became balanced (81/83).
- **Iteration 3:** removed the "lid" concepts I had just added, which stole mixed-trash images, and kept
  the original wrapper prompts. **85.0%. Frozen** after 3 iterations, to avoid overfitting 300 images.
- **Wet/Dry prompts were never changed.**
- **The same final prompts are used for MobileCLIP-S1 and S2.** Their embeddings were regenerated so the
  comparison is fair.

## 5. Test-time augmentation
| Model | orig | +flip | 5-crop | all 7 views |
|---|---|---|---|---|
| CLIP S0, Wet/Dry | 98.3 | 98.3 | 98.3 | 98.3 |
| CLIP S0, Recyclable | 85.0 | 84.3 | 85.7 | 85.3 |
| ResNet-50 INT8, Wet/Dry | 90.3 | 91.0 | 90.0 | 91.0 |
| ResNet-50 INT8, Recyclable | 71.3 | 72.0 | 69.7 | 70.0 |

Gains are within ±1 point for 2–7× the compute. **TTA is not recommended.** One TTA config (CLIP +
flip) is on the leaderboard to show the tradeoff.

## 6. Ensembles (grid over branch weights 0–1, best mean over both label sets)
| Ensemble | Best weights | TUNE mean | vs best single member |
|---|---|---|---|
| CLIP S0 + ResNet-50 INT8 + ResNet-18 INT8 | 1.0 / 0.25 / 0.75 | 92.3% | +0.6 vs CLIP alone |
| CLIP S0 + ResNet-50 INT8 | 0.75 / 1.0 | 92.0% | +0.3 |
| CLIP S0 + MobileNetV2 INT8 | 1.0 / 0.0 | 91.7% | ±0 (weight 0) |
| ResNet-50 + ResNet-18 + MobileNetV2 INT8 | 1.0 / 0.25 / 0.0 | 82.7% | +0.2 vs ResNet-50 |

Ensembles add under 1 point for 2–3× the cost. Two are on the leaderboard for completeness.

## 7. Thresholds
τ_conf = 0.35 and τ_margin = 0.10 (the proposal defaults) are unchanged. They now only set the
`low_confidence` flag. The answer is always the best category.

## 8. Model choice rule (fixed before running TEST)
Highest mean TEST forced-decision accuracy over both label sets, among configurations whose estimated
Pi 5 median is ≤ 150 ms (5 × the CI ARM64 median) and whose peak RSS is ≤ 600 MB. See the leaderboard
for the outcome and the Arm-anchored second estimate.

## 9. Few-shot CLIP (`accurate_fewshot`)
Same MobileCLIP2-S0 model, plus a training-free vote from labelled example photos
(`scripts/clip_fewshot.py`). Each example is one stored CLIP image embedding; it votes for its label with
weight exp(-beta · (1 − cosine)), only the k nearest vote, and the vote is mixed with the zero-shot text
score: (1 − alpha) · text + alpha · vote. No weights change.

- **Examples:** the 300 TUNE images of each label set (150 per label). TEST images are never examples.
- **Settings:** grid over alpha ∈ {0.1 … 1.0}, beta ∈ {1 … 200}, k ∈ {all, 1, 5, 10, 20, 50}, scored by
  **leave-one-out on TUNE** (each image is removed from its own vote). Zero-shot reproduces §4 exactly
  (98.3% / 85.0%).
- **Best (frozen): alpha 0.5, beta 50, k 10:** TUNE leave-one-out 100.0% Wet/Dry, 93.0% Recyclable
  (mean 96.5%). The top 15 settings are all within 0.3 points, so the choice is not fragile.
- **TEST, run once:** 99.0% Wet/Dry, 90.0% Recyclable, **mean 94.5%** vs 92.0% zero-shot. Paired against
  zero-shot on the same images: 22 errors fixed, 7 new errors (exact McNemar p ≈ 0.15 Wet/Dry, 0.05
  Recyclable).
- **Caveat:** the examples come from the same two public datasets as TEST, so this measures in-domain
  gain. On the organisers' photos the gain depends on how similar the examples are; rebuild them from
  photos like the day's (`clip_fewshot.py build --images DIR --labels CSV --taxonomy ...`).

## 10. Trained classifier on CLIP features (`accurate_trained`)
The model decides instead of a rules file: the unchanged MobileCLIP2-S0 network turns each photo into a
512-number embedding, and a logistic-regression classifier (W: 2 × 512, b: 2, about 4 kB) trained on
labelled photos picks the category (`scripts/clip_head.py`). This is the one place where something is
trained, and it takes seconds on a laptop or the Pi.

- **Training photos:** the 300 TUNE images of each label set. TEST images are never used for training.
- **Regularisation C:** chosen by 10-fold cross-validation on TUNE (grid 0.1–100): C = 10 for both label
  sets (CV 99.7% Wet/Dry, 92.7% Recyclable).
- **alpha** (classifier vs zero-shot text score), out-of-fold on TUNE: 0.9 and 1.0 tie at 96.2% mean.
  **Frozen: alpha 1.0**, the classifier alone, so no rules file is involved in the decision.
- **TEST, run once:** 99.0% Wet/Dry, 89.7% Recyclable, **mean 94.3%** vs 92.0% zero-shot and 94.5%
  few-shot. Against few-shot it fixes 15 and breaks 16 images: a tie.
- **Learning curve** (Recyclable, classifier alone, held-out TUNE images): 10 photos/label 83%, 25 → 85%,
  50 → 88%, 100 → 90%. Below about 25 per label it is no better than the rules.
- **Caveat, seen on the 26 sample photos:** 49/52 correct (few-shot 49/52, zero-shot 50/52), but it calls
  a clean studio photo of orange halves "Dry" at 79%: its "Wet" training photos are messy landfill
  shots. A trained classifier learns the look of its training photos, so for the day retrain it on
  photos like the organisers', labelled by their rules (`clip_head.py train --images ... --labels ...`).
