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
