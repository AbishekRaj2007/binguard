# India four-stream feasibility: MobileCLIP2-S0

## Recommendation

The current pipeline can run a four-label taxonomy on the Raspberry Pi 5. The taxonomy and offline MobileCLIP2-S0 text embeddings load without changing the image model. The available data do **not** establish four-stream accuracy: the only usable independently labeled set covers Dry materials. Treat this as a prototype and collect locally labeled Wet, Sanitary, and Special Care images before using it to make disposal decisions.

## Prototype taxonomy

The new taxonomy is [`taxonomies/india_four_stream.json`](../taxonomies/india_four_stream.json), with offline prompt embeddings in `taxonomies/clip/india_four_stream__mobileclip2_s0.npz`. It reuses the repository's taxonomy generator and MobileCLIP2-S0 concept bank.

| Stream | Groups and prompt coverage |
| --- | --- |
| Wet | Food; 15 CLIP concepts |
| Dry | Plastic, paper, glass, metal, multilayer, textile, ceramic, stationery; 49 concepts |
| Sanitary | Sanitary items only; 2 concepts |
| Special Care | E-waste and household hazardous items; 9 concepts |

These prompts are semantic descriptions, not a trained four-way classifier. The existing bank has limited coverage: Sanitary has prompts for a diaper and a sanitary pad, but not for tampons, condoms, or incontinence sheets. Special Care includes a battery, phone, circuit board, cables, syringe, medicine strips, paint can, and chemical bottle. It has no dedicated prompt coverage for several common items such as bulbs and pesticides. The ImageNet fallback map assigns only `diaper` to Sanitary; it does not assign generic bandages, tissues, napkins, or paper towels there.

## Raspberry Pi 5 measurement

The run used the deployed MobileCLIP2-S0 FP32 image encoder, one original view, four Torch threads, and the existing confidence thresholds. It ran on a Raspberry Pi 5 Model B Rev 1.1 with Python 3.13.5, Torch 2.15.0+cpu, and ExecuTorch 1.6.0+cpu. The `.pte` model is 45.518 MB.

### TrashNet Dry-only diagnostic

The exact set was the pre-existing TrashNet evaluation subset in `/home/sanjay/binguard/outputs/bio_eval_trashnet/images` on the Pi, with labels from its `labels.csv`: 75 images, 15 each of cardboard, glass, metal, paper, and plastic. All five materials were labeled Dry for this proposed split. The confusion row is:

| Ground truth | Predicted Wet | Predicted Dry | Predicted Sanitary | Predicted Special Care | Support |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dry | 0 | 73 | 0 | 2 | 75 |

Dry precision was **73/73 = 100%** and recall was **73/75 = 97.3%** (F1 **98.6%**). The two false negatives were a glass bottle and a paper item, both routed to Special Care. Special Care precision on this negative-only slice was **0/2 = 0%**. Wet and Sanitary had no positive examples, so their recall cannot be measured; their precision is also undefined because the model made no predictions for them. These are measurements of the final, narrowed taxonomy.

This is a Dry-only conditional result. It is not four-class accuracy, and the sample was not an India household-waste test set.

### TACO routing-only challenge

The existing 13-image TACO set has only `Recyclable` and `Non-Recyclable` source labels. Those labels do not give trustworthy four-stream ground truth. With the final taxonomy, the model routed 11 images to Dry and 2 to Wet. I do not report an accuracy score from this set. It routed a crisp packet and a metal can to Wet. These are useful failure examples for prompt and data work, not a score.

### Runtime and memory

| Dataset run | Inference median / p95 | End-to-end median / p95 | Peak RSS |
| --- | ---: | ---: | ---: |
| TrashNet, 75 images | 95.99 / 98.70 ms | 102.25 / 105.65 ms | 309.3 MB |
| TACO, 13 images | 95.16 / 95.49 ms | 212.15 / 230.19 ms | 397.2 MB |

The TACO images took longer end-to-end because their preprocessing cost was much higher (116 ms median) than the smaller TrashNet images (5.5 ms median). Model inference time was similar in both runs.

## Legal and data limits

The 2026 Solid Waste Management Rules define household waste streams and their operational details. Wet covers food waste and flowers; larger horticultural waste can require separate storage under local rules. The rules include household batteries in the Special Care definition, while battery waste and e-waste also have separate downstream regulatory regimes. This prototype routes e-waste into a proposed Special Care bucket for safe handling; it does not claim that the SWM rules alone determine its legal stream. Local authority instructions must define accepted items and collection routes. [Official Gazette notification](https://static.pib.gov.in/WriteReadData/specificdocs/documents/2026/jan/doc2026129773501.pdf).

The repository contains no reliable four-way labeled images for Wet, Sanitary, or Special Care. Do not tune thresholds or claim per-stream performance from generated examples, broad binary labels, or ImageNet class names. A next evaluation needs an untouched, locally labeled set with all four streams and multiple item types per stream; include household batteries and e-waste only with explicit local routing labels.

## Files and working-tree scope

The Pi run used a temporary directory under `/tmp/binguard-four-stream`; its existing taxonomy and app configuration were not replaced. This report and the prototype taxonomy are the only new tracked-workspace artifacts. The pre-existing untracked `.vscode/` directory was left untouched.

## Reproduction

After copying the taxonomy JSON and its `.npz` sidecar into the matching `/tmp/binguard-four-stream/taxonomies/` and `/tmp/binguard-four-stream/taxonomies/clip/` paths on the Pi, run:

```sh
cd /home/sanjay/binguard
awk -F, 'NR == 1 { print "filename,label"; next } { print $1 ",Dry" }' \
  outputs/bio_eval_trashnet/labels.csv > /tmp/binguard-four-stream/trashnet-dry.csv
.venv/bin/python scripts/run_triage.py --mode accurate \
  --images outputs/bio_eval_trashnet/images \
  --labels /tmp/binguard-four-stream/trashnet-dry.csv \
  --taxonomy /tmp/binguard-four-stream/taxonomies/india_four_stream.json \
  --out /tmp/binguard-four-stream/trashnet --quiet
```
