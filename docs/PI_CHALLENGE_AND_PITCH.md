# Raspberry Pi challenge check and judge pitch

Measured on the actual Raspberry Pi 5 on 2026-11-14. This is a small diagnostic,
not a replacement for the 600-image held-out benchmark or the organiser's images.

## Challenge set

Source: [TACO official annotations](https://github.com/pedropro/TACO), with images
from the [Pictograph TACO mirror](https://huggingface.co/datasets/pictograph/taco).
The official image host returned HTTP 403 during this check. The exact 13 image
URLs and label conventions are in `benchmarks/challenge_taco_manifest.csv`.
`scripts/challenge_taco.py` documents the deterministic selection and download.

Selection: one annotated object per photo, chosen from clear bottles, glass
bottles, cans and paper (Recyclable), or tissues, crisp packets, foam and
cigarettes (Non-Recyclable). The selection produced 13 images after the
1–50% annotated object-area filter, with up to two per category. The objects occupy about
1–5% of their full photos. We visually inspected a contact sheet and the
annotation boxes. The recycling labels are an evaluation convention; local
disposal rules can differ.

| Pi mode | Full photo correct | Oracle crop correct | Full-photo median inference |
|---|---:|---:|---:|
| `accurate` (MobileCLIP2-S0 FP32) | 7/13 | 9/13 | 95.34 ms |
| `recommended` (ResNet-50 INT8) | 8/13 | 8/13 | 20.39 ms |
| `fast` (MobileNetV2 INT8) | 8/13 | 7/13 | 3.65 ms |
| `experimental_all_three` (CLIP + ResNet-50 + MobileNetV2) | 7/13 | not run | 118.74 ms |

The crop uses the dataset's *ground-truth bounding box* plus 35% padding.
It is an oracle diagnostic, not a deployed detector. CLIP's 2-image gain
supports the hypothesis that small targets and background matter; 9/13 shows
that framing alone is insufficient. The set is too small and unbalanced to
rank the models. Several CLIP mistakes had high reported category scores, so
its score should not be described as a calibrated probability of correctness.
The untuned three-model ensemble also scored 26/26 on the easy Wet/Dry sample,
matching CLIP alone. On the hard set it added no correct predictions, while
peak RSS rose from 397 MB (CLIP) to 437 MB and the model size rose from
45.5 MB to 75.2 MB. Use CLIP alone for the live demo.

## What to improve next

1. **Demo framing:** Ask for one item clearly visible in each organiser photo.
   Use the actual organiser photos to verify this before presenting results.
2. **Product path:** If photos routinely contain tiny or multiple items,
   evaluate an object detector or a user-guided crop before classification.
   This is a future experiment, not a feature in the current repo.
3. **Decision quality:** Test the confidence flag on organiser images and
   record high-confidence errors. Tune thresholds only on a separate tune set.
4. **Taxonomy:** Agree on the organisers' exact labels and local rules for
   dirty paper, mixed packaging and foam. Keep ambiguous examples separate.

## Two-minute pitch using verified Pi facts

> **Problem.** Sorting waste at the source is hard when packaging is dirty or
> unfamiliar. A simple offline assistant can help a person make a decision
> before waste enters the wrong stream.
>
> **Solution.** Here is Binguard running on this Raspberry Pi 5. A photo goes
> through a pretrained MobileCLIP2 model with ExecuTorch. We compare the photo
> with short waste descriptions and choose the best category. The weights and
> descriptions are stored locally; inference needs no cloud connection.
>
> **Live proof.** We run the organisers' labelled photos, show every prediction
> beside its supplied label, and show the measured accuracy and timing. On
> this Pi, MobileCLIP2 took about 95 ms of model inference per photo. On our
> earlier 600-image held-out public benchmark, it scored 97% for Wet/Dry and
> 87% for Recyclable/Non-Recyclable. Those figures do not predict the score on
> your photos; the live result is the one to judge today.
>
> **Honest limit and next step.** We also tested tiny litter in outdoor scenes.
> That was much harder: CLIP got 7 of 13. Cropping to the annotated item
> improved it to 9 of 13, which points toward a detection or guided-crop
> workflow for cluttered scenes. Today we focus on one visible item per photo.
> The output can help a worker check uncertain sorting decisions without
> sending the photo away.

The teammate's new web app offers a camera and upload interface. It arrived
after this Pi evaluation and has not yet been deployed or verified on the Pi.
Until then, the verified terminal demo is the fallback. In either interface,
show one correct output and one mistake or flagged output, with the exact
organiser result and Pi latency. Avoid the existing generated speaker script
until it is rebuilt from Pi results: its current text still says the live
numbers came from an Apple M5 laptop.
