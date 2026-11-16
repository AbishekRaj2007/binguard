# Changing parameters on hackathon day

What to do when a judge (or the organisers' rules) asks you to change how Binguard behaves. Most
settings live in plain-text JSON files or a few clearly named constants. Taxonomy and threshold changes
do not retrain the base model; section 5 optionally trains a small classifier on frozen image features.
Everything except brand-new CLIP wording works **offline on the Pi**.

Run every command from the project folder (`cd ~/binguard`). On the Pi use `.venv/bin/python`.

---

## 0. Five rules before you touch anything

1. **Restart the web app after editing a JSON file.** It keeps loaded modes in memory
   (`Ctrl+C` in its terminal, then start it again). The command-line tools (`tasks.py triage`, `demo`)
   read the files fresh on every run. Constants in `web/app.js` only need a **browser reload**.
2. **Undo is one command.** Every file is in git: `git checkout -- taxonomies/recyclable.json` restores
   the original. Or work on a copy (`cp taxonomies/recyclable.json taxonomies/day.json`) and pick it with
   `--taxonomy taxonomies/day.json`; the web app lists every taxonomy file automatically.
3. **Never tune on the images you are scored on.** Change a rule because the organisers' *rule* says so,
   not because one of their test photos came out wrong. Check changes on our own photos.
4. **Show the effect.** After a change, run the same photo again (web app) or `tasks.py triage` and point
   at the new answer, the **Decided by** line and the **What it saw** list.
5. **Say what was measured.** Our published accuracy (94.5 % `accurate_fewshot`, 92.0 % `accurate`, ...)
   was measured with the default settings. After a change, the live result on the day is the honest number.

---

## 1. Quick lookup

| The judge asks... | File | What to change | Then run | Offline? | Time |
|---|---|---|---|---|---|
| "Count X as the other category" (e.g. plastic bottles → Non-Recyclable) | `taxonomies/<set>.json` | move X's phrases in `clip.concepts` **and** its names in `map` | `scripts/refresh_taxonomy.py <file>` | ✅ | 2 min |
| "Use our categories" (e.g. Organic / Inorganic) | new file | `scripts/new_taxonomy.py --labels ...` | — | ✅ | 2 min |
| "Recognise a new kind of item" | `taxonomies/<set>.json` | add a phrase to `clip.concepts` (from the offline list) or an ImageNet name to `map` | `refresh_taxonomy.py` | ✅ bank phrases / ❌ new wording | 3 min |
| "This object is missing from the descriptions" | web app + `feedback/<set>/proposals.json` | report its photo, name and correct bin; review before changing the taxonomy | `review_new_items.py list/approve` | ✅ bank phrases / ❌ new wording | after review |
| "Be more careful / flag more items" | `taxonomies/<set>.json` or `modes/<mode>.json` | `tau_conf`, `tau_margin`, CLIP `scale` | restart web app | ✅ | 1 min |
| "Use a different / faster model" | — | web app **Model** menu, or `--mode` | — | ✅ | 10 s |
| "Answer REVIEW instead of guessing" | — | `--abstain` (command line) | — | ✅ | 10 s |
| "Learn from our photos" | photos + `labels.csv` | `clip_fewshot.py build` / `clip_head.py train` | — | ✅ | 2–5 min |
| "Trust the examples / classifier more or less" | `modes/accurate_fewshot.json`, `modes/accurate_trained.json` | `alpha` | restart web app | ✅ | 1 min |
| "Faster live view" / "smoother live view" | `web/app.js` | `LIVE_SIDE`, loop delay, smoothing | reload page | ✅ | 1 min |
| "Use less memory" | — | `bash cpp/build.sh` once; `fast` mode | restart web app | build needs internet | 5 min |

---

## 2. Category rules: what counts as what

### 2.1 Anatomy of a taxonomy file

`taxonomies/wet_dry.json`, `taxonomies/recyclable.json`, `taxonomies/biodegradable.json`:

```json
{
  "labels": ["Recyclable", "Non-Recyclable"],      // category names, exactly as the organisers write them
  "top_k": 5,                                      // ImageNet modes: how many of the 1,000 guesses count
  "tau_conf": 0.35,                                // "unsure" flag: winner's score below this
  "tau_margin": 0.10,                              // "unsure" flag: winner beats runner-up by less than this
  "map": {                                         // ImageNet modes (recommended, fast): object -> category
    "Recyclable":     {"keywords": ["water bottle", "pop bottle", "carton", ...]},
    "Non-Recyclable": {"keywords": ["banana", "packet", ...]}
  },
  "clip": {                                        // CLIP modes (accurate, accurate_fewshot, accurate_trained)
    "concepts": {
      "Recyclable":     ["a plastic bottle", "a cardboard box", ...],
      "Non-Recyclable": ["food waste", "a chip packet", ...]
    },
    "scale": 100                                   // how sharp CLIP's scores are (see section 3)
  }
}
```

- `map` is used by `recommended` and `fast` (ImageNet models). Names must be exact ImageNet class names;
  a typo fails loudly with a *Did you mean...?* suggestion. Find names with
  `.venv/bin/python scripts/search_labels.py bottle cup paper`.
- `clip.concepts` is used by every `accurate*` mode. The phrases are what you see under **What it saw**.
- A class or phrase may belong to **one** category only (a duplicate fails loudly).

### 2.2 Move an item to the other category (most likely request)

Example: *"In our city plastic bottles go to Non-Recyclable."*

1. Open `taxonomies/recyclable.json` (or a copy). Move **every related phrase**, not just one:
   - in `clip.concepts`: `"a plastic bottle"`, `"a plastic jug"`, `"a detergent bottle"`,
     `"a clear plastic container"`, `"a plastic container"`;
   - in `map`: `"water bottle"`, `"pop bottle"` (and `"water jug"` if you mean jugs too).

   > Measured: moving only `"a plastic bottle"` flipped one of our two bottle photos; the other stayed
   > *Recyclable* because the remaining plastic phrases on that side still added up. After moving all
   > five phrases both flipped. Always check the **What it saw** list for leftovers.
2. Rebuild the CLIP file (offline, under a second; moved phrases need nothing new):
   ```bash
   .venv/bin/python scripts/refresh_taxonomy.py taxonomies/recyclable.json
   ```
3. Restart the web app and show the same bottle again. Use mode **`accurate`** (or `recommended`/`fast`):
   it follows the rules file directly.

**Important:** `accurate_fewshot` and `accurate_trained` *learned* the old rule from their labelled
photos, so they partly ignore a moved phrase. `refresh_taxonomy.py` prints a NOTE about this. Either show
the change with `accurate`, or relabel the example photos and rebuild them (section 5).

### 2.3 Add a new kind of item

- **ImageNet modes:** add the exact class name to the right list in `map` (find it with
  `scripts/search_labels.py`).
- **CLIP modes, offline (Pi):** add a phrase that exists in the offline bank. List them:
  ```bash
  .venv/bin/python scripts/refresh_taxonomy.py --bank
  ```
  (about 85 phrases: food, garden, plastic, paper, soiled paper, glass, metal, multilayer packets,
  sanitary, textile, ceramics, e-waste, hazardous, stationery). Then run `refresh_taxonomy.py`.
- **CLIP modes, any new wording** (e.g. "a steel tiffin box"): needs the CLIP text model, which only runs
  on a laptop:
  ```bash
  .venv/bin/pip install -r requirements-clip.txt          # once, with internet
  .venv/bin/python scripts/refresh_taxonomy.py taxonomies/recyclable.json
  ```
  Copy the updated `taxonomies/clip/<set>__mobileclip2_s0.npz` to the Pi. Offline, a new phrase is
  reported as `SKIPPED` and the rest still works.

Short, concrete phrases work best: *"a plastic bottle"*, not *"items made of PET that can be recycled"*.

### 2.4 Completely new categories

```bash
.venv/bin/python scripts/new_taxonomy.py --labels "Organic" "Inorganic" --out taxonomies/day.json
```
It guesses which material groups belong to each label from the names, prints its choice, writes the file
**and** its CLIP file (offline from the bank). If it guesses wrong, assign groups yourself:
```bash
.venv/bin/python scripts/new_taxonomy.py --labels Organic Plastic Paper Other \
    --assign "Organic=food,garden" --assign "Plastic=plastic" --assign "Paper=paper,soiled_paper" \
    --assign "Other=glass,metal,multilayer,sanitary,textile" --out taxonomies/day.json
```
Groups: `food garden plastic paper soiled_paper glass metal multilayer sanitary textile ceramic_cup
ewaste hazardous stationery` (defined in `taxonomies/groups.json`).

- Label names must match the organisers' CSV; case, spaces and hyphens are ignored.
- More than two categories works; the web app shows one bar per category.
- `accurate_fewshot` / `accurate_trained` need example photos for the new labels (section 5); until then
  the web app greys them out with *"not ready for these labels"*. `accurate`, `recommended` and `fast`
  work immediately.

---

## 3. How careful it is: the "Unsure · check by hand" flag

Every image always gets an answer. The flag marks answers a person should check. It is raised when
**the winner's score < `tau_conf`** or **the winner beats the runner-up by < `tau_margin`**.

| Setting | Where | Default | Effect |
|---|---|---|---|
| `tau_conf` | taxonomy file (all modes) or mode file (that mode only) | 0.35 | higher = more flags |
| `tau_margin` | same | 0.10 | higher = more flags on close calls |
| `scale` | taxonomy `clip.scale`, or `"scale"` inside a mode's clip branch | 100 | lower = CLIP's scores less extreme = the thresholds start to bite |

**The catch with CLIP modes:** CLIP's scores are usually close to 100 %, so raising `tau_conf` alone does
almost nothing (0.35 → 0.9 flagged 0 of our 26 sample photos). Lower `scale` together with it.

Measured with `accurate` on Recyclable / Non-Recyclable (illustration only: these photos are test
photos, so the defaults were deliberately *not* changed based on them):

| `scale` | `tau_conf` | Hard litter photos (TACO, 55): accuracy · flagged · **sure-but-wrong** | Normal photos (60): accuracy · flagged · **sure-but-wrong** |
|---|---|---|---|
| 100 (default) | 0.35 (default) | 67 % · 9 % · **15** | 82 % · 3 % · **10** |
| 50 | 0.60 | 69 % · 22 % · **13** | 83 % · 10 % · **8** |
| 30 | 0.60 | 69 % · 36 % · **11** | 83 % · 27 % · **5** |
| 30 | 0.80 | 69 % · 84 % · **1** | 83 % · 63 % · **2** |
| 20 | 0.60 | 60 % · 45 % · **8** | 75 % · 38 % · **5** |

How to read it: it is a dial between *"fewer confident mistakes"* and *"more items for a person to
check"*. Accuracy stays the same down to `scale` 30 and drops at 20.

To offer a careful option without touching the defaults, add a mode file, e.g. `modes/accurate_careful.json`:
```json
{
  "name": "accurate_careful",
  "description": "accurate, but flags more items for a person to check.",
  "tau_conf": 0.6,
  "views": ["orig"],
  "branches": [{"kind": "clip", "pte": "models/mobileclip2_s0_fp32.pte", "scale": 30}]
}
```
Restart the web app: it appears in the **Model** menu. The live camera view uses the same thresholds.

**Answer "REVIEW" instead of a best guess** (command line): add `--abstain` to `tasks.py triage`. The
web app always shows the best guess plus the amber flag.

---

## 4. Which model, and how scores are combined (`modes/*.json`)

Each file in `modes/` is one entry in the web app's **Model** menu and a `--mode` value on the command line.

| Mode | Model(s) | Decided by | Held-out accuracy (Wet/Dry · Recyclable) | Speed (laptop / Pi 5 est.) |
|---|---|---|---|---|
| `accurate_fewshot` | MobileCLIP2-S0 | rules file + 300 example photos | 99.0 % · 90.0 % | 17 ms / ~95 ms |
| `accurate_trained` | MobileCLIP2-S0 | trained classifier (no rules file) | 99.0 % · 89.7 % | same |
| `accurate` | MobileCLIP2-S0 | rules file | 97.0 % · 87.0 % | same |
| `recommended` | ResNet-50 INT8 | rules file (ImageNet names) | 91.3 % · 76.3 % | 5 ms / ~21–26 ms |
| `fast` | MobileNetV2 INT8 | rules file (ImageNet names) | 85.7 % · 59.7 % | 2 ms / ~4 ms |
| `experimental_all_three` | CLIP + ResNet-50 + MobileNetV2 | all, averaged | untuned (teammate's experiment) | ~120 ms on the Pi |

Fields you can change in a mode file:

| Field | Example | Meaning |
|---|---|---|
| `views` | `["orig"]`, `["orig","flip"]`, `["crop5"]` | also run mirrored / corner crops and average (2–5× slower; under 1 point gain in our tests) |
| `top_k` | `5`, `1000` | ImageNet modes: how many top guesses are summed (`fast` 5, `recommended` 1000) |
| `tau_conf`, `tau_margin` | `0.6` | override the taxonomy's flag thresholds for this mode |
| `"weight"` (branch or model) | `1.0` | how much each model counts in an ensemble |
| `"scale"` (clip branch) | `30` | CLIP sharpness (section 3) |
| `"fewshot": {"alpha":0.5,"beta":50,"k":10}` | | `alpha`: 0 = descriptions only, 1 = example photos only; `beta`: how strongly only very similar examples count; `k`: how many nearest examples vote |
| `"head": {"alpha":1.0}` | | trained classifier vs descriptions (1 = classifier only) |

Never change a model file (`.pte`) or the `"preprocess"` block in `models/*.json`: they must match how each
model was built.

---

## 5. Teach it from photos (few-shot examples / trained classifier)

When the organisers' rule differs from ours, or their items look different (Indian household waste):

1. Collect **your own** photos of each category, ideally 25+ per category (50+ for the trained classifier),
   looking like the organisers' items. **Never** use the photos you are scored on.
2. Put them in a folder with `labels.csv`:
   ```
   filename,label
   bottle_01.jpg,Non-Recyclable
   paper_01.jpg,Recyclable
   ```
3. Build (each takes seconds to a minute, works on the Pi):
   ```bash
   .venv/bin/python scripts/clip_fewshot.py build --images ~/examples --labels ~/examples/labels.csv --taxonomy taxonomies/recyclable.json
   .venv/bin/python scripts/clip_head.py train  --images ~/examples --labels ~/examples/labels.csv --taxonomy taxonomies/recyclable.json
   ```
   This **replaces** the committed example set / classifier for that taxonomy (`git checkout` brings them back).
4. Restart the web app; `accurate_fewshot` and `accurate_trained` now follow your photos' labels.

| Photos per category | Trained classifier accuracy (Recyclable, measured) |
|---|---|
| 10 | 83 % |
| 25 | 85 % |
| 50 | 88 % |
| 100 | 90 % |

Below about 25 per category, the plain `accurate` mode is just as good.

---

## 6. The web app

**Start options** (`./run.sh web ...` or `.venv/bin/python scripts/web_app.py ...`):

| Option | Default | Meaning |
|---|---|---|
| `--mode` | best ready mode | model selected when the page opens |
| `--taxonomy` | `wet_dry` | category set selected when the page opens |
| `--port` | 8000 | |
| `--lan` | off | reachable from other devices over HTTPS (needed for their camera) |
| `--engine` | `auto` | startup runtime: `cpp` if built, otherwise `python`; the dashboard Runtime menu can also switch available engines |

**Live view constants** (top of `web/app.js`, reload the page after editing):

| Constant | Default | Meaning |
|---|---|---|
| `LIVE_SIDE` | 320 | live frame size sent to the model (smaller = faster on a slow network) |
| `CAPTURE_SIDE` | 720 | size of a **Capture** |
| `UPLOAD_SIDE` | 1280 | uploaded photos are scaled to this |
| `120` in `liveLoop` | 120 ms | minimum time between live frames (~8 per second) |
| `0.5` in `showLive` | 0.5 | smoothing of the live answer: lower = steadier, higher = reacts faster |

---

## 7. Speed and memory

| Want | Do |
|---|---|
| Less RAM | `bash cpp/build.sh` once (needs `cmake g++`), then restart with `--engine cpp`. The dashboard can switch live, but a process that already imported Python/PyTorch keeps that memory until restart. The header shows the active engine. The ~120 MB C++ figure was measured on a Mac, not this Pi. |
| Even less RAM | `fast` mode: 66 MB with the C++ engine in the Mac measurement; measure on this Pi before quoting it |
| Faster | `recommended` (5 ms) or `fast` (2 ms) instead of the CLIP modes (17 ms on a laptop, ~95 ms on a Pi 5) |
| Steady timings on the Pi | `echo performance \| sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`, heatsink/fan |

---

## 8. Rehearsal checklist (do this once before the day)

- [ ] Move "plastic bottle" to the other category in a **copy** of `recyclable.json`, run
      `refresh_taxonomy.py`, restart the web app, see the answer flip in `accurate` mode, then delete the copy.
- [ ] Make a new label set with `new_taxonomy.py`, pick it in the web app.
- [ ] Add `modes/accurate_careful.json` (section 3), see more amber flags on a cluttered photo.
- [ ] Build few-shot examples from 10 home photos into a copy taxonomy, see `accurate_fewshot` follow them.
- [ ] Undo everything: `git checkout -- taxonomies modes` restores edited files; delete the files you
      added (`git status` lists them as untracked); `git status` should then be clean.
