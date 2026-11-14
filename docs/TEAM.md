# Team roles

Four roles, matching the proposal. Everyone should be able to run `./run.sh demo` alone and explain
the big picture in [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

## 1. Model (export & quantisation)
**Owns:** `scripts/export.py`, `models/`, the FP32 vs INT8 numbers.
**Practise before the day:**
- `./run.sh export` on your laptop. Read the printed delegation %, sizes and the eager-vs-`.pte` check.
- Open `models/mobilenet_v2_int8_delegation.txt` and explain what "delegated" means.
- Explain INT8 in one sentence, per-channel vs per-tensor, and why calibration images must not be test images.
- Know the INT8-collapse story (MobileNetV3, EfficientNet-B0, CLIP) and how we check agreement with FP32.
- Read `benchmarks/LEADERBOARD.md` and `benchmarks/TUNING.md`: why `recommended`, `accurate` and `fast`.
- Explain zero-shot CLIP in 30 seconds: image encoder on the Pi, text embeddings precomputed.
**On the day:** answer the judges' model questions; keep the laptop ready as a backup demo.

## 2. Runner (Pi & telemetry)
**Owns:** `scripts/run_triage.py`, `pi/setup_pi.sh`, the wheels pen drive, SSH.
**Practise before the day:**
- `bash scripts/download_wheels.sh` and copy the repo to a pen drive.
- `bash docker/smoke_test.sh` (Docker) to rehearse the Pi install on linux/arm64.
- SSH into any Linux machine (a friend's, or WSL) and do an `scp` both ways.
- Read a `benchmark.json` and explain median vs p95, VmHWM, and warm-up.
- Build and run the C++ runner (`bash cpp/build.sh && .venv/bin/python cpp/check.py models/resnet50_int8.pte`);
  explain why its memory is so much lower than Python's.
- Own HACKATHON_DAY step 4b: time the `accurate` mode on the real Pi and decide the mode.
- Do [HACKATHON_DAY.md](HACKATHON_DAY.md) steps 1–4 as a dry run.
**On the day:** connect, install, run the demo, then the organiser images.

## 3. Mapper & data (taxonomy)
**Owns:** `src/drybin/mapper.py`, `taxonomies/`, `scripts/new_taxonomy.py`, the organisers' labels CSV.
**Practise before the day:**
- Make taxonomies for 3 made-up label sets ("Organic/Inorganic", "Plastic/Paper/Organic/Other",
  "Biodegradable/Non-Biodegradable"), and run the demo with each, in both `recommended` and `accurate`
  mode. Check that the CLIP `.npz` gets created.
- Know the difference between TUNE and TEST, and why we never tune on TEST or on organiser images.
- Take 10–20 phone photos of real waste at home, label them, and run `tasks.py triage` on them. This is
  the only place you may tune `tau_conf` / `tau_margin`.
- Explain the apple-core example (top-1 0.22 vs summed 0.52) and what unmapped mass means.
- Practise building `labels.csv` from sub-folders (HACKATHON_DAY step 5b).
**On the day:** choose or generate the taxonomy within 10 minutes of getting the labels; check that the
label spelling matches.

## 4. Report & pitch
**Owns:** `scripts/report.py` outputs, `docs/PITCH.md`, slides.
**Practise before the day:**
- Read `outputs/demo/results.md` line by line: forced-decision accuracy, the low-confidence flag, and
  accuracy on confident images.
- Memorise the benchmark headline: original 72.7% → recommended 83.8% → accurate 92.0% mean on 600
  held-out images.
- Pick one success and one REVIEW/failure image, and explain *why* it failed (look at its top-3 classes).
- Rehearse the pitch with a timer, twice, under 2:00.
- Memorise the judge Q&A in PITCH.md.
**On the day:** copy the real numbers into the pitch, choose sample images, and present.

## Timeline on the day (from the proposal)
| Time | Who | What |
|---|---|---|
| Hour 0–1 | Runner + Mapper | Pi connected and installed; demo runs; organiser labels → taxonomy; first full run |
| Hour 1–3 | Model + Mapper | FP32 vs INT8 and top-1 vs mapper runs; annotated images; sanity-check failures |
| Hour 3–4 | Report | Fill in results and pitch; rehearse twice |
