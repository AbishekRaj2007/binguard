# Hackathon day runbook (Raspberry Pi 5)

Follow these steps top to bottom. Every command is meant to be copy-pasted exactly. Lines starting with
`laptop$` run on your laptop; lines starting with `pi$` run on the Raspberry Pi.

**The night before (on a laptop with internet):**
```bash
laptop$ cd binguard && git pull
laptop$ ./run.sh setup && ./run.sh test && ./run.sh demo        # all green?
laptop$ bash scripts/download_wheels.sh                          # Pi wheels for Python 3.11 -> ./wheels
laptop$ PY_VER=3.13 bash scripts/download_wheels.sh              # also for Pi OS Trixie (3.13), just in case
```
Then copy the whole `binguard` folder, **including `wheels/`**, onto a USB pen drive (formatted
exFAT or FAT32). That pen drive is the backup in case there's no internet.

**If you can reach the Pi before the day (with internet): build the C++ runner on it now.** The web app
then runs models without PyTorch (about 120 MB instead of about 285 MB, identical answers). It has to be
built *on the Pi*: a binary built on a Mac or x86 laptop will not run there. It needs `cmake` and `g++`
from the internet, which the venue may not have.
```bash
pi$ cd ~/binguard && sudo apt install -y cmake g++ && bash cpp/build.sh
pi$ .venv/bin/python cpp/check.py models/mobileclip2_s0_fp32.pte    # "top-3 match Python: True"
pi$ .venv/bin/python tasks.py web    # header must say "ExecuTorch C++ · no PyTorch"
```
Rebuild it after any ExecuTorch upgrade. If it is not built, the web app still works on the Python runtime.
If a model process ever crashes during the demo, the app restarts it and retries the photo by itself.

Bring: laptop, charger, pen drive, an Ethernet cable, a USB-C to USB-A adapter, and a phone hotspot.

---

## 1. Connect to the Pi

### Option A: monitor + keyboard (simplest)
Plug in the HDMI (micro-HDMI on the Pi 5), keyboard and power. Log in, then open **Terminal**.

### Option B: SSH from your laptop
1. Pi and laptop must be on the same network (same Wi-Fi/hotspot, or an Ethernet cable between them).
2. Ask the organisers for the Pi's username, password and hostname. The default hostname is often
   `raspberrypi`.
3. Connect (on Windows, use PowerShell; `ssh` is built in):
```bash
laptop$ ssh pi@raspberrypi.local          # replace "pi" with the username they give you
```
If `raspberrypi.local` doesn't resolve, find the IP on the Pi's screen (`hostname -I`) or in your
hotspot's device list, and use `ssh pi@192.168.x.y`.

### Check it's the right OS (very important)
```bash
pi$ uname -m            # MUST print: aarch64   (64-bit). armv7l = 32-bit OS = ExecuTorch won't install
pi$ python3 --version   # 3.11 (Bookworm) or 3.13 (Trixie) are both fine
pi$ cat /proc/device-tree/model; free -h; nproc
```
Write down the Pi model, RAM and Python version. They go in the report.

---

## 2. Copy the project onto the Pi

Pick **one** of these.

**A. Internet available: git clone**
```bash
pi$ cd ~ && git clone https://github.com/AbishekRaj2007/binguard.git && cd binguard
```

**B. No internet on the Pi: scp from the laptop** (run from the folder that *contains* binguard)
```bash
laptop$ scp -r binguard pi@raspberrypi.local:~/
pi$ cd ~/binguard
```
On Windows PowerShell the same `scp` command works. Leave out `.venv` if it's slow: copy everything else.

**C. Pen drive**
```bash
pi$ lsblk                                   # find the drive; desktop Pi OS auto-mounts under /media/$USER/
pi$ cp -r /media/$USER/*/binguard ~/ && cd ~/binguard
pi$ rm -rf .venv                            # a .venv copied from a laptop never works on the Pi
```

---

## 3. Install (about 3-10 minutes)

```bash
pi$ cd ~/binguard
pi$ bash pi/setup_pi.sh              # online; automatically falls back to ./wheels
# or, with no internet at all:
pi$ bash pi/setup_pi.sh --offline
```
It should end with `OK  executorch 1.6.0 | torch 2.15.0 | aarch64`.

- `python3 -m venv` failed → `sudo apt install -y python3-venv` (needs internet), or ask the organisers.
- `No matching distribution` offline → the wheels were downloaded for a different Python version.
  Check `python3 --version` and use the matching `PY_VER=` wheels.

Stable timings (optional, recommended):
```bash
pi$ echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
pi$ vcgencmd measure_temp       # keep it under ~70°C; let it cool between runs
```

---

## 4. Prove it works on our samples (2 minutes)

```bash
pi$ .venv/bin/python tasks.py test
pi$ .venv/bin/python tasks.py demo
pi$ head -40 outputs/demo/results.md
```
The demo runs all three modes: `recommended` (ResNet-50 INT8), `accurate` (CLIP) and `fast` (MobileNetV2
INT8). All of them should get 26/26 on these easy sample photos.

### 4b. Choose the mode for the day (this is a real measurement, so do it)
Open `outputs/demo/results.md` and find the **Mode / model comparison** table. Read the **Median latency
(ms)** of the `accurate` row. That's the CLIP model's real speed on *this* Pi.

| `accurate` median on the Pi | Mode to use |
|---|---|
| **≤ 150 ms** (expected: Arm's Pi 5 numbers suggest about 75–95 ms) | `--mode accurate recommended fast`: CLIP is the main answer (about 9 points more accurate on our benchmark) |
| > 150 ms | `--mode recommended fast` (the default) |
| anything breaks or the Pi is overloaded | `--mode fast` (3.8 MB, the original pipeline) |

The first mode listed is the "primary": its table, sample images and accuracy are shown first in
`results.md`. The others appear in the comparison table.

### 4c. Live demo for the judges (web app)
```bash
pi$ .venv/bin/python tasks.py web            # Pi monitor: open http://localhost:8000 in the Pi's browser
pi$ .venv/bin/python tasks.py web --lan      # judges' laptop/phone: open the https:// address it prints
```
For the lowest RAM, build the C++ runner first (needs internet once for `cmake g++`):
`sudo apt install -y cmake g++ && bash cpp/build.sh`. The app then shows "ExecuTorch C++ · no PyTorch" in its
header. The roughly 120 MB C++ versus 285 MB Python comparison was measured on a Mac; measure the
actual footprint on this Pi before quoting it. If the build is not possible,
it simply runs on the Python runtime.
Plug a USB webcam into the Pi (or use the laptop's/phone's own camera through `--lan`). With `--lan` the first
visit warns about the certificate: *Advanced → Proceed* (it is our own). Pick the model chosen in 4b in the
**Model** menu. Mark each capture ✓ / ✗ so the session shows a live accuracy, and **Download CSV** at the end.
The **Runtime** menu switches between Python and C++ when the C++ runner is built; otherwise C++ is disabled.
For the lowest RAM, start a fresh server with `--engine cpp` after building, because switching an already
running Python process does not unload its imported libraries.
Rehearse this once on the venue network: some guest Wi-Fi blocks devices from reaching each other, in which
case use the Pi's own monitor, or the laptop's hotspot.

Optional: real memory footprint without Python, using the C++ runner (needs `cmake` and `g++`, so internet):
```bash
pi$ sudo apt install -y cmake g++ && bash cpp/build.sh
pi$ .venv/bin/python cpp/check.py models/resnet50_int8.pte models/mobileclip2_s0_fp32.pte models/mobilenet_v2_int8.pte
```
It prints latency and peak RSS per model, and writes `outputs/cpp_runner.json`.

---

## 5. Run on the organisers' images

### 5a. Get their files onto the Pi
Put the images in one folder, for example `~/organiser/images/`. Copy them with scp or a pen drive as in step 2.

### 5b. Make the labels CSV
The runner needs `filename,label`, one line per image:
```
filename,label
photo1.jpg,Wet
photo2.jpg,Dry
```
- If they give labels in **sub-folders** (`images/Wet/*.jpg`, `images/Dry/*.jpg`), flatten them and build the CSV:
```bash
pi$ mkdir -p ~/organiser/all && echo "filename,label" > ~/organiser/labels.csv
pi$ for d in ~/organiser/images/*/; do lab=$(basename "$d"); for f in "$d"*; do \
      b="${lab}_$(basename "$f")"; cp "$f" ~/organiser/all/"$b"; echo "$b,$lab" >> ~/organiser/labels.csv; done; done
```
  Then use `--images ~/organiser/all`.
- If they give a spreadsheet, export it as CSV with the filename in column 1 and the label in column 2.
  Extra columns are ignored.

### 5c. Choose the taxonomy
Look at their label names:
- `Wet` / `Dry` → `taxonomies/wet_dry.json`
- `Recyclable` / `Non-Recyclable` → `taxonomies/recyclable.json`
- Anything else → generate one (takes seconds, works offline):
```bash
pi$ .venv/bin/python scripts/new_taxonomy.py --labels "Organic" "Inorganic" --out taxonomies/day.json
```
  Check the printed groups make sense. If not, add `--assign "Label=group1,group2"` (see README).
  The label spelling in the taxonomy must match the CSV (case and spaces don't matter).

  This one command makes the taxonomy for **both** kinds of model:
  - ImageNet keywords, for `recommended` and `fast`
  - CLIP prompts plus `taxonomies/clip/day__mobileclip2_s0.npz`, for `accurate`

  On the Pi the CLIP text embeddings come from the offline concept bank, which is built from the same
  groups. On a laptop with `requirements-clip.txt` installed, it also embeds the label names themselves.
  You can then copy `taxonomies/day.json` and `taxonomies/clip/day__*.npz` to the Pi.

**Never tune the taxonomy or thresholds by looking at the organisers' test results.** That's
overfitting, and judges will ask. Only fix obvious category mistakes, and say so if you do.

### 5d. Run (chosen mode(s), plus report)
```bash
# default: recommended (primary) + fast
pi$ .venv/bin/python tasks.py triage \
      --images ~/organiser/all --labels ~/organiser/labels.csv \
      --taxonomy taxonomies/wet_dry.json --out outputs/day

# if step 4b said CLIP is fast enough: accurate as primary
pi$ .venv/bin/python tasks.py triage --mode accurate recommended fast \
      --images ~/organiser/all --labels ~/organiser/labels.csv \
      --taxonomy taxonomies/wet_dry.json --out outputs/day
```
This writes:
- `outputs/day/results.md`: per-image table, **forced-decision accuracy**, low-confidence flag rate,
  accuracy on confident images, and the mode comparison table
- `outputs/day/annotated/*.jpg`: sample outputs. Green = correct, red = wrong, and an amber frame means
  low confidence. Pick one green and one amber-framed or red image for the slides.
- `outputs/day/<mode>/predictions.csv` and `benchmark.json` for each mode

Want the old behaviour, where unsure images are counted as REVIEW? Add `--abstain`.

No labels given? Leave out `--labels`. You'll still get predictions, timings and annotated images.

### 5e. Bring the results back to the laptop
```bash
laptop$ scp -r pi@raspberrypi.local:~/binguard/outputs/day ./day_results
```
Or copy `outputs/day` to the pen drive.

---

## 6. Rebuild the slides with the real Pi results (1 command)

Use `--out outputs/pi_run` in step 5d (or keep `outputs/day`), then:
```bash
pi$ .venv/bin/python tasks.py slides --results outputs/day --no-pdf     # on the Pi (no LibreOffice needed)
# or, after copying outputs/day back to the laptop (step 5e):
laptop$ python tasks.py slides --results day_results
```
The deck (`slides/dry_bin_guard.pptx`, `.pdf` on the laptop) now shows:
- their images, results table and accuracy
- the latency and memory of the mode you ran
- two annotated images from their set

The live-results slide says "Measured live on Raspberry Pi …". The speaker notes and
`slides/SPEAKER_SCRIPT.md` are regenerated with the new numbers, so read the new script once.

Fill in `slides/team.json` (team name, members, college) before the day.

**Copy `slides/dry_bin_guard.pdf` to the pen drive** as a backup in case the venue PC has no PowerPoint.
A `.pptx` built on the Pi can be converted to PDF on any laptop with LibreOffice, Keynote or PowerPoint.

## 7. Fill in the pitch

Open `outputs/day/results.md` and copy these into `docs/PITCH.md`: accuracy X/N, REVIEW count, median
latency, `.pte` size, peak RAM, and the Pi model/RAM/OS. Practise it twice (timed).

---

## If a judge asks you to change something

Category rules, the "unsure" flag, the model, the example photos: see **[PARAMETERS.md](PARAMETERS.md)**
(quick lookup table in section 1). Restart the web app after editing a JSON file.

---

## If something breaks

| Symptom | Do this |
|---|---|
| `uname -m` says `armv7l` | 32-bit OS: ExecuTorch can't run. Ask the organisers for a 64-bit OS image, or run the demo on the laptop and explain. |
| pip install fails online and offline | Run everything on the laptop (`./run.sh triage ...`) and show `docs/RESULTS_LAPTOP.md` plus the CI ARM64 logs as evidence it runs on ARM64 Linux. |
| `Labels [...] are not in taxonomy` | Make a taxonomy with exactly their label names (`scripts/new_taxonomy.py`). |
| Many low-confidence flags | Normal for ImageNet modes on unusual objects. Try `--mode accurate`. For the mapper, look at the `top3` column and add classes that clearly belong (note this honestly in the report). |
| `WARNING: skipping mode 'accurate'` | The taxonomy has no CLIP embeddings. Re-make it with `scripts/new_taxonomy.py`; the other modes still run. |
| SSH: `connection refused` | SSH is off. Use the monitor, or turn it on: `sudo raspi-config` → Interface Options → SSH. |
| Pi very slow or hot | Let it cool; heatsink or fan; performance governor; report the median. |
