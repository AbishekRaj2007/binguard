# Cheatsheet

```bash
# ---------- laptop (macOS/Linux: ./run.sh X   Windows: .\run.ps1 X   anywhere: python tasks.py X)
./run.sh setup                      # .venv + install
./run.sh test                       # pytest
./run.sh demo                       # recommended + accurate + fast on samples/ -> outputs/demo/results.md
./run.sh demo --legacy              # original 4-model demo (REVIEW behaviour) -> outputs/demo_legacy
./run.sh benchmark                  # honest TEST benchmark (downloads ~730 MB) + LEADERBOARD.md
./run.sh benchmark --limit 10       # quick 20-image-per-label-set check
./run.sh export                     # (optional) re-export .pte files
./run.sh doctor                     # versions + model sizes
./run.sh web                        # live web app: camera + photos -> http://localhost:8000
./run.sh web --lan                  # same, reachable from other devices over HTTPS
bash cpp/build.sh                   # once: web app then runs models in C++ (no PyTorch, ~120 MB instead of ~285 MB)
bash scripts/download_wheels.sh     # Pi wheels (Py 3.11) -> wheels/   (PY_VER=3.13 for Trixie)
bash docker/smoke_test.sh           # linux/arm64 Pi stand-in in Docker (online)
bash docker/smoke_test.sh --offline # same, --network none, installs from wheels/
.venv/bin/pip install -r requirements-clip.txt     # laptop only: CLIP export + fresh text embeddings
bash cpp/build.sh && .venv/bin/python cpp/check.py models/resnet50_int8.pte   # C++ runner footprint

# ---------- connect + copy
ssh pi@raspberrypi.local
scp -r binguard pi@raspberrypi.local:~/
scp -r pi@raspberrypi.local:~/binguard/outputs/day ./day_results

# ---------- Pi
uname -m                            # must be aarch64
bash pi/setup_pi.sh                 # or --offline
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
.venv/bin/python tasks.py test
.venv/bin/python tasks.py demo      # then read the 'accurate' median in outputs/demo/results.md (<=150 ms -> use it)
.venv/bin/python tasks.py web --lan  # judge demo: open the printed https:// address

# ---------- judges' changes (details: docs/PARAMETERS.md)
.venv/bin/python scripts/refresh_taxonomy.py taxonomies/recyclable.json   # after moving items between categories
.venv/bin/python scripts/refresh_taxonomy.py --bank                       # phrases usable offline
git checkout -- taxonomies modes                                          # undo edits

# ---------- organiser images
.venv/bin/python scripts/new_taxonomy.py --labels "Wet" "Dry" --out taxonomies/day.json
.venv/bin/python scripts/search_labels.py bottle --taxonomy taxonomies/day.json
.venv/bin/python tasks.py triage --images ~/organiser/all \
    --labels ~/organiser/labels.csv --taxonomy taxonomies/day.json --out outputs/day     # recommended + fast
.venv/bin/python tasks.py triage --mode accurate recommended fast ...                  # CLIP first
.venv/bin/python tasks.py triage --mode fast ...                                       # fallback only
.venv/bin/python tasks.py triage ... --abstain                                         # REVIEW instead of flag
head -60 outputs/day/results.md
.venv/bin/python tasks.py slides --results outputs/day          # rebuild the deck with Pi results

# ---------- single model, by hand
.venv/bin/python scripts/run_triage.py --mode recommended --images DIR \
    --labels CSV --taxonomy taxonomies/wet_dry.json --out outputs/x       # or --pte models/x.pte
.venv/bin/python scripts/report.py --runs outputs/x --out outputs/x
```

| File | Meaning |
|---|---|
| `results.md` | The table and forced-decision accuracy for the judges |
| `annotated/*.jpg` | Sample outputs (green correct, red wrong, amber frame = low confidence) |
| `modes/*.json` | recommended / accurate / fast: which models and how they combine |
| `benchmarks/LEADERBOARD.md` | Honest TEST-set comparison of every configuration |
| `*/predictions.csv` | Per image: pred, confidence, top-3, baseline |
| `*/benchmark.json` | Latency median/p95, size, peak RSS, platform |
