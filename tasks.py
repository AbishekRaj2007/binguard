#!/usr/bin/env python3
"""Dry-Bin Guard task runner: one command for every step, on Windows/macOS/Linux/Pi.

Needs only the Python standard library (works even with an old system Python):

    python tasks.py setup      # create .venv and install everything
    python tasks.py test       # run pytest
    python tasks.py export     # (optional) re-export the .pte models
    python tasks.py demo       # recommended + fast mode on samples/ -> outputs/demo/results.md
    python tasks.py triage --images DIR --labels CSV --taxonomy JSON   # your own images
    python tasks.py triage --mode fast ...                              # fast / safe fallback only
    python tasks.py benchmark  # honest TEST benchmark (downloads RealWaste + TrashNet)
    python tasks.py report --out outputs/demo
    python tasks.py slides [--results outputs/pi_run]   # judge deck -> slides/dry_bin_guard.pptx + .pdf
    python tasks.py web [--lan]  # live web app: camera + image upload -> http://localhost:8000
    python tasks.py doctor     # print environment info
    python tasks.py all        # setup + test + demo

run.sh / run.ps1 are thin wrappers around this file.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
IS_WIN = platform.system() == "Windows"
SUPPORTED = ((3, 11), (3, 12), (3, 13))   # ExecuTorch 1.6 ships wheels for 3.11+
PREFERRED = (3, 12)
MODELS = ROOT / "models"
DEFAULT_MODEL = "mobilenet_v2"
DEFAULT_MODES = ["recommended", "fast"]     # recommended = most accurate within the Pi budget; fast = fallback
DEMO_MODES = ["recommended", "accurate", "fast"]  # accurate = zero-shot CLIP (best accuracy, slower)
EXPORTABLE = ["mobilenet_v2", "mobilenet_v3_small", "resnet18", "resnet50", "efficientnet_b0"]
CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def vpy() -> Path:
    return VENV / ("Scripts/python.exe" if IS_WIN else "bin/python")


def run(cmd, **kw) -> None:
    cmd = [str(c) for c in cmd]
    print("+ " + " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=kw.pop("cwd", ROOT), **kw)


def is_pi_like() -> bool:
    return platform.system() == "Linux" and platform.machine().lower() in ("aarch64", "arm64")


# --------------------------------------------------------------------------- setup
def _py_version(cmd) -> tuple | None:
    try:
        out = subprocess.run([*cmd, "-c", "import sys;print(sys.version_info[0],sys.version_info[1])"],
                             capture_output=True, text=True, timeout=30)
        if out.returncode == 0:
            major, minor = out.stdout.split()
            return int(major), int(minor)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return None


def find_python() -> list | None:
    """Return a command (list) for a supported Python interpreter, preferring 3.12."""
    cands = []
    if IS_WIN:
        cands += [["py", "-3.12"], ["py", "-3.11"], ["py", "-3.13"]]
    cands += [[f"python{a}.{b}"] for a, b in (PREFERRED, (3, 11), (3, 13))]
    cands += [["/opt/homebrew/bin/python3.12"], ["/usr/local/bin/python3.12"], [sys.executable],
              ["python3"], ["python"]]
    for c in cands:
        if c[0] not in ("py",) and not (os.path.isabs(c[0]) and os.path.exists(c[0])) \
                and shutil.which(c[0]) is None:
            continue
        v = _py_version(c)
        if v in SUPPORTED:
            return c
    return None


def install_python() -> None:
    system = platform.system()
    print("No supported Python (3.11-3.13) found. Trying to install Python 3.12 ...")
    if system == "Darwin" and shutil.which("brew"):
        run(["brew", "install", "python@3.12"])
    elif system == "Windows" and shutil.which("winget"):
        run(["winget", "install", "-e", "--id", "Python.Python.3.12",
             "--accept-package-agreements", "--accept-source-agreements"])
    elif system == "Linux" and shutil.which("apt-get"):
        sudo = [] if os.geteuid() == 0 else ["sudo"]
        run([*sudo, "apt-get", "update"])
        run([*sudo, "apt-get", "install", "-y", "python3", "python3-venv", "python3-pip"])
    else:
        sys.exit("Please install Python 3.12 from https://www.python.org/downloads/ and re-run.")


def cmd_setup(args) -> None:
    if not vpy().exists():
        py = find_python()
        if py is None:
            install_python()
            py = find_python()
        if py is None:
            sys.exit("Could not find Python 3.11-3.13 even after installing. "
                     "Open a NEW terminal (so PATH refreshes) and run setup again.")
        print(f"Using {' '.join(py)} (Python {'.'.join(map(str, _py_version(py)))})")
        run([*py, "-m", "venv", str(VENV)])
    elif _py_version([str(vpy())]) not in SUPPORTED:
        sys.exit(f"{VENV} uses an unsupported Python. Delete the .venv folder and re-run setup.")

    pi = args.pi or is_pi_like() and not args.full
    req = ROOT / ("requirements-pi.txt" if pi else "requirements.txt")
    pip = [str(vpy()), "-m", "pip"]
    wheels = ROOT / "wheels"
    if not args.offline:
        run([*pip, "install", "--upgrade", "pip"])
    extra = []
    if args.offline:
        if not wheels.is_dir():
            sys.exit("--offline needs a wheels/ folder (see scripts/download_wheels.sh)")
        extra = ["--no-index", "--find-links", str(wheels)]
    elif platform.system() == "Linux":
        # PyPI's Linux torch wheels (x86_64 AND aarch64) pull in GBs of CUDA; use CPU-only builds.
        extra = ["--extra-index-url", CPU_INDEX]
    run([*pip, "install", *extra, "-r", str(req)])
    run([str(vpy()), "-c", "import executorch, torch, numpy, PIL; "
         "from executorch.runtime import Runtime; Runtime.get(); "
         "print('OK  executorch runtime loads; torch', torch.__version__)"])
    print(f"\nSetup complete ({req.name}). Next: python tasks.py demo")


# --------------------------------------------------------------------------- helpers
def ensure_venv() -> None:
    if not vpy().exists():
        print(".venv not found -> running setup first")
        cmd_setup(argparse.Namespace(pi=False, full=False, offline=False))


def py(script: str, *a) -> None:
    ensure_venv()
    run([vpy(), ROOT / "scripts" / script, *a])


def pte_path(model: str, variant: str) -> Path:
    return MODELS / f"{model}_{variant}.pte"


def available_ptes(models) -> list:
    out = []
    for m in models:
        for v in ("fp32", "int8"):
            p = pte_path(m, v)
            if p.exists():
                out.append((m, v, p))
    return out


# --------------------------------------------------------------------------- commands
def cmd_export(args) -> None:
    if args.model == "clip":
        py("export_clip.py", "--model", "MobileCLIP2-S0", "--pretrained", "dfndr2b", "--id", "mobileclip2_s0")
        py("clip_text.py", "--taxonomy", ROOT / "taxonomies" / "wet_dry.json", ROOT / "taxonomies" / "recyclable.json",
           "--bank")
        return
    models = ["mobilenet_v2", "mobilenet_v3_small"] if args.model == "all" else [args.model]
    for m in models:
        py("export.py", "--model", m, "--calib-dir", args.calib_dir, "--out-dir", MODELS)


def _triage_all(images, labels, taxonomy, out: Path, models, primary: str, abstain: bool = False) -> None:
    ptes = available_ptes(models)
    if not ptes:
        sys.exit(f"No .pte files for {models} in {MODELS}. Run: python tasks.py export")
    runs = []
    for m, v, p in ptes:
        d = out / f"{m}_{v}"
        a = ["--pte", p, "--images", images, "--taxonomy", taxonomy, "--out", d]
        if labels:
            a += ["--labels", labels]
        if abstain:
            a += ["--abstain"]
        py("run_triage.py", *a)
        runs.append(d)
    prim = out / primary
    if not prim.exists():
        prim = runs[-1]
    py("report.py", "--runs", *runs, "--primary", prim, "--out", out)
    print(f"\nDone. Open {out / 'results.md'} and the images in {out / 'annotated'}")


def _clip_ready(mode_name: str, taxonomy) -> tuple:
    """(ok, message): CLIP modes need text embeddings for this taxonomy."""
    import json
    p = ROOT / "modes" / f"{mode_name}.json" if not str(mode_name).endswith(".json") else Path(mode_name)
    if not p.exists():
        return False, f"mode {mode_name} not found"
    mode = json.loads(p.read_text())
    tax = Path(taxonomy)
    for b in mode["branches"]:
        if b.get("kind") == "clip":
            side = json.loads((ROOT / Path(b["pte"]).with_suffix(".json")).read_text())
            emb = tax.parent / "clip" / f"{tax.stem}__{side['clip_id']}.npz"
            if not emb.exists():
                return False, (f"no CLIP text embeddings for {tax.name} ({emb}). Create them with:\n"
                               f"    python scripts/new_taxonomy.py ... (new labels)  or\n"
                               f"    python scripts/clip_text.py --taxonomy {tax}   (laptop, edited prompts)")
            fs = tax.parent / "clip" / f"{tax.stem}__{side['clip_id']}__fewshot.npz"
            if b.get("fewshot") and not fs.exists():
                return False, (f"no few-shot example photos for {tax.name} ({fs}). Create them with:\n"
                               f"    python scripts/clip_fewshot.py build --images DIR --labels CSV --taxonomy {tax}")
            hd = tax.parent / "clip" / f"{tax.stem}__{side['clip_id']}__head.npz"
            if b.get("head") and not hd.exists():
                return False, (f"no trained classifier for {tax.name} ({hd}). Train it with:\n"
                               f"    python scripts/clip_head.py train --images DIR --labels CSV --taxonomy {tax}")
    return True, ""


def _run_modes(images, labels, taxonomy, out: Path, modes, abstain: bool) -> None:
    runs = []
    for m in modes:
        ok, msg = _clip_ready(m, taxonomy)
        if not ok:
            print(f"\nWARNING: skipping mode '{m}': {msg}\n", file=sys.stderr)
            continue
        d = out / Path(m).stem
        a = ["--mode", m, "--images", images, "--taxonomy", taxonomy, "--out", d]
        if labels:
            a += ["--labels", labels]
        if abstain:
            a += ["--abstain"]
        py("run_triage.py", *a)
        runs.append(d)
    if not runs:
        sys.exit("No mode could run (see warnings above).")
    py("report.py", "--runs", *runs, "--primary", runs[0], "--out", out)
    print(f"\nDone. Open {out / 'results.md'} and the images in {out / 'annotated'}")


def cmd_demo(args) -> None:
    if args.legacy:   # the original demo: every single-model .pte, REVIEW behaviour
        models = ["mobilenet_v2", "mobilenet_v3_small"]
        _triage_all(ROOT / "samples" / "images", ROOT / "samples" / "labels.csv",
                    ROOT / "taxonomies" / "wet_dry.json", ROOT / "outputs" / "demo_legacy",
                    models, f"{DEFAULT_MODEL}_int8", abstain=True)
        return
    _run_modes(ROOT / "samples" / "images", ROOT / "samples" / "labels.csv",
               ROOT / "taxonomies" / "wet_dry.json", ROOT / "outputs" / "demo", args.mode, args.abstain)


def cmd_triage(args) -> None:
    _run_modes(args.images, args.labels, args.taxonomy, Path(args.out), args.mode, args.abstain)


def cmd_slides(args) -> None:
    ensure_venv()
    if subprocess.call([str(vpy()), "-c", "import pptx"], stderr=subprocess.DEVNULL) != 0:
        try:
            run([vpy(), "-m", "pip", "install", "-r", ROOT / "requirements-slides.txt"])
        except subprocess.CalledProcessError:
            if not (ROOT / "wheels").is_dir():
                raise
            print("Online install failed -> installing python-pptx from ./wheels")
            run([vpy(), "-m", "pip", "install", "--no-index", "--find-links", ROOT / "wheels",
                 "-r", ROOT / "requirements-slides.txt"])
    if not args.results and not (ROOT / "outputs" / "demo" / "results.md").exists():
        print("No demo outputs yet -> running `tasks.py demo` first")
        cmd_demo(argparse.Namespace(mode=DEMO_MODES, abstain=False, legacy=False))
    extra = (["--results", args.results] if args.results else []) + (["--no-pdf"] if args.no_pdf else [])
    py("make_slides.py", *extra)


def cmd_benchmark(args) -> None:
    py("download_benchmark.py")
    for m in args.mode:
        for ls in ("wet_dry", "recyclable"):
            extra = ["--limit", str(args.limit)] if args.limit else []
            py("benchmark.py", "--mode", m, "--labelset", ls, "--split", args.split, *extra)
    if not args.limit:
        py("leaderboard.py")


def cmd_report(args) -> None:
    out = Path(args.out)
    runs = sorted(p for p in out.iterdir() if (p / "predictions.csv").exists())
    if not runs:
        sys.exit(f"No runs found in {out}. Run `python tasks.py demo` first.")
    prim = next((r for r in runs if r.name == "recommended"), None) or \
        next((r for r in runs if r.name == f"{DEFAULT_MODEL}_int8"), runs[-1])
    py("report.py", "--runs", *runs, "--primary", prim, "--out", out)


def cmd_web(args) -> None:
    extra = ["--port", str(args.port), "--taxonomy", args.taxonomy]
    if args.mode:
        extra += ["--mode", args.mode]
    if args.lan:
        extra += ["--lan"]
    if args.https:
        extra += ["--https"]
    extra += ["--engine", args.engine]
    try:
        py("web_app.py", *extra)
    except KeyboardInterrupt:
        pass


def cmd_test(args) -> None:
    ensure_venv()
    run([vpy(), "-m", "pytest", "-q", *args.pytest_args])


def cmd_doctor(args) -> None:
    print(f"OS        : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"this python: {sys.version.split()[0]} at {sys.executable}")
    print(f"git       : {shutil.which('git')}")
    print(f"gh        : {shutil.which('gh')}")
    print(f"venv      : {vpy()} exists={vpy().exists()}")
    if vpy().exists():
        sys.stdout.flush()
        subprocess.call([str(vpy()), "-c",
                         "import sys,platform,importlib.metadata as m;print('venv python:',sys.version.split()[0]);"
                         "[print(f'  {p:12s}', m.version(p)) for p in "
                         "('executorch','torch','torchvision','torchao','numpy','pillow','pytest') "
                         "if __import__('importlib.util').util.find_spec(p if p!='pillow' else 'PIL')]"])
    for m, v, p in available_ptes(["mobilenet_v2", "mobilenet_v3_small"]):
        print(f"model     : {p.relative_to(ROOT)}  {p.stat().st_size / 1e6:.2f} MB")


def cmd_all(args) -> None:
    cmd_setup(argparse.Namespace(pi=False, full=False, offline=False))
    cmd_test(argparse.Namespace(pytest_args=[]))
    cmd_demo(argparse.Namespace(mode=DEMO_MODES, abstain=False, legacy=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("setup", help="create .venv and install requirements")
    s.add_argument("--pi", action="store_true", help="use requirements-pi.txt (auto on Linux aarch64)")
    s.add_argument("--full", action="store_true", help="force full requirements.txt even on aarch64")
    s.add_argument("--offline", action="store_true", help="install only from ./wheels (no internet)")
    s.set_defaults(fn=cmd_setup)

    s = sub.add_parser("export", help="export FP32 + INT8 .pte files (laptop only)")
    s.add_argument("--model", default="all", choices=["all", "clip", *EXPORTABLE])
    s.add_argument("--calib-dir", default=str(ROOT / "calib"))
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("demo", help="run the recommended + fast modes on samples/ -> outputs/demo/results.md")
    s.add_argument("--mode", nargs="+", default=DEMO_MODES, help="modes to run (first = primary)")
    s.add_argument("--abstain", action="store_true", help="REVIEW instead of the best category when unsure")
    s.add_argument("--legacy", action="store_true", help="original 4-model demo -> outputs/demo_legacy")
    s.set_defaults(fn=cmd_demo)

    s = sub.add_parser("triage", help="run on your own image folder (e.g. organiser images)")
    s.add_argument("--images", required=True)
    s.add_argument("--labels", default=None, help="CSV with filename,label (optional)")
    s.add_argument("--taxonomy", default=str(ROOT / "taxonomies" / "wet_dry.json"))
    s.add_argument("--out", default=str(ROOT / "outputs" / "day"))
    s.add_argument("--mode", nargs="+", default=DEFAULT_MODES,
                   help="recommended (default), accurate (zero-shot CLIP, slower), fast (MobileNetV2 INT8 fallback)")
    s.add_argument("--abstain", action="store_true", help="REVIEW instead of the best category when unsure")
    s.set_defaults(fn=cmd_triage)

    s = sub.add_parser("benchmark", help="honest benchmark on the RealWaste/TrashNet splits")
    s.add_argument("--mode", nargs="+", default=DEFAULT_MODES)
    s.add_argument("--split", default="test", choices=["tune", "test"])
    s.add_argument("--limit", type=int, default=None, help="N images per label (quick check)")
    s.set_defaults(fn=cmd_benchmark)

    s = sub.add_parser("slides", help="build slides/dry_bin_guard.pptx + .pdf + SPEAKER_SCRIPT.md")
    s.add_argument("--results", default=None,
                   help="results folder from triage (e.g. outputs/pi_run); default: outputs/demo (laptop/CI)")
    s.add_argument("--no-pdf", action="store_true")
    s.set_defaults(fn=cmd_slides)

    s = sub.add_parser("report", help="regenerate results.md from existing runs")
    s.add_argument("--out", default=str(ROOT / "outputs" / "demo"))
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("web", help="live web app (camera + image upload) for demos")
    s.add_argument("--lan", action="store_true", help="reachable from other devices, over HTTPS (camera needs it)")
    s.add_argument("--https", action="store_true", help="HTTPS on this machine only")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--mode", default=None, help="default mode (default: best one that is ready)")
    s.add_argument("--taxonomy", default="wet_dry", help="default label set (name in taxonomies/)")
    s.add_argument("--engine", choices=["auto", "cpp", "python"], default="auto",
                   help="cpp: C++ runner, no PyTorch (~120 MB instead of ~285 MB); auto: cpp if built")
    s.set_defaults(fn=cmd_web)

    s = sub.add_parser("test", help="run pytest")
    s.add_argument("pytest_args", nargs="*")
    s.set_defaults(fn=cmd_test)

    sub.add_parser("doctor", help="print environment info").set_defaults(fn=cmd_doctor)
    sub.add_parser("all", help="setup + test + demo").set_defaults(fn=cmd_all)

    args = ap.parse_args()
    try:
        args.fn(args)
    except subprocess.CalledProcessError as e:
        sys.exit(f"\nFAILED (exit {e.returncode}): {' '.join(map(str, e.cmd))}\n"
                 "See README.md -> Troubleshooting.")


if __name__ == "__main__":
    main()
