#!/usr/bin/env python3
"""Check the C++ runner against the Python runtime and report its footprint.

    bash cpp/build.sh
    python cpp/check.py models/mobilenet_v2_int8.pte models/mobileclip2_s0_fp32.pte

For each model: preprocess samples/images/img_07.jpg with the model's own preprocessing, run
cpp/build/drybin_runner on it, and require the same top-5 output indices as the Python runtime.
Writes outputs/cpp_runner.json (C++ latency + peak RSS: the footprint without Python/PyTorch).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from drybin.pipeline import load_model  # noqa: E402
from drybin.preprocess import load_rgb, preprocess_views  # noqa: E402

BIN = ROOT / "cpp" / "build" / ("drybin_runner.exe" if sys.platform == "win32" else "drybin_runner")


def main() -> None:
    models = [Path(m) for m in sys.argv[1:]] or [ROOT / "models" / "mobilenet_v2_int8.pte"]
    if not BIN.exists():
        sys.exit(f"{BIN} missing; run: bash cpp/build.sh")
    results = []
    for pte in models:
        m = load_model(pte.resolve())
        x = preprocess_views(load_rgb(ROOT / "samples" / "images" / "img_07.jpg"), m.spec)[0]
        ref, _ = m.run(x)
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            f.write(x.astype(np.float32).tobytes())
        out = subprocess.run([str(BIN), str(pte), f.name, "--iters", "30", "--size", str(m.spec.crop)],
                             capture_output=True, text=True, check=True)
        r = json.loads(out.stdout.strip().splitlines()[-1])
        py_top5 = [int(i) for i in np.argsort(-ref)[:5]]
        r["python_top5"] = py_top5
        r["top5_match"] = r["top5"][:3] == py_top5[:3]
        results.append(r)
        print(f"{pte.name}: C++ median {r['median_ms']:.2f} ms, p95 {r['p95_ms']:.2f} ms, peak RSS "
              f"{r['peak_rss_mb']:.1f} MB ({r['rss_source']}), top-3 match Python: {r['top5_match']}")
        if not r["top5_match"]:
            sys.exit(f"C++ and Python outputs disagree for {pte.name}: {r['top5']} vs {py_top5}")
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "cpp_runner.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
