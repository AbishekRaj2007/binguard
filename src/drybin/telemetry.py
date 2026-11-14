"""Telemetry helpers shared by run_triage.py and benchmark.py (memory, platform, labels CSV)."""
from __future__ import annotations

import csv
import os
import platform
import sys
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- memory
def read_vm(key: str) -> float | None:
    """VmHWM (peak RSS) / VmRSS in MB from /proc (Linux, incl. Raspberry Pi OS)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def peak_rss_mb() -> tuple[float | None, str]:
    v = read_vm("VmHWM")
    if v is not None:
        return v, "VmHWM (/proc/self/status)"
    try:
        import resource  # not available on Windows
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes, Linux/BSD report kilobytes
        return (r / 1e6 if sys.platform == "darwin" else r / 1024.0), "getrusage ru_maxrss"
    except Exception:  # Windows has no `resource` with ru_maxrss
        return None, "unavailable"


def current_rss_mb() -> float | None:
    v = read_vm("VmRSS")
    if v is not None:
        return v
    try:
        import psutil  # optional
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return None


# ----------------------------------------------------------------------------- labels
def read_labels(path: Path) -> dict[str, str]:
    """CSV with filename,label (header optional, extra columns ignored)."""
    out: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 2 or not row[0].strip() or row[0].strip().startswith("#"):
                continue
            name, label = row[0].strip(), row[1].strip()
            if name.lower() in ("filename", "file", "image", "img", "name"):
                continue
            out[Path(name).name] = label
    return out


def platform_info() -> dict:
    info = {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "python": platform.python_version(), "cpu_count": os.cpu_count()}
    try:
        info["device_model"] = Path("/proc/device-tree/model").read_text().strip("\x00\n")
    except OSError:
        pass
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                info["mem_total_mb"] = round(int(line.split()[1]) / 1024)
    except OSError:
        pass
    try:
        info["cpu_governor"] = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        pass
    if sys.platform == "darwin":
        import subprocess
        try:
            info["cpu_brand"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                               capture_output=True, text=True).stdout.strip()
        except OSError:
            pass
    return info


def pct(values, q) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else float("nan")
