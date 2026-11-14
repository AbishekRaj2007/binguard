"""Run .pte models through the C++ runner (cpp/build/drybin_runner --serve) instead of the Python runtime.

The ExecuTorch Python runtime imports PyTorch (~160 MB of RAM) just to pass tensors in. This engine keeps
one small C++ process per model (same .pte, same XNNPACK kernels, bit-identical outputs) and talks to it
over a pipe, so the Python side needs only NumPy + Pillow. Same interface as pipeline.LoadedModel:

    Pipeline(mode, tax, loader=cpp_engine.load_model)

Protocol: see serve() in cpp/drybin_runner.cpp.
"""
from __future__ import annotations

import atexit
import struct
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .pipeline import ROOT, ModeError, model_meta
from .preprocess import PreprocessSpec

BIN = ROOT / "cpp" / "build" / ("drybin_runner.exe" if sys.platform == "win32" else "drybin_runner")
_LIVE: list["CppModel"] = []


def available() -> bool:
    return BIN.exists()


class _Died(RuntimeError):
    """The C++ process is gone (crashed, killed, or answered garbage)."""


def _start(pte: Path, spec: PreprocessSpec) -> subprocess.Popen:
    proc = subprocess.Popen([str(BIN), "--serve", str(pte), "--size", str(spec.crop)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    if proc.stdout.read(4) != b"DBOK":
        proc.kill()
        raise ModeError(f"C++ runner could not load {pte.name} (exit code {proc.poll()})")
    return proc


@dataclass
class CppModel:
    pte: Path
    meta: dict
    spec: PreprocessSpec
    size_bytes: int
    proc: subprocess.Popen = field(repr=False)
    peak_rss_mb: float = 0.0
    restarts: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def run(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """Run one input. If the C++ process has died, start a new one and retry once (demo-safe)."""
        data = np.ascontiguousarray(x, dtype=np.float32).ravel()
        with self._lock:
            try:
                status, ms, peak, out = self._exchange(data)
            except _Died as first:
                try:
                    self.proc.kill()
                except OSError:
                    pass
                self.proc = _start(self.pte, self.spec)
                self.restarts += 1
                print(f"[cpp_engine] {self.pte.name}: runner had stopped ({first}); restarted it", file=sys.stderr)
                status, ms, peak, out = self._exchange(data)
        if status != 0:   # the process is fine, the request was bad (e.g. wrong input size)
            raise RuntimeError(f"C++ runner for {self.pte.name} failed (status {status}); see its stderr")
        self.peak_rss_mb = max(self.peak_rss_mb, peak)
        return out.astype(np.float64), ms

    def _exchange(self, data: np.ndarray):
        try:
            self.proc.stdin.write(b"DBRQ" + struct.pack("<i", data.size) + data.tobytes())
            self.proc.stdin.flush()
            head = self._read(4 + 24)
            if head[:4] != b"DBRS":
                raise _Died("bad response")
            status, ms, peak, m = struct.unpack("<iddi", head[4:])
            out = np.frombuffer(self._read(4 * m), dtype=np.float32) if m else np.zeros(0, np.float32)
        except (BrokenPipeError, OSError, ValueError) as e:
            raise _Died(str(e) or type(e).__name__) from None
        return status, ms, peak, out

    def _read(self, n: int) -> bytes:
        buf = self.proc.stdout.read(n)
        if buf is None or len(buf) != n:
            raise _Died(f"exited with code {self.proc.poll()}")
        return buf

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"DBRQ" + struct.pack("<i", 0))
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
        if self in _LIVE:
            _LIVE.remove(self)


def load_model(pte: Path) -> CppModel:
    if not BIN.exists():
        raise ModeError(f"{BIN} not built; run: bash cpp/build.sh")
    if not pte.exists():
        raise ModeError(f"model file {pte} not found")
    meta = model_meta(pte)
    spec = PreprocessSpec.from_dict(meta.get("preprocess"))
    m = CppModel(pte, meta, spec, pte.stat().st_size, _start(pte, spec))
    _LIVE.append(m)
    return m


def engine_peak_rss_mb() -> float:
    """Sum of the peak RAM of every live C++ model process."""
    return sum(m.peak_rss_mb for m in _LIVE)


@atexit.register
def _close_all() -> None:
    for m in list(_LIVE):
        m.close()
