#!/usr/bin/env python3
"""Dry-Bin Guard live web app: camera + image upload, classified on this machine with ExecuTorch.

    python scripts/web_app.py                      # http://localhost:8000 (this machine only)
    python scripts/web_app.py --lan                # also reachable from other devices, over HTTPS
    python tasks.py web [--lan]                    # same, via the task runner

Fully offline: Python standard library only (no Flask / FastAPI), no CDN, no cloud. Models run in the
ExecuTorch C++ runner when it is built (`bash cpp/build.sh`; no PyTorch, about 110 MB RAM in total with
CLIP, bit-identical outputs), otherwise in the ExecuTorch Python runtime (imports PyTorch, about 280 MB). The browser sends a
JPEG (a camera frame or an uploaded photo) to POST /api/classify; the server runs the same Pipeline as
scripts/run_triage.py and returns the decision as JSON.

Browsers only allow the camera on a "secure" page: http://localhost works, but another device (a judge's
laptop or phone opening the Pi's address) needs HTTPS. --lan therefore serves HTTPS with a self-signed
certificate (made once with `openssl`, kept in .cache/web/). The browser shows a warning the first time:
choose "Advanced" -> "Proceed".

Endpoints:
    GET  /                      the app (web/index.html, app.js, style.css)
    GET  /api/info              modes, taxonomies, which combinations are ready, device info
    POST /api/classify?mode=M&taxonomy=T     body = image bytes (JPEG/PNG/...)  -> result JSON
    POST /api/feedback?taxonomy=T&key=K&label=L   body = image: save a checked photo with its true label
    POST /api/feedback/remove?taxonomy=T&key=K    forget one saved photo (the mark was taken back)
    POST /api/learn?taxonomy=T                    add the saved photos to the few-shot example set
    POST /api/learn/reset?taxonomy=T              delete the saved photos and the learned example set
    POST /api/new-item?taxonomy=T&key=K&label=L&name=N  save a human-reported new item for review

Learning from corrections: every photo marked right or wrong in the app is saved with its true label in
feedback/<taxonomy>/ (images/ + labels.csv, the same format `scripts/clip_fewshot.py build --images
--labels` reads). "Teach" embeds them with CLIP and writes the committed example set PLUS them to
feedback/<taxonomy>/<taxonomy>__<clip_id>__fewshot.npz, which the "Accurate + examples" mode then uses.
No network weights change and the committed files in taxonomies/clip/ are never touched; reset = delete.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import _bootstrap

_bootstrap.ensure(("numpy", "PIL"))     # torch + executorch only for --engine python (imported lazily)

import numpy as np  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

from drybin.mapper import TaxonomyError, load_taxonomy  # noqa: E402
from drybin.pipeline import (ModeError, Pipeline, clip_embeddings_path, fewshot_path, head_path,  # noqa: E402
                             load_mode, model_meta, resolve)
from drybin.preprocess import load_rgb, preprocess_views  # noqa: E402
from drybin.telemetry import read_labels  # noqa: E402
from drybin import cpp_engine  # noqa: E402
from drybin.pipeline import load_model as python_load_model  # noqa: E402
from drybin.telemetry import current_rss_mb, peak_rss_mb, platform_info  # noqa: E402

ROOT = _bootstrap.ROOT
WEB = ROOT / "web"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/index.html": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
MODE_ORDER = ["accurate_fewshot", "accurate_trained", "accurate", "recommended", "fast"]
MAX_UPLOAD = 20 * 1024 * 1024
FEEDBACK = ROOT / "feedback"
KEY_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


# ----------------------------------------------------------------------------------------------- app
def list_modes() -> list[str]:
    names = [p.stem for p in sorted((ROOT / "modes").glob("*.json"))]
    return sorted(names, key=lambda n: (MODE_ORDER.index(n) if n in MODE_ORDER else 99, n))


def list_taxonomies() -> list[str]:
    out = []
    for p in sorted((ROOT / "taxonomies").glob("*.json")):
        try:
            load_taxonomy(p)
            out.append(p.stem)
        except (TaxonomyError, KeyError, ValueError):
            pass   # groups.json and anything else that is not a taxonomy
    first = ["wet_dry", "recyclable"]
    return sorted(out, key=lambda t: (first.index(t) if t in first else len(first), t))


def learned_path(tax, clip_id: str, root: Path = FEEDBACK) -> Path:
    """Few-shot set = committed examples + the user's checked photos (written by App.learn)."""
    return root / tax.name / f"{tax.name}__{clip_id}__fewshot.npz"


def fewshot_clip_pte() -> Path:
    """The CLIP model the few-shot mode uses (its examples must be embedded with the same model)."""
    for m in list_modes():
        for b in load_mode(m)["branches"]:
            if b.get("kind") == "clip" and b.get("fewshot"):
                return resolve(b["pte"]).resolve()
    raise ModeError("no mode with a few-shot CLIP branch in modes/")


def mode_missing(mode: dict, tax, feedback_root: Path = FEEDBACK) -> str:
    """'' if the mode can run with this taxonomy, else what is missing (without loading any model)."""
    for b in mode["branches"]:
        if b.get("kind") != "clip":
            continue
        clip_id = model_meta(resolve(b["pte"])).get("clip_id", "")
        if not clip_embeddings_path(tax, clip_id).exists():
            return f"no CLIP text embeddings for {tax.name} (scripts/new_taxonomy.py or clip_text.py)"
        if (b.get("fewshot") and not fewshot_path(tax, clip_id).exists()
                and not learned_path(tax, clip_id, feedback_root).exists()):
            return f"no few-shot example photos for {tax.name} (scripts/clip_fewshot.py build)"
        if b.get("head") and not head_path(tax, clip_id).exists():
            return f"no trained classifier for {tax.name} (scripts/clip_head.py train)"
    return ""


def decided_by(mode: dict) -> str:
    """Plain-words description of what picks the category in this mode (shown in the app)."""
    kinds = []
    for b in mode["branches"]:
        if b.get("kind") == "imagenet":
            kinds.append("rules file (ImageNet classes)")
        elif b.get("head") and float(b["head"].get("alpha", 1.0)) >= 1.0:
            kinds.append("trained classifier")
        elif b.get("head"):
            kinds.append("trained classifier + rules file")
        elif b.get("fewshot"):
            kinds.append("rules file + example photos")
        else:
            kinds.append("rules file (CLIP descriptions)")
    return " + ".join(dict.fromkeys(kinds))


ENGINES = {"cpp": "ExecuTorch C++ runtime (no PyTorch)", "python": "ExecuTorch Python runtime (+ PyTorch)"}


def memory(engine: str) -> dict:
    """Peak RAM so far: this server process, plus (C++ engine) each live model process, like benchmark.json."""
    peak, src = peak_rss_mb()
    now = current_rss_mb()
    eng = cpp_engine.engine_peak_rss_mb() if engine == "cpp" else 0.0
    total = (peak or 0.0) + eng
    return {"peak_rss_mb": round(total, 1) if total else None, "app_rss_mb": round(peak, 1) if peak else None,
            "engine_rss_mb": round(eng, 1) if engine == "cpp" else None,
            "rss_now_mb": round(now + eng, 1) if now else None, "rss_source": src}


def first_sentence(text: str) -> str:
    text = (text or "").strip()
    return text.split(". ")[0].rstrip(".") + "." if text else ""


class App:
    def __init__(self, default_mode: str, default_taxonomy: str, engine: str = "python",
                 feedback_root: Path = FEEDBACK):
        if engine not in ENGINES:
            raise ValueError(f"engine must be one of {list(ENGINES)}")
        self.default_mode, self.default_taxonomy, self.engine = default_mode, default_taxonomy, engine
        self.feedback_root = Path(feedback_root)
        self.pipes: dict[tuple[str, str], Pipeline] = {}
        self.models: dict[Path, object] = {}   # shared between modes that use the same .pte
        self.lock = threading.Lock()          # one inference at a time (the runtime is not re-entrant)
        self.started = time.time()
        self.count = 0

    def info(self) -> dict:
        modes = {m: load_mode(m) for m in list_modes()}
        taxes = {t: load_taxonomy(ROOT / "taxonomies" / f"{t}.json") for t in list_taxonomies()}
        ready = {t: {m: mode_missing(spec, tax, self.feedback_root) for m, spec in modes.items()}
                 for t, tax in taxes.items()}
        dev = platform_info()
        return {
            "modes": [{"name": m, "description": spec.get("description", ""),
                       "summary": first_sentence(spec.get("description", "")),
                       "models": [Path(x["pte"]).name for b in spec["branches"]
                                  for x in (b.get("models") or [b])]} for m, spec in modes.items()],
            "taxonomies": [{"name": t, "labels": tax.labels} for t, tax in taxes.items()],
            "missing": ready,
            "default_mode": self.default_mode, "default_taxonomy": self.default_taxonomy,
            "device": {"name": dev.get("device_model") or dev.get("cpu_brand") or f"{dev['system']} {dev['machine']}",
                       "system": f"{dev['system']} {dev['machine']}", "cpus": dev.get("cpu_count"),
                       "python": dev.get("python")},
            "classified": self.count,
            "feedback": {t: self.feedback_status(t) for t in taxes},
            "engine": self.engine, "engine_label": ENGINES[self.engine],
            "engines": {"python": True, "cpp": cpp_engine.available()},
        }

    def switch_engine(self, engine: str) -> dict:
        if engine not in ENGINES:
            raise ValueError(f"unknown runtime {engine!r}")
        if engine == "cpp" and not cpp_engine.available():
            raise ValueError("C++ runner is not built; run bash cpp/build.sh on this device")
        with self.lock:
            if engine != self.engine:
                for model in self.models.values():
                    close = getattr(model, "close", None)
                    if close:
                        close()
                self.models.clear()
                self.pipes.clear()
                self.engine = engine
        return self.info()

    def pipeline(self, mode: str, taxonomy: str) -> Pipeline:
        key = (mode, taxonomy)
        if key not in self.pipes:
            if mode not in list_modes():
                raise ModeError(f"unknown mode {mode!r}")
            if taxonomy not in list_taxonomies():
                raise ModeError(f"unknown taxonomy {taxonomy!r}")
            tax = load_taxonomy(ROOT / "taxonomies" / f"{taxonomy}.json")
            spec = load_mode(mode)
            why = mode_missing(spec, tax, self.feedback_root)
            if why:
                raise ModeError(f"mode {mode} cannot run with {taxonomy}: {why}")
            pipe = Pipeline(mode, tax, loader=self._load, fewshot_file=self._learned_file(spec, tax))
            if self.engine == "cpp":
                # one mode loaded at a time: stop model processes the new mode does not use (~0.2 s to reload)
                keep = {m.pte for m in pipe.models}
                for p in [p for p in self.models if p not in keep]:
                    self.models.pop(p).close()
                self.pipes = {}
            pipe.warmup(3)
            self.pipes[key] = pipe
        return self.pipes[key]

    def _learned_file(self, spec: dict, tax):
        """The learned example set for this mode's few-shot branch, if the user has taught one."""
        for b in spec["branches"]:
            if b.get("kind") == "clip" and b.get("fewshot"):
                p = learned_path(tax, model_meta(resolve(b["pte"])).get("clip_id", ""), self.feedback_root)
                return p if p.exists() else None
        return None

    def _load(self, pte: Path):
        if pte not in self.models:
            self.models[pte] = cpp_engine.load_model(pte) if self.engine == "cpp" else python_load_model(pte)
        return self.models[pte]

    def classify(self, data: bytes, mode: str, taxonomy: str) -> dict:
        try:
            Image.open(io.BytesIO(data)).verify()
        except (UnidentifiedImageError, OSError, SyntaxError) as e:
            raise ValueError(f"not an image: {e}") from None
        t0 = time.perf_counter()
        with self.lock:
            pipe = self.pipeline(mode, taxonomy)
            load_ms = (time.perf_counter() - t0) * 1000
            r = pipe.classify(io.BytesIO(data))
            self.count += 1
        total = (time.perf_counter() - t0) * 1000
        return {
            "label": r.label, "best_category": r.best_category, "low_confidence": r.low_confidence,
            "reason": r.reason, "confidence": round(r.confidence, 4), "margin": round(r.margin, 4),
            "scores": {k: round(v, 4) for k, v in r.scores.items()}, "labels": pipe.tax.labels,
            "topk": [[str(n), round(float(p), 4)] for n, p in r.topk[:5]],
            "unmapped_mass": round(r.unmapped_mass, 4),
            "infer_ms": round(r.infer_ms, 2), "preprocess_ms": round(r.preprocess_ms, 2),
            "server_ms": round(total, 2), "model_load_ms": round(load_ms, 1) if load_ms > 50 else 0,
            "mode": pipe.name, "taxonomy": taxonomy, "models": [m.pte.name for m in pipe.models],
            "decided_by": decided_by(pipe.mode), "tau_conf": pipe.tau_conf, "tau_margin": pipe.tau_margin,
            "model_size_mb": round(pipe.size_bytes / 1e6, 1),
            **memory(self.engine), "models_loaded": len(self.models), "engine": self.engine,
        }


    # -------------------------------------------------------------------------------- feedback
    def _tax(self, taxonomy: str):
        if taxonomy not in list_taxonomies():
            raise ModeError(f"unknown taxonomy {taxonomy!r}")
        return load_taxonomy(ROOT / "taxonomies" / f"{taxonomy}.json")

    def _fb_dir(self, taxonomy: str) -> Path:
        return self.feedback_root / taxonomy

    def _fb_labels(self, taxonomy: str) -> dict[str, str]:
        p = self._fb_dir(taxonomy) / "labels.csv"
        return read_labels(p) if p.exists() else {}

    def _proposals(self, taxonomy: str) -> list[dict]:
        path = self._fb_dir(taxonomy) / "proposals.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def _write_proposals(self, taxonomy: str, proposals: list[dict]) -> None:
        d = self._fb_dir(taxonomy)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "proposals.json.tmp"
        tmp.write_text(json.dumps(proposals, indent=2) + "\n", encoding="utf-8")
        tmp.replace(d / "proposals.json")

    def _fb_write(self, taxonomy: str, labels: dict[str, str]) -> None:
        d = self._fb_dir(taxonomy)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "labels.csv.tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["filename", "label"])
            w.writerows(sorted(labels.items()))
        tmp.replace(d / "labels.csv")

    def feedback_status(self, taxonomy: str) -> dict:
        labels = self._fb_labels(taxonomy)
        counts: dict[str, int] = {}
        for lab in labels.values():
            counts[lab] = counts.get(lab, 0) + 1
        learned, learned_files = 0, set()
        try:
            p = learned_path(self._tax(taxonomy), model_meta(fewshot_clip_pte()).get("clip_id", ""),
                             self.feedback_root)
            if p.exists():
                z = np.load(p, allow_pickle=False)
                learned_files = {str(f)[len("feedback/"):] for f in z["files"] if str(f).startswith("feedback/")}
                learned = len(learned_files)
        except (ModeError, OSError, KeyError, ValueError):
            pass
        return {"saved": len(labels), "counts": counts, "learned": learned,
                "pending": len(set(labels) - learned_files) + len(learned_files - set(labels)),
                "new_items_pending": sum(p["status"] == "pending" for p in self._proposals(taxonomy))}

    def save_feedback(self, data: bytes, taxonomy: str, key: str, label: str) -> dict:
        tax = self._tax(taxonomy)
        if not KEY_RE.match(key or ""):
            raise ValueError("key must be 8-64 letters, digits, - or _")
        canon = tax.canonical(label or "")
        if canon is None:
            raise ValueError(f"label {label!r} is not one of {tax.labels}")
        try:
            Image.open(io.BytesIO(data)).verify()
        except (UnidentifiedImageError, OSError, SyntaxError) as e:
            raise ValueError(f"not an image: {e}") from None
        with self.lock:
            img_dir = self._fb_dir(taxonomy) / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            name = f"{key}.jpg"
            (img_dir / name).write_bytes(data)
            labels = self._fb_labels(taxonomy)
            labels[name] = canon
            self._fb_write(taxonomy, labels)
            proposals = self._proposals(taxonomy)
            for proposal in proposals:
                if proposal["key"] == key and proposal["status"] == "pending":
                    proposal["label"] = canon
                    self._write_proposals(taxonomy, proposals)
                    break
        return self.feedback_status(taxonomy)

    def report_new_item(self, data: bytes, taxonomy: str, key: str, label: str, name: str) -> dict:
        tax = self._tax(taxonomy)
        name = " ".join((name or "").split())
        if not 2 <= len(name) <= 80 or any(ord(c) < 32 for c in name):
            raise ValueError("item name must be 2-80 printable characters")
        if not KEY_RE.fullmatch(key or ""):
            raise ValueError("invalid photo key")
        canon = tax.canonical(label or "")
        if canon is None:
            raise ValueError(f"label {label!r} is not one of {tax.labels}")
        try:
            Image.open(io.BytesIO(data)).verify()
        except (UnidentifiedImageError, OSError, SyntaxError) as e:
            raise ValueError(f"not an image: {e}") from None
        with self.lock:
            d = self._fb_dir(taxonomy)
            (d / "images").mkdir(parents=True, exist_ok=True)
            filename = f"{key}.jpg"
            (d / "images" / filename).write_bytes(data)
            labels = self._fb_labels(taxonomy)
            labels[filename] = canon
            self._fb_write(taxonomy, labels)
            proposals = [p for p in self._proposals(taxonomy) if p["key"] != key]
            proposals.append({"key": key, "name": name, "label": canon, "status": "pending",
                              "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            self._write_proposals(taxonomy, proposals)
        return self.feedback_status(taxonomy)

    def remove_feedback(self, taxonomy: str, key: str) -> dict:
        self._tax(taxonomy)
        if not KEY_RE.match(key or ""):
            raise ValueError("key must be 8-64 letters, digits, - or _")
        with self.lock:
            name = f"{key}.jpg"
            labels = self._fb_labels(taxonomy)
            if labels.pop(name, None) is not None:
                self._fb_write(taxonomy, labels)
            (self._fb_dir(taxonomy) / "images" / name).unlink(missing_ok=True)
            self._write_proposals(taxonomy, [p for p in self._proposals(taxonomy) if p["key"] != key])
        return self.feedback_status(taxonomy)

    def learn(self, taxonomy: str) -> dict:
        """Committed example set + every saved photo -> feedback/<taxonomy>/..._fewshot.npz (seconds)."""
        tax = self._tax(taxonomy)
        t0 = time.perf_counter()
        pte = fewshot_clip_pte()
        clip_id = model_meta(pte).get("clip_id", "")
        d = self._fb_dir(taxonomy)
        with self.lock:
            labels = {n: l for n, l in self._fb_labels(taxonomy).items() if (d / "images" / n).exists()}
            # CLIP embeddings of the saved photos, cached (a photo's file never changes under its key)
            cache_p = d / f"embeddings__{clip_id}.npz"
            cache: dict[str, np.ndarray] = {}
            if cache_p.exists():
                z = np.load(cache_p, allow_pickle=False)
                cache = {str(f): e for f, e in zip(z["files"], z["emb"])}
            new = [n for n in labels if n not in cache]
            if new:
                m = self._load(pte)
                for n in new:
                    y, _ = m.run(preprocess_views(load_rgb(d / "images" / n), m.spec, ("orig",))[0])
                    y = np.asarray(y, np.float64).ravel()
                    cache[n] = (y / np.linalg.norm(y)).astype(np.float32)
            cache = {n: e for n, e in cache.items() if n in labels}
            if cache:
                np.savez_compressed(cache_p, files=np.array(list(cache)), emb=np.stack(list(cache.values())))

            embs, idx, files = [], [], []
            base_p = fewshot_path(tax, clip_id)
            base_n = 0
            if base_p.exists():
                z = np.load(base_p, allow_pickle=False)
                if [str(x) for x in z["labels"]] != list(tax.labels):
                    raise ModeError(f"{base_p} was made for other labels; rebuild it with scripts/clip_fewshot.py")
                embs.append(z["emb"].astype(np.float32))
                idx.extend(int(i) for i in z["label_idx"])
                files.extend(str(f) for f in z["files"])
                base_n = len(z["files"])
            names = sorted(cache)
            if names:
                embs.append(np.stack([cache[n] for n in names]))
                idx.extend(tax.labels.index(labels[n]) for n in names)
                files.extend(f"feedback/{n}" for n in names)
            out = learned_path(tax, clip_id, self.feedback_root)
            if not names:
                out.unlink(missing_ok=True)     # nothing of the user's left: back to the committed set
            else:
                missing = [l for i, l in enumerate(tax.labels) if i not in idx]
                if missing:
                    raise ValueError(f"no example photos yet for {missing}: check at least one photo of each "
                                     f"category first (there is no committed example set for {taxonomy})")
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out, emb=np.concatenate(embs).astype(np.float16), label_idx=np.array(idx),
                                    labels=np.array(tax.labels), files=np.array(files),
                                    source=np.array(f"{base_p.name if base_n else 'no committed set'} "
                                                    f"+ {len(names)} photos checked in the web app"))
            self.pipes = {k: v for k, v in self.pipes.items() if k[1] != taxonomy}   # reload with new set
        st = self.feedback_status(taxonomy)
        return {**st, "base_examples": base_n, "new_embedded": len(new),
                "ms": round((time.perf_counter() - t0) * 1000, 1)}

    def reset_learning(self, taxonomy: str) -> dict:
        self._tax(taxonomy)
        with self.lock:
            shutil.rmtree(self._fb_dir(taxonomy), ignore_errors=True)
            self.pipes = {k: v for k, v in self.pipes.items() if k[1] != taxonomy}
        return self.feedback_status(taxonomy)


# ------------------------------------------------------------------------------------------- server
def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "DryBinGuard/1.0"

        def log_message(self, fmt, *args):   # quiet: one line per classification is printed instead
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/info":
                return self._json(200, app.info())
            if path in STATIC:
                name, ctype = STATIC[path]
                return self._send(200, (WEB / name).read_bytes(), ctype)
            self._json(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            arg = lambda k, d="": q.get(k, [d])[0]   # noqa: E731
            simple = {"/api/engine": lambda: app.switch_engine(arg("engine")),
                      "/api/feedback/remove": lambda: app.remove_feedback(arg("taxonomy"), arg("key")),
                      "/api/learn": lambda: app.learn(arg("taxonomy")),
                      "/api/learn/reset": lambda: app.reset_learning(arg("taxonomy"))}
            if u.path in simple:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    res = simple[u.path]()
                except ValueError as e:
                    return self._json(400, {"error": str(e)})
                except Exception as e:      # noqa: BLE001
                    return self._json(500, {"error": f"{type(e).__name__}: {e}"})
                if u.path != "/api/feedback/remove":
                    print(f"{time.strftime('%H:%M:%S')}  {u.path} {arg('taxonomy')}: {res}", flush=True)
                return self._json(200, res)
            if u.path not in ("/api/classify", "/api/feedback", "/api/new-item"):
                return self._json(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_UPLOAD:
                return self._json(413 if n else 400, {"error": f"send 1 byte .. {MAX_UPLOAD // 2**20} MB of image data"})
            data = self.rfile.read(n)
            if u.path == "/api/feedback":
                try:
                    return self._json(200, app.save_feedback(data, arg("taxonomy"), arg("key"), arg("label")))
                except ValueError as e:
                    return self._json(400, {"error": str(e)})
                except Exception as e:      # noqa: BLE001
                    return self._json(500, {"error": f"{type(e).__name__}: {e}"})
            if u.path == "/api/new-item":
                try:
                    return self._json(200, app.report_new_item(data, arg("taxonomy"), arg("key"),
                                                               arg("label"), arg("name")))
                except ValueError as e:
                    return self._json(400, {"error": str(e)})
                except Exception as e:  # noqa: BLE001
                    return self._json(500, {"error": f"{type(e).__name__}: {e}"})
            mode = q.get("mode", [app.default_mode])[0]
            taxonomy = q.get("taxonomy", [app.default_taxonomy])[0]
            try:
                res = app.classify(data, mode, taxonomy)
            except ValueError as e:     # bad image, unknown or unready mode (ModeError is a ValueError)
                return self._json(400, {"error": str(e)})
            except Exception as e:      # noqa: BLE001 - report, keep serving
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})
            print(f"{time.strftime('%H:%M:%S')}  {res['mode']:16s} {res['taxonomy']:10s} -> {res['label']:15s} "
                  f"{100 * res['confidence']:5.1f}%{'  (unsure)' if res['low_confidence'] else ''}  "
                  f"{res['infer_ms']:.1f} ms", flush=True)
            self._json(200, res)

    return Handler


def lan_ip() -> str:
    try:   # UDP "connect" sends nothing; it only picks the outgoing interface
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def self_signed_context(host_ip: str) -> ssl.SSLContext:
    d = ROOT / ".cache" / "web"
    cert, key = d / "cert.pem", d / "key.pem"
    if not (cert.exists() and key.exists()):
        d.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                            "-subj", "/CN=Dry-Bin Guard (local)", "-keyout", str(key), "-out", str(cert),
                            "-addext", f"subjectAltName=DNS:localhost,DNS:raspberrypi.local,IP:127.0.0.1,IP:{host_ip}"],
                           check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError) as e:
            sys.exit(f"could not create a self-signed certificate with openssl ({e}). Install openssl, "
                     "or run without --lan and open http://localhost on this machine.")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    return ctx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lan", action="store_true",
                    help="listen on the network (0.0.0.0) over HTTPS so other devices can use their camera")
    ap.add_argument("--host", help="interface to bind (default 127.0.0.1, or 0.0.0.0 with --lan)")
    ap.add_argument("--https", action="store_true", help="HTTPS with a self-signed certificate (implied by --lan)")
    ap.add_argument("--mode", default=None, help="default mode (default: accurate_fewshot if ready, else accurate)")
    ap.add_argument("--taxonomy", default="wet_dry", help="default taxonomy name in taxonomies/")
    ap.add_argument("--engine", choices=["auto", "cpp", "python"], default="auto",
                    help="cpp = C++ runner, no PyTorch (~110 MB instead of ~280 MB, identical outputs); "
                         "python = ExecuTorch Python runtime. auto: cpp if cpp/build/drybin_runner is built")
    a = ap.parse_args()

    if a.taxonomy not in list_taxonomies():
        sys.exit(f"unknown taxonomy {a.taxonomy!r}; have {list_taxonomies()}")
    tax = load_taxonomy(ROOT / "taxonomies" / f"{a.taxonomy}.json")
    mode = a.mode or next((m for m in MODE_ORDER if m in list_modes() and not mode_missing(load_mode(m), tax)),
                          "recommended")
    engine = a.engine if a.engine != "auto" else ("cpp" if cpp_engine.available() else "python")
    if engine == "cpp" and not cpp_engine.available():
        sys.exit(f"--engine cpp needs {cpp_engine.BIN}: run  bash cpp/build.sh")
    if engine == "python":
        _bootstrap.ensure(("numpy", "PIL", "torch", "executorch"))
    app = App(mode, a.taxonomy, engine)
    print(f"loading {mode} / {a.taxonomy} ...", flush=True)
    try:
        app.pipeline(mode, a.taxonomy)
    except ModeError as e:
        sys.exit(f"ERROR: {e}")

    host = a.host or ("0.0.0.0" if a.lan else "127.0.0.1")
    httpd = ThreadingHTTPServer((host, a.port), make_handler(app))
    secure = a.https or a.lan
    ip = lan_ip()
    if secure:
        # handshake lazily in each request's own thread, so one slow or broken client cannot block accept()
        httpd.socket = self_signed_context(ip).wrap_socket(httpd.socket, server_side=True,
                                                          do_handshake_on_connect=False)
    scheme = "https" if secure else "http"
    print(f"\nDry-Bin Guard is running (offline, {ENGINES[engine]}).  Default: {mode} / {a.taxonomy}")
    if engine == "python" and a.engine == "auto":
        print("  tip: `bash cpp/build.sh` once to use the C++ engine (no PyTorch, about 170 MB less RAM)")
    print(f"  on this machine : {scheme}://localhost:{a.port}")
    if host != "127.0.0.1":
        print(f"  other devices   : {scheme}://{ip}:{a.port}" +
              ("   (first visit: Advanced -> Proceed, it is our own certificate)" if secure else
               "   (camera needs HTTPS there: use --lan)"))
    print("Ctrl+C to stop.\n", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
