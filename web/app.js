// Dry-Bin Guard web app. Plain JS, no libraries (works offline on the Pi).
// The browser grabs a camera frame or a photo, sends it as JPEG to /api/classify, shows the answer.
"use strict";

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pct = (x) => `${Math.round(100 * x)}%`;

const MODE_NAMES = {
  accurate_fewshot: "Accurate + examples",
  accurate_trained: "Accurate + trained classifier",
  accurate: "Accurate (CLIP)",
  recommended: "Recommended (ResNet-50)",
  fast: "Fast (MobileNetV2)",
};
const MODE_SUMMARIES = {   // held-out TEST accuracy, benchmarks/LEADERBOARD.md
  accurate_fewshot: "MobileCLIP2-S0 + labelled example photos · 94.5% on the held-out benchmark",
  accurate_trained: "MobileCLIP2-S0 + a classifier trained on labelled photos (no rules file) · 94.3% on the held-out benchmark",
  accurate: "Zero-shot MobileCLIP2-S0 · 92.0% on the held-out benchmark",
  recommended: "ResNet-50 INT8 · 83.8% on the held-out benchmark · fits the strict Pi budget",
  fast: "MobileNetV2 INT8 · 72.7% on the held-out benchmark · about 2 ms",
};
const TAU_CONF = 0.35, TAU_MARGIN = 0.10;   // same defaults as the taxonomies (live smoothing only)
const LIVE_SIDE = 320, CAPTURE_SIDE = 720, UPLOAD_SIDE = 1280, THUMB_SIDE = 240;

const state = {
  info: null, taxonomy: null, mode: null,
  stream: null, live: false, loop: 0, ema: null, emaKey: "",
  history: [], nextId: 1, busyUploads: 0,
};

// ------------------------------------------------------------------------------------------ helpers
let toastTimer;
function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 4000);
}

async function api(path, opts) {
  const res = await fetch(path, opts);
  const body = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
  return body;
}

async function classify(blob) {
  const q = new URLSearchParams({ mode: state.mode, taxonomy: state.taxonomy });
  const t0 = performance.now();
  const r = await api(`/api/classify?${q}`, { method: "POST", body: blob, headers: { "Content-Type": "image/jpeg" } });
  r.rtt_ms = performance.now() - t0;
  if (r.model_load_ms) toast(`Loaded ${MODE_NAMES[r.mode] || r.mode} in ${(r.model_load_ms / 1000).toFixed(1)} s`);
  return r;
}

function drawScaled(source, w, h, side, canvas = $("canvas")) {
  const s = Math.min(1, side / Math.min(w, h));
  canvas.width = Math.round(w * s);
  canvas.height = Math.round(h * s);
  canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}
const toBlob = (canvas, q = 0.85) => new Promise((r) => canvas.toBlob(r, "image/jpeg", q));

function thumbFrom(canvas) {
  const c = document.createElement("canvas");
  const side = Math.min(canvas.width, canvas.height);
  c.width = c.height = THUMB_SIDE;
  c.getContext("2d").drawImage(canvas, (canvas.width - side) / 2, (canvas.height - side) / 2, side, side,
                               0, 0, THUMB_SIDE, THUMB_SIDE);
  return c.toDataURL("image/jpeg", 0.8);
}

function decide(scores, labels) {
  const order = [...labels].sort((a, b) => scores[b] - scores[a]);
  const conf = scores[order[0]], margin = conf - (scores[order[1]] ?? 0);
  return { best: order[0], second: order[1], conf, margin, low: conf < TAU_CONF || margin < TAU_MARGIN };
}

function reasonText(r) {
  if (!r.low_confidence) return "";
  const d = decide(r.scores, r.labels);
  if (d.conf < 0.05 && r.unmapped_mass > 0.5)
    return "Nothing it recognised belongs to these categories, so this is a guess. Try the Accurate model, or check by hand.";
  if (d.margin < TAU_MARGIN) return `Close call between ${d.best} and ${d.second}. A person should check this one.`;
  return "The model is not sure about this item. A person should check this one.";
}

// ------------------------------------------------------------------------------------------ setup
async function init() {
  try {
    state.info = await api("/api/info");
  } catch (e) {
    toast(`Cannot reach the Dry-Bin Guard server: ${e.message}`);
    return;
  }
  const info = state.info;
  $("device").textContent = info.device.name;
  $("engine").textContent = info.engine === "cpp" ? "ExecuTorch C++ · no PyTorch" : "ExecuTorch Python runtime";
  $("engine").title = info.engine_label;
  state.taxonomy = info.default_taxonomy;
  state.mode = info.default_mode;

  const seg = $("taxonomies");
  for (const t of info.taxonomies) {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "radio");
    b.dataset.name = t.name;
    b.textContent = t.labels.join(" / ");
    b.addEventListener("click", () => setTaxonomy(t.name));
    seg.append(b);
  }
  $("mode").addEventListener("change", (e) => setMode(e.target.value));
  setTaxonomy(state.taxonomy);

  $("tab-camera").addEventListener("click", () => showTab("camera"));
  $("tab-image").addEventListener("click", () => showTab("image"));
  $("start-camera").addEventListener("click", () => startCamera());
  $("stop-camera").addEventListener("click", stopCamera);
  $("toggle-live").addEventListener("click", () => setLive(!state.live));
  $("capture").addEventListener("click", capture);
  $("camera-select").addEventListener("change", (e) => startCamera(e.target.value));
  $("file").addEventListener("change", (e) => handleFiles(e.target.files));
  $("phone").addEventListener("change", (e) => handleFiles(e.target.files));
  $("export").addEventListener("click", exportCsv);
  $("clear").addEventListener("click", () => { state.history = []; renderHistory(); });

  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("drag")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); handleFiles(e.dataTransfer.files); });

  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && state.stream && !$("pane-camera").hidden &&
        !["INPUT", "SELECT", "BUTTON", "TEXTAREA"].includes(document.activeElement.tagName)) {
      e.preventDefault();
      capture();
    }
  });

  if (!navigator.mediaDevices?.getUserMedia) {
    $("camera-note").textContent = window.isSecureContext
      ? "This browser has no camera access."
      : "The camera only works on a secure page. Open http://localhost on this machine, or start the server with --lan and open its https:// address.";
    $("start-camera").disabled = true;
  }
}

function setTaxonomy(name) {
  state.taxonomy = name;
  for (const b of $("taxonomies").children) b.setAttribute("aria-checked", String(b.dataset.name === name));
  const missing = state.info.missing[name] || {};
  const sel = $("mode");
  sel.textContent = "";
  for (const m of state.info.modes) {
    const o = document.createElement("option");
    o.value = m.name;
    o.textContent = (MODE_NAMES[m.name] || m.name) + (missing[m.name] ? " (not ready for these labels)" : "");
    o.disabled = Boolean(missing[m.name]);
    sel.append(o);
  }
  if (missing[state.mode] || !state.info.modes.some((m) => m.name === state.mode)) {
    state.mode = (state.info.modes.find((m) => !missing[m.name]) || state.info.modes[0]).name;
  }
  setMode(state.mode);
}

function setMode(name) {
  state.mode = name;
  $("mode").value = name;
  const m = state.info.modes.find((x) => x.name === name);
  $("mode-summary").textContent = MODE_SUMMARIES[name] || m?.summary || "";
  state.ema = null;
}

function showTab(which) {
  const cam = which === "camera";
  $("tab-camera").setAttribute("aria-selected", String(cam));
  $("tab-image").setAttribute("aria-selected", String(!cam));
  $("pane-camera").hidden = !cam;
  $("pane-image").hidden = cam;
  if (!cam) setLive(false);
  else if (state.stream) setLive(true);
}

// ------------------------------------------------------------------------------------------ camera
async function startCamera(deviceId) {
  stopTracks();
  const video = { width: { ideal: 1280 }, height: { ideal: 720 } };
  if (deviceId) video.deviceId = { exact: deviceId };
  else video.facingMode = { ideal: "environment" };
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
  } catch (e) {
    state.stream = null;
    toast(e.name === "NotAllowedError" ? "Camera permission was refused. Allow it in the browser and try again."
                                       : `Camera error: ${e.message}`);
    return;
  }
  const v = $("video");
  v.srcObject = state.stream;
  await v.play().catch(() => {});
  const settings = state.stream.getVideoTracks()[0].getSettings();
  $("stage").classList.add("on");
  $("stage").classList.toggle("mirror", settings.facingMode !== "environment");
  $("camera-empty").hidden = true;
  ["capture", "toggle-live", "stop-camera"].forEach((id) => ($(id).disabled = false));
  await listCameras(settings.deviceId);
  setLive(true);
}

async function listCameras(current) {
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const sel = $("camera-select");
  sel.textContent = "";
  cams.forEach((c, i) => {
    const o = document.createElement("option");
    o.value = c.deviceId;
    o.textContent = c.label || `Camera ${i + 1}`;
    sel.append(o);
  });
  if (current) sel.value = current;
  sel.hidden = cams.length < 2;
}

function stopTracks() {
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
}

function stopCamera() {
  setLive(false);
  stopTracks();
  $("video").srcObject = null;
  $("stage").classList.remove("on", "ok", "unsure");
  $("camera-empty").hidden = false;
  $("live-badge").hidden = true;
  $("fps").hidden = true;
  ["capture", "toggle-live", "stop-camera"].forEach((id) => ($(id).disabled = true));
}

function setLive(on) {
  state.live = Boolean(on && state.stream);
  $("toggle-live").textContent = state.live ? "Pause live" : "Resume live";
  $("fps").hidden = !state.live;
  if (state.live) liveLoop(++state.loop);
}

function frame(side) {
  const v = $("video");
  if (!v.videoWidth) return null;
  return drawScaled(v, v.videoWidth, v.videoHeight, side);
}

async function liveLoop(token) {
  let last = performance.now();
  while (state.live && token === state.loop) {
    const t0 = performance.now();
    const c = frame(LIVE_SIDE);
    if (c) {
      try {
        const r = await classify(await toBlob(c, 0.8));
        if (!state.live || token !== state.loop) break;
        showLive(r);
      } catch (e) {
        toast(e.message);
        await sleep(1500);
      }
      const now = performance.now();
      $("fps").textContent = `${(1000 / (now - last)).toFixed(1)} fps · ${Math.round(state.lastRtt || 0)} ms`;
      last = now;
    }
    await sleep(Math.max(30, 120 - (performance.now() - t0)));
  }
}

function showLive(r) {
  state.lastRtt = r.rtt_ms;
  const key = `${r.mode}|${r.taxonomy}`;
  if (!state.ema || state.emaKey !== key) { state.ema = { ...r.scores }; state.emaKey = key; }
  for (const l of r.labels) state.ema[l] = 0.5 * state.ema[l] + 0.5 * r.scores[l];
  const d = decide(state.ema, r.labels);
  const smooth = { ...r, scores: { ...state.ema }, best_category: d.best, confidence: d.conf, margin: d.margin,
                   low_confidence: d.low, smoothed: true };
  setStage($("stage"), $("live-badge"), smooth);
  renderResult(smooth);
}

async function capture() {
  const c = frame(CAPTURE_SIDE);
  if (!c) return;
  const thumb = thumbFrom(c);
  const blob = await toBlob(c, 0.9);
  try {
    const r = await classify(blob);
    renderResult(r);
    setStage($("stage"), $("live-badge"), r);
    addHistory({ source: "camera", name: `capture-${new Date().toTimeString().slice(0, 8)}`, thumb, result: r });
  } catch (e) {
    toast(e.message);
  }
}

// ------------------------------------------------------------------------------------------ images
function loadImage(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => resolve({ img, url });
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error(`${file.name} is not an image this browser can read`)); };
    img.src = url;
  });
}

async function handleFiles(list) {
  const files = [...(list || [])].filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|bmp|gif|heic)$/i.test(f.name));
  if (!files.length) return;
  state.busyUploads += files.length;
  updateQueue();
  for (const f of files) {
    try {
      const { img, url } = await loadImage(f);
      const c = drawScaled(img, img.naturalWidth, img.naturalHeight, UPLOAD_SIDE);
      const thumb = thumbFrom(c);
      const r = await classify(await toBlob(c, 0.9));
      const prev = $("preview");
      if (prev.dataset.url) URL.revokeObjectURL(prev.dataset.url);
      prev.src = url;
      prev.dataset.url = url;
      prev.hidden = false;
      $("drop-text").hidden = true;
      setStage($("drop"), $("image-badge"), r);
      renderResult(r);
      addHistory({ source: "upload", name: f.name, thumb, result: r });
    } catch (e) {
      toast(e.message);
    }
    state.busyUploads--;
    updateQueue();
  }
  $("file").value = "";
  $("phone").value = "";
}

function updateQueue() {
  $("queue").textContent = state.busyUploads > 0 ? `Classifying… ${state.busyUploads} left` : "";
}

// ------------------------------------------------------------------------------------------ render
function setStage(stage, badge, r) {
  stage.classList.toggle("ok", !r.low_confidence);
  stage.classList.toggle("unsure", r.low_confidence);
  badge.className = `badge ${r.low_confidence ? "unsure" : "ok"}`;
  badge.textContent = r.best_category;
  const small = document.createElement("small");
  small.textContent = r.low_confidence ? `${pct(r.confidence)} · check` : pct(r.confidence);
  badge.append(small);
  badge.hidden = false;
}

function renderResult(r) {
  $("result-empty").hidden = true;
  $("result").hidden = false;
  $("r-eyebrow").textContent = r.smoothed ? "Live · smoothed over recent frames" : "Prediction";
  $("r-label").textContent = r.best_category;
  $("r-conf").textContent = `${pct(r.confidence)} confident`;
  const chip = $("r-chip");
  chip.className = `chip ${r.low_confidence ? "unsure" : "ok"}`;
  chip.textContent = r.low_confidence ? "Unsure · check by hand" : "Confident";
  $("r-reason").textContent = reasonText(r);

  const bars = $("r-bars");
  bars.textContent = "";
  for (const l of r.labels) {
    const row = document.createElement("div");
    row.className = `bar-row${l === r.best_category ? " win" : ""}${r.low_confidence ? " unsure" : ""}`;
    const name = document.createElement("span");
    name.textContent = l;
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${Math.max(0, Math.min(100, 100 * r.scores[l]))}%`;
    track.append(fill);
    const p = document.createElement("span");
    p.className = "pct";
    p.textContent = pct(r.scores[l]);
    row.append(name, track, p);
    bars.append(row);
  }

  const topk = $("r-topk");
  topk.textContent = "";
  for (const [n, p] of r.topk.slice(0, 3)) {
    const li = document.createElement("li");
    li.textContent = n;
    const s = document.createElement("span");
    s.className = "p";
    s.textContent = pct(p);
    li.append(s);
    topk.append(li);
  }
  $("r-infer").textContent = `${r.infer_ms.toFixed(1)} ms`;
  $("r-rtt").textContent = r.rtt_ms ? `${Math.round(r.rtt_ms)} ms` : "—";
  $("r-model").textContent = r.models.join(", ");
  $("r-size").textContent = `${r.model_size_mb} MB`;
  $("r-decided").textContent = r.decided_by || "—";
  const ram = $("r-ram");
  if (r.peak_rss_mb) {
    const now = r.rss_now_mb ? `, now ${Math.round(r.rss_now_mb)} MB` : "";
    const split = r.engine === "cpp" && r.engine_rss_mb != null
      ? ` (app ${Math.round(r.app_rss_mb)} + model engine ${Math.round(r.engine_rss_mb)})` : "";
    ram.textContent = `${Math.round(r.peak_rss_mb)} MB${split}${now} · ${r.models_loaded} model${r.models_loaded === 1 ? "" : "s"} loaded`;
    ram.title = r.engine === "cpp"
      ? `Peak memory: the web app's Python process (no PyTorch) plus the C++ ExecuTorch process of each loaded model (${r.rss_source}).`
      : `Peak memory of the server process (${r.rss_source}): Python, PyTorch and every model loaded so far.`;
  } else {
    ram.textContent = "not available on this system";
  }
  $("r-saw-title").textContent = /^trained classifier$/.test(r.decided_by || "")
    ? "Closest descriptions (for reference, not used to decide)" : "What it saw";
}

function addHistory(entry) {
  state.history.unshift({ id: state.nextId++, time: new Date(), mark: null, ...entry });
  renderHistory();
}

function renderHistory() {
  const ul = $("history");
  ul.textContent = "";
  for (const h of state.history) {
    const li = document.createElement("li");
    li.className = `item${h.result.low_confidence ? " unsure" : ""}`;
    const t = document.createElement("button");
    t.className = "thumb";
    t.title = "Show this result";
    const img = document.createElement("img");
    img.src = h.thumb;
    img.alt = `${h.source} ${h.name}`;
    t.append(img);
    t.addEventListener("click", () => renderResult(h.result));
    const meta = document.createElement("div");
    meta.className = "meta";
    const strong = document.createElement("strong");
    strong.textContent = h.result.best_category;
    const span = document.createElement("span");
    span.textContent = `${pct(h.result.confidence)}${h.result.low_confidence ? " · unsure" : ""} · ${MODE_NAMES[h.result.mode] || h.result.mode}`;
    meta.append(strong, span);
    const marks = document.createElement("div");
    marks.className = "marks";
    for (const [val, cls, label, aria] of [[true, "yes", "✓", "Prediction was right"], [false, "no", "✗", "Prediction was wrong"]]) {
      const b = document.createElement("button");
      b.className = cls;
      b.textContent = label;
      b.setAttribute("aria-label", aria);
      b.setAttribute("aria-pressed", String(h.mark === val));
      b.addEventListener("click", () => { h.mark = h.mark === val ? null : val; renderHistory(); });
      marks.append(b);
    }
    li.append(t, meta, marks);
    ul.append(li);
  }
  const marked = state.history.filter((h) => h.mark !== null);
  const right = marked.filter((h) => h.mark).length;
  const unsure = state.history.filter((h) => h.result.low_confidence).length;
  $("tally").textContent = !state.history.length
    ? "Captured photos appear here. Mark each ✓ or ✗ to get a live accuracy."
    : `${state.history.length} item${state.history.length === 1 ? "" : "s"} · ${unsure} unsure` +
      (marked.length ? ` · accuracy ${right}/${marked.length} = ${pct(right / marked.length)}` : " · mark ✓ or ✗ to score them");
  $("export").disabled = $("clear").disabled = !state.history.length;
}

function exportCsv() {
  const head = ["time", "source", "name", "mode", "taxonomy", "prediction", "confidence", "low_confidence",
                "marked_correct", "model_ms", "top_match"];
  const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const rows = [...state.history].reverse().map((h) => [
    h.time.toISOString(), h.source, h.name, h.result.mode, h.result.taxonomy, h.result.best_category,
    h.result.confidence, h.result.low_confidence ? 1 : 0, h.mark === null ? "" : h.mark ? 1 : 0,
    h.result.infer_ms, h.result.topk[0]?.[0] ?? ""].map(esc).join(","));
  const blob = new Blob([[head.join(","), ...rows].join("\n") + "\n"], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `drybin-session-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

init();
