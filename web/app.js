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
const TAU_CONF = 0.35, TAU_MARGIN = 0.10;   // fallback only: the server sends each mode's own thresholds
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

function decide(scores, labels, r = {}) {
  const order = [...labels].sort((a, b) => scores[b] - scores[a]);
  const conf = scores[order[0]], margin = conf - (scores[order[1]] ?? 0);
  const tc = r.tau_conf ?? TAU_CONF, tm = r.tau_margin ?? TAU_MARGIN;
  return { best: order[0], second: order[1], conf, margin, low: conf < tc || margin < tm };
}

function reasonText(r) {
  if (!r.low_confidence) return "";
  const d = decide(r.scores, r.labels, r);
  if (d.conf < 0.05 && r.unmapped_mass > 0.5)
    return "Nothing it recognised belongs to these categories, so this is a guess. Try the Accurate model, or check by hand.";
  if (d.margin < (r.tau_margin ?? TAU_MARGIN)) return `Close call between ${d.best} and ${d.second}. A person should check this one.`;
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
  renderRuntime(info);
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
  $("runtime").addEventListener("change", (e) => switchRuntime(e.target.value));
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
  $("annotated").addEventListener("click", () => {
    const h = state.current || state.history[0];
    if (h) showAnnotated(h);
  });
  $("sheet").addEventListener("click", downloadSheet);
  $("annot-close").addEventListener("click", () => $("annot-dialog").close());
  $("annot-download").addEventListener("click", () => state.shown && downloadAnnotated(state.shown));
  $("clear").addEventListener("click", () => { state.history = []; state.current = null; $("annotated").disabled = true; renderHistory(); });
  $("learn-btn").addEventListener("click", () => teach());
  $("learn-reset").addEventListener("click", forgetAll);
  $("new-item-cancel").addEventListener("click", () => $("new-item-dialog").close());
  $("new-item-form").addEventListener("submit", reportNewItem);
  try { $("learn-auto").checked = localStorage.getItem("drybin.autoLearn") === "1"; } catch {}
  $("learn-auto").addEventListener("change", (e) => {
    try { localStorage.setItem("drybin.autoLearn", e.target.checked ? "1" : "0"); } catch {}
    if (e.target.checked && state.info.feedback?.[state.taxonomy]?.pending) teach();
  });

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

function renderRuntime(info) {
  $("engine").textContent = info.engine === "cpp" ? "ExecuTorch C++ · no PyTorch" : "ExecuTorch Python runtime";
  $("engine").title = info.engine_label;
  const sel = $("runtime");
  sel.textContent = "";
  for (const [value, label] of [["python", "Python"], ["cpp", "C++"]]) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = label + (info.engines?.[value] ? "" : " (not built)");
    option.disabled = !info.engines?.[value];
    sel.append(option);
  }
  sel.value = info.engine;
}

async function switchRuntime(engine) {
  const sel = $("runtime");
  sel.disabled = true;
  try {
    state.info = await api(`/api/engine?engine=${encodeURIComponent(engine)}`, { method: "POST" });
    renderRuntime(state.info);
    state.ema = null;
    toast(`Using ${state.info.engine_label}`);
  } catch (e) {
    sel.value = state.info.engine;
    toast(`Runtime switch failed: ${e.message}`);
  } finally {
    sel.disabled = false;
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
  renderLearn();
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
  const d = decide(state.ema, r.labels, r);
  const smooth = { ...r, scores: { ...state.ema }, best_category: d.best, confidence: d.conf, margin: d.margin,
                   low_confidence: d.low, smoothed: true };
  setStage($("stage"), $("live-badge"), smooth);
  renderResult(smooth);
}

async function capture() {
  const c = frame(CAPTURE_SIDE);
  if (!c) return;
  const thumb = thumbFrom(c);
  const src = keepCopy(c);
  const blob = await toBlob(c, 0.9);
  try {
    const r = await classify(blob);
    setStage($("stage"), $("live-badge"), r);
    addHistory({ source: "camera", name: `capture-${new Date().toTimeString().slice(0, 8)}.jpg`, thumb, src, blob, result: r });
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
      const src = keepCopy(c);
      const blob = await toBlob(c, 0.9);
      const r = await classify(blob);
      const prev = $("preview");
      if (prev.dataset.url) URL.revokeObjectURL(prev.dataset.url);
      prev.src = url;
      prev.dataset.url = url;
      prev.hidden = false;
      $("drop-text").hidden = true;
      setStage($("drop"), $("image-badge"), r);
      addHistory({ source: "upload", name: f.name, thumb, src, blob, result: r });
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

function renderResult(r, entry = null) {
  state.current = entry;
  const target = entry || state.history[0];      // live frames: fall back to the latest capture
  $("annotated").disabled = !target;
  $("annotated").textContent = entry || !target ? "Annotated image" : "Annotated image (last capture)";
  $("annotated").title = target ? "" : "Capture (or add a photo) to get an annotated image";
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
  const h = { id: state.nextId++, key: newKey(), time: new Date(), mark: null, ...entry };
  state.history.unshift(h);
  renderResult(h.result, h);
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
    t.addEventListener("click", () => renderResult(h.result, h));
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
      b.addEventListener("click", () => {
        h.mark = h.mark === val ? null : val;
        renderHistory();
        sendFeedback(h);
        if ($("annot-dialog").open && state.shown === h) showAnnotated(h);
      });
      marks.append(b);
    }
    li.append(t, meta, marks);
    const report = document.createElement("button");
    report.type = "button";
    report.className = "new-item-button";
    report.textContent = h.newItem ? "New item reported" : "Item missing? Report it";
    report.disabled = Boolean(h.newItem);
    report.addEventListener("click", () => openNewItem(h));
    li.append(report);
    ul.append(li);
  }
  const marked = state.history.filter((h) => h.mark !== null);
  const right = marked.filter((h) => h.mark).length;
  const unsure = state.history.filter((h) => h.result.low_confidence).length;
  $("tally").textContent = !state.history.length
    ? "Captured photos appear here. Mark each ✓ or ✗ to get a live accuracy."
    : `${state.history.length} item${state.history.length === 1 ? "" : "s"} · ${unsure} unsure` +
      (marked.length ? ` · accuracy ${right}/${marked.length} = ${pct(right / marked.length)}` : " · mark ✓ or ✗ to score them");
  $("export").disabled = $("clear").disabled = $("sheet").disabled = !state.history.length;
}

// ----------------------------------------------------------------------------- learning from marks
// A ✓ or ✗ saves the photo on the server with its right answer (feedback/<taxonomy>/); Teach adds the
// saved photos to the few-shot example set. Nothing leaves this machine and no network weights change.
function newKey() {
  if (window.crypto?.randomUUID) return crypto.randomUUID();
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
}

let newItemEntry = null;
function openNewItem(h) {
  newItemEntry = h;
  const select = $("new-item-label");
  select.textContent = "";
  for (const label of h.result.labels) {
    const option = document.createElement("option");
    option.value = option.textContent = label;
    select.append(option);
  }
  select.value = h.result.best_category;
  $("new-item-name").value = "";
  $("new-item-dialog").showModal();
  $("new-item-name").focus();
}

async function reportNewItem(e) {
  e.preventDefault();
  const h = newItemEntry;
  if (!h) return;
  const name = $("new-item-name").value.trim();
  const label = $("new-item-label").value;
  try {
    const q = new URLSearchParams({ taxonomy: h.result.taxonomy, key: h.key, label, name });
    const st = await api(`/api/new-item?${q}`, { method: "POST", body: h.blob,
      headers: { "Content-Type": "image/jpeg" } });
    h.newItem = { name, label };
    h.mark = label === h.result.best_category;
    state.info.feedback[h.result.taxonomy] = st;
    $("new-item-dialog").close();
    renderHistory();
    renderLearn();
    if ($("learn-auto").checked && st.pending) teach(h.result.taxonomy, true);
    toast(`${name} saved for human review as ${label}. The taxonomy has not changed yet.`);
  } catch (err) {
    toast(`Could not report item: ${err.message}`);
  }
}

function trueLabel(h) {
  if (h.mark === true) return h.result.best_category;
  const other = h.result.labels.filter((l) => l !== h.result.best_category);
  return other.length === 1 ? other[0] : null;     // more than 2 categories: the right one is unknown
}

async function sendFeedback(h) {
  const tax = h.result.taxonomy;
  try {
    let st;
    if (h.mark === null) {
      st = await api(`/api/feedback/remove?${new URLSearchParams({ taxonomy: tax, key: h.key })}`, { method: "POST" });
    } else {
      const label = trueLabel(h);
      if (!label) { toast("Marked, but not saved for teaching: with more than 2 categories the right one is unknown."); return; }
      st = await api(`/api/feedback?${new URLSearchParams({ taxonomy: tax, key: h.key, label })}`,
                     { method: "POST", body: h.blob, headers: { "Content-Type": "image/jpeg" } });
    }
    state.info.feedback[tax] = st;
    if (h.newItem) {
      if (h.mark === null) h.newItem = null;
      else h.newItem.label = trueLabel(h);
      renderHistory();
    }
    renderLearn();
    if ($("learn-auto").checked && st.pending) teach(tax, true);
  } catch (e) {
    toast(`Could not save the mark for teaching: ${e.message}`);
  }
}

let teaching = null;
async function teach(tax = state.taxonomy, quiet = false) {
  if (teaching) { teaching.again = true; return; }    // one at a time; run once more after this one
  teaching = { again: false };
  $("learn-btn").disabled = true;
  $("learn-btn").textContent = "Teaching…";
  try {
    do {
      teaching.again = false;
      const r = await api(`/api/learn?${new URLSearchParams({ taxonomy: tax })}`, { method: "POST" });
      state.info.feedback[tax] = r;
      if (state.info.missing[tax]) {   // a taxonomy without committed examples can now run the few-shot mode
        state.info = { ...state.info, ...(await api("/api/info")) };
        if (tax === state.taxonomy) setTaxonomy(tax);
      }
      state.ema = null;
      if (!quiet) {
        const where = state.mode === "accurate_fewshot" ? "" : " Switch the model to “Accurate + examples” to use them.";
        toast(r.learned ? `Learned ${r.learned} of your photos (+ ${r.base_examples} built-in examples) in ${r.ms < 1000 ? `${Math.round(r.ms)} ms` : `${(r.ms / 1000).toFixed(1)} s`}.${where}`
                        : "Back to the built-in examples only.");
      }
    } while (teaching.again);
  } catch (e) {
    toast(`Teaching failed: ${e.message}`);
  } finally {
    teaching = null;
    $("learn-btn").textContent = "Teach";
    renderLearn();
  }
}

async function forgetAll() {
  const tax = state.taxonomy;
  const st = state.info.feedback?.[tax];
  if (!st?.saved && !st?.learned) return;
  if (!confirm(`Delete the ${st.saved} saved photo${st.saved === 1 ? "" : "s"} for ${labelsOf(tax)} and go back to the built-in examples?`)) return;
  try {
    state.info.feedback[tax] = await api(`/api/learn/reset?${new URLSearchParams({ taxonomy: tax })}`, { method: "POST" });
    state.info = { ...state.info, ...(await api("/api/info")) };
    setTaxonomy(tax);
    toast("Forgot your photos. Using the built-in examples again.");
  } catch (e) {
    toast(e.message);
  }
}

function labelsOf(tax) {
  return state.info.taxonomies.find((t) => t.name === tax)?.labels.join(" / ") || tax;
}

function renderLearn() {
  const st = state.info?.feedback?.[state.taxonomy] || { saved: 0, learned: 0, pending: 0, counts: {} };
  const counts = Object.entries(st.counts || {}).map(([l, n]) => `${n} ${l}`).join(", ");
  $("learn-status").textContent = (!st.saved && !st.learned
    ? `Every photo you mark ✓ or ✗ is saved with its right answer. Teach adds them to the example photos the “Accurate + examples” model compares against (${labelsOf(state.taxonomy)}).`
    : `${st.saved} photo${st.saved === 1 ? "" : "s"} saved${counts ? ` (${counts})` : ""} · ${st.learned} in the model` +
      (st.pending ? ` · ${st.pending} change${st.pending === 1 ? "" : "s"} not taught yet` : " · up to date")) +
      (st.new_items_pending ? ` · ${st.new_items_pending} new item${st.new_items_pending === 1 ? "" : "s"} awaiting taxonomy review` : "");
  if (!teaching) $("learn-btn").disabled = !st.pending;
  $("learn-reset").disabled = !st.saved && !st.learned;
}

// ------------------------------------------------------------------------------- annotated images
// Same layout as scripts/report.py (outputs/<run>/annotated/*.jpg): coloured banner with the prediction,
// the photo, a footer with the top-3 matches and timing; an amber frame when the model was unsure.
const ANNOT = { green: "rgb(27,128,62)", red: "rgb(190,30,45)", amber: "rgb(230,150,0)", grey: "rgb(90,90,90)" };

function keepCopy(canvas, width = 640) {
  const s = Math.min(1, width / canvas.width);
  const c = document.createElement("canvas");
  c.width = Math.round(canvas.width * s);
  c.height = Math.round(canvas.height * s);
  c.getContext("2d").drawImage(canvas, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.9);
}

function loadSrc(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

function verdictOf(h) {
  const r = h.result;
  const other = r.labels.filter((l) => l !== r.best_category);
  let colour = ANNOT.grey, text = "not checked yet (mark it ✓ or ✗)";
  if (h.mark === true) { colour = ANNOT.green; text = `correct (truth: ${r.best_category})`; }
  if (h.mark === false) { colour = ANNOT.red; text = other.length === 1 ? `WRONG (truth: ${other[0]})` : "WRONG"; }
  if (r.low_confidence) text = `LOW CONFIDENCE - ${text}`;
  return { colour, text };
}

async function annotate(h, width = 480) {
  const img = await loadSrc(h.src);
  const r = h.result;
  const ih = Math.round(img.height * width / img.width), banner = 64, foot = 88;
  const c = document.createElement("canvas");
  c.width = width;
  c.height = ih + banner + foot;
  const g = c.getContext("2d");
  g.fillStyle = "#fff";
  g.fillRect(0, 0, c.width, c.height);
  g.drawImage(img, 0, banner, width, ih);
  const { colour, text } = verdictOf(h);
  g.fillStyle = colour;
  g.fillRect(0, 0, width, banner);
  g.fillStyle = "#fff";
  g.textBaseline = "top";
  g.font = "bold 26px system-ui, -apple-system, Segoe UI, Arial, sans-serif";
  g.fillText(`${r.best_category}  ${r.confidence.toFixed(2)}`, 10, 8, width - 20);
  g.font = "bold 15px system-ui, -apple-system, Segoe UI, Arial, sans-serif";
  g.fillText(text, 10, 40, width - 20);
  const y = ih + banner + 8;
  g.fillStyle = "rgb(40,40,40)";
  g.font = "15px system-ui, -apple-system, Segoe UI, Arial, sans-serif";
  g.fillText("top-3 fine classes / concepts:", 10, y, width - 20);
  g.fillText(r.topk.slice(0, 3).map(([n, p]) => `${n} ${p.toFixed(2)}`).join(" | "), 10, y + 22, width - 20);
  g.fillStyle = "rgb(110,110,110)";
  g.fillText(`${MODE_NAMES[r.mode] || r.mode} | ${r.infer_ms.toFixed(1)} ms | ${h.name}`, 10, y + 44, width - 20);
  if (r.low_confidence) {
    g.strokeStyle = ANNOT.amber;
    g.lineWidth = 10;
    g.strokeRect(5, 5, c.width - 10, c.height - 10);
  }
  return c;
}

function fileBase(h) {
  return `${h.name.replace(/\.[^.]+$/, "")}_annotated`.replace(/[^\w.-]+/g, "_");
}

function save(canvas, name) {
  canvas.toBlob((b) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(b);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }, "image/jpeg", 0.92);
}

async function showAnnotated(h) {
  state.shown = h;
  const c = await annotate(h);
  $("annot-img").src = c.toDataURL("image/jpeg", 0.92);
  $("annot-img").alt = `Annotated result for ${h.name}: ${h.result.best_category}`;
  $("annot-title").textContent = h.name;
  if (!$("annot-dialog").open) $("annot-dialog").showModal();
}

async function downloadAnnotated(h) {
  save(await annotate(h), `${fileBase(h)}.jpg`);
}

async function downloadSheet() {   // all session items on one sheet, like outputs/<run>/annotated/overview.jpg
  const items = [...state.history].reverse();
  if (!items.length) return;
  const tiles = await Promise.all(items.map((h) => annotate(h)));
  const cols = Math.min(4, tiles.length), tw = 360;
  const scaled = tiles.map((t) => ({ t, h: Math.round(t.height * tw / t.width) }));
  const rows = [];
  for (let i = 0; i < scaled.length; i += cols) rows.push(scaled.slice(i, i + cols));
  const heights = rows.map((r) => Math.max(...r.map((x) => x.h)));
  const c = document.createElement("canvas");
  c.width = cols * tw;
  c.height = heights.reduce((a, b) => a + b, 0);
  const g = c.getContext("2d");
  g.fillStyle = "#fff";
  g.fillRect(0, 0, c.width, c.height);
  let y = 0;
  rows.forEach((r, i) => {
    r.forEach((x, j) => g.drawImage(x.t, j * tw, y, tw, x.h));
    y += heights[i];
  });
  save(c, `drybin-session-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}_annotated.jpg`);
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
