/**
 * app.js — Classify page logic.
 * Upload / camera / sample images / prediction / result rendering.
 */

const CLASS_COLORS = {
  "Biodegradable":     "#2D6A4F",
  "Non-biodegradable": "#9C6644",
  "Recyclable":        "#2B5B84",
  "Hazardous":         "#9B2226",
};
const CLASS_BADGE = {
  "Biodegradable":     "badge-bio",
  "Non-biodegradable": "badge-non",
  "Recyclable":        "badge-rec",
  "Hazardous":         "badge-haz",
};
const DISPOSAL_TIPS = {
  "Biodegradable":     "Place in your compost bin or organic waste collection. Avoid mixing with plastics or metals.",
  "Non-biodegradable": "Dispose in general waste. Check if any components can be separated for recycling first.",
  "Recyclable":        "Rinse clean and place in your dry recycling bin. Check local guidelines for accepted materials.",
  "Hazardous":         "Do not place in regular bins. Take to a designated hazardous waste collection point.",
};

let selectedBlob = null;
let stream       = null;

// ── Tab switching ─────────────────────────────────────────────────────────────
function switchTab(tab) {
  const isCamera = tab === "camera";
  document.getElementById("tabUpload").classList.toggle("active", !isCamera);
  document.getElementById("tabCamera").classList.toggle("active",  isCamera);
  document.getElementById("panelUpload").classList.toggle("hidden", isCamera);
  document.getElementById("panelCamera").classList.toggle("hidden", !isCamera);
  isCamera ? startCamera() : stopCamera();
}

// ── File input ────────────────────────────────────────────────────────────────
document.getElementById("fileInput").addEventListener("change", e => {
  if (e.target.files[0]) loadFile(e.target.files[0]);
});

function loadFile(file) {
  selectedBlob = file;
  const reader = new FileReader();
  reader.onload = ev => showPreview(ev.target.result);
  reader.readAsDataURL(file);
}

function showPreview(src) {
  document.getElementById("dropzone").classList.add("hidden");
  document.getElementById("previewImg").src = src;
  document.getElementById("previewWrap").classList.remove("hidden");
  document.getElementById("predictBtn").disabled = false;
  resetResult();
  hideError();
}

function removeImage() {
  selectedBlob = null;
  document.getElementById("previewImg").src = "";
  document.getElementById("previewWrap").classList.add("hidden");
  document.getElementById("dropzone").classList.remove("hidden");
  document.getElementById("fileInput").value = "";
  document.getElementById("predictBtn").disabled = true;
  resetResult();
}

// ── Drag & drop ───────────────────────────────────────────────────────────────
const dz = document.getElementById("dropzone");
dz.addEventListener("dragover",  e => { e.preventDefault(); dz.classList.add("drag-over"); });
dz.addEventListener("dragleave", ()  => dz.classList.remove("drag-over"));
dz.addEventListener("drop", e => {
  e.preventDefault();
  dz.classList.remove("drag-over");
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith("image/")) loadFile(f);
});

// ── Sample images ─────────────────────────────────────────────────────────────
// Creates a colored placeholder blob for demo purposes when no real image is available
function loadSample(name, expectedLabel) {
  const colors = {
    "Recyclable":        [43, 91, 132],
    "Biodegradable":     [45, 106, 79],
    "Hazardous":         [155, 34, 38],
    "Non-biodegradable": [156, 102, 68],
  };
  const [r, g, b] = colors[expectedLabel] || [100, 100, 100];
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = `rgb(${r},${g},${b})`;
  ctx.fillRect(0, 0, 128, 128);
  // Add noise
  for (let i = 0; i < 2000; i++) {
    const x = Math.random() * 128, y = Math.random() * 128;
    const v = Math.floor(Math.random() * 60 - 30);
    ctx.fillStyle = `rgba(${r+v},${g+v},${b+v},0.6)`;
    ctx.fillRect(x, y, 3, 3);
  }
  ctx.fillStyle = "rgba(255,255,255,0.15)";
  ctx.font = "bold 11px Inter,sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(name.replace("_"," "), 64, 68);
  canvas.toBlob(blob => {
    selectedBlob = new File([blob], `${name}.jpg`, { type: "image/jpeg" });
    showPreview(canvas.toDataURL("image/jpeg"));
  }, "image/jpeg", 0.9);
}

// ── Camera ────────────────────────────────────────────────────────────────────
async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    document.getElementById("videoFeed").srcObject = stream;
  } catch (err) {
    showError("Camera access denied: " + err.message);
    switchTab("upload");
  }
}

function stopCamera() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
}

function captureFrame() {
  const video  = document.getElementById("videoFeed");
  const canvas = document.getElementById("captureCanvas");
  canvas.width  = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob(blob => {
    selectedBlob = new File([blob], "capture.jpg", { type: "image/jpeg" });
    stopCamera();
    switchTab("upload");
    showPreview(canvas.toDataURL("image/jpeg"));
  }, "image/jpeg", 0.92);
}

// ── Prediction ────────────────────────────────────────────────────────────────
async function submitPrediction() {
  if (!selectedBlob) return;
  setLoading(true);
  resetResult();
  hideError();

  const fd = new FormData();
  fd.append("image", selectedBlob);

  try {
    const res  = await fetch("/predict", { method: "POST", body: fd });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    renderResult(data);
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(false);
  }
}

// ── Render result ─────────────────────────────────────────────────────────────
function renderResult({ label, confidence, all_scores }) {
  const color = CLASS_COLORS[label] || "#1C1E1B";
  const badge = CLASS_BADGE[label]  || "";

  document.getElementById("emptyState").classList.add("hidden");
  const content = document.getElementById("resultContent");
  content.classList.remove("hidden");
  content.style.display = "flex";

  // Label + badge
  const labelEl = document.getElementById("resultLabel");
  labelEl.innerHTML = `<span class="pill ${badge}" style="font-size:.9rem;padding:.35rem .9rem">${label}</span>`;

  // Low confidence warning
  if (confidence < 60) {
    labelEl.innerHTML += `<div class="info-msg mt-2" style="font-size:.78rem">Low confidence (${confidence}%). Try a clearer, well-lit image.</div>`;
  }

  // Confidence bar
  document.getElementById("confidenceBar").innerHTML = `
    <span class="conf-pct">${confidence}% confidence</span>
    <div class="conf-track"><div class="conf-fill" style="background:${color}" data-w="${confidence}"></div></div>`;

  // Bar chart
  const sorted = Object.entries(all_scores).sort((a, b) => b[1] - a[1]);
  document.getElementById("allScores").innerHTML = `<div class="bar-chart">${
    sorted.map(([cls, score]) => {
      const c = CLASS_COLORS[cls] || "#666";
      return `<div class="chart-row">
        <div class="chart-label ${cls===label?"chart-label--active":""}">${cls}</div>
        <div class="chart-bar-wrap"><div class="chart-bar-fill" style="background:${c}" data-w="${score}"></div></div>
        <div class="chart-pct" style="color:${c}">${score}%</div>
      </div>`;
    }).join("")
  }</div>`;

  // Disposal tip
  document.getElementById("disposalTip").innerHTML =
    `<strong>Disposal guidance</strong>${DISPOSAL_TIPS[label] || ""}`;

  // Animate bars
  requestAnimationFrame(() => {
    document.querySelectorAll("[data-w]").forEach(el => {
      const w = el.dataset.w;
      el.style.width = "0%";
      requestAnimationFrame(() => { el.style.width = w + "%"; });
    });
  });
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function setLoading(on) {
  const btn = document.getElementById("predictBtn");
  const txt = document.getElementById("btnText");
  const sp  = document.getElementById("spinner");
  btn.disabled     = on;
  txt.textContent  = on ? "Classifying…" : "Classify Waste";
  sp.classList.toggle("hidden", !on);
}
function resetResult() {
  document.getElementById("resultContent").classList.add("hidden");
  document.getElementById("emptyState").classList.remove("hidden");
}
function showError(msg) {
  const el = document.getElementById("errorMsg");
  el.textContent = msg;
  el.classList.remove("hidden");
}
function hideError() {
  document.getElementById("errorMsg").classList.add("hidden");
}
