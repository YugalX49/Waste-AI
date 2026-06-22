/**
 * app.js — Frontend logic for WasteAI classifier.
 * Handles: file upload, drag-and-drop, camera capture, /predict call, result rendering.
 */

const CLASS_COLORS = {
  "Biodegradable":     "#2ecc71",
  "Non-biodegradable": "#e67e22",
  "Recyclable":        "#3498db",
  "Hazardous":         "#e74c3c",
};

let selectedBlob = null;   // holds the image to send
let stream       = null;   // camera MediaStream

// ── File input ───────────────────────────────────────────────────────────────
document.getElementById("fileInput").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) loadFile(file);
});

function loadFile(file) {
  selectedBlob = file;
  const reader = new FileReader();
  reader.onload = (ev) => showPreview(ev.target.result);
  reader.readAsDataURL(file);
}

function showPreview(src) {
  const ph  = document.getElementById("uploadPlaceholder");
  const img = document.getElementById("previewImg");
  ph.hidden  = true;
  img.src    = src;
  img.hidden = false;
  document.getElementById("predictBtn").disabled = false;
  hideResult();
}

// ── Drag & drop ──────────────────────────────────────────────────────────────
const uploadArea = document.getElementById("uploadArea");
uploadArea.addEventListener("dragover",  (e) => { e.preventDefault(); uploadArea.classList.add("drag-over"); });
uploadArea.addEventListener("dragleave", ()  => uploadArea.classList.remove("drag-over"));
uploadArea.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadArea.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) loadFile(file);
});

// ── Camera ───────────────────────────────────────────────────────────────────
async function toggleCamera() {
  const container = document.getElementById("cameraContainer");
  if (!container.hidden) {
    stopCamera();
    container.hidden = true;
    document.getElementById("cameraBtn").textContent = "📷 Use Camera";
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    document.getElementById("videoFeed").srcObject = stream;
    container.hidden = false;
    document.getElementById("cameraBtn").textContent = "🚫 Stop Camera";
  } catch (err) {
    showError("Camera access denied: " + err.message);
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
  canvas.toBlob((blob) => {
    selectedBlob = new File([blob], "capture.jpg", { type: "image/jpeg" });
    showPreview(canvas.toDataURL("image/jpeg"));
    stopCamera();
    document.getElementById("cameraContainer").hidden = true;
    document.getElementById("cameraBtn").textContent = "📷 Use Camera";
  }, "image/jpeg", 0.9);
}

// ── Prediction ────────────────────────────────────────────────────────────────
async function submitPrediction() {
  if (!selectedBlob) return;

  showLoader(true);
  hideResult();
  hideError();

  const formData = new FormData();
  formData.append("image", selectedBlob);

  try {
    const res  = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();

    if (data.error) throw new Error(data.error);
    renderResult(data);
  } catch (err) {
    showError(err.message);
  } finally {
    showLoader(false);
  }
}

// ── Render result ─────────────────────────────────────────────────────────────
function renderResult({ label, confidence, all_scores }) {
  const color    = CLASS_COLORS[label] || "#fff";
  const colorKey = label.replace(/[^a-zA-Z]/g, "");

  // Main label
  const labelEl = document.getElementById("resultLabel");
  labelEl.textContent = label;
  labelEl.className   = `result-label color-${colorKey}`;

  // Confidence summary
  document.getElementById("confidenceBar").innerHTML = `
    <div class="confidence-label">Top confidence: <strong style="color:${color}">${confidence}%</strong></div>`;

  // Bar chart for all scores
  const grid = document.getElementById("allScores");
  const sorted = Object.entries(all_scores).sort((a, b) => b[1] - a[1]);
  grid.innerHTML = `
    <div class="bar-chart">
      ${sorted.map(([cls, score]) => {
        const c   = CLASS_COLORS[cls] || "#fff";
        const isTop = cls === label;
        return `
          <div class="chart-row">
            <div class="chart-label ${isTop ? "chart-label--active" : ""}">  
              ${cls}
            </div>
            <div class="chart-bar-wrap">
              <div class="chart-bar-fill" style="width:${score}%; background:${c}; ${isTop ? "box-shadow:0 0 8px " + c + "88" : ""}"></div>
            </div>
            <div class="chart-pct" style="color:${c}">${score}%</div>
          </div>`;
      }).join("")}
    </div>`;

  document.getElementById("resultCard").classList.remove("hidden");

  // Animate bars in after render
  requestAnimationFrame(() => {
    grid.querySelectorAll(".chart-bar-fill").forEach(bar => {
      const target = bar.style.width;
      bar.style.width = "0%";
      requestAnimationFrame(() => { bar.style.width = target; });
    });
  });
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function showLoader(on) {
  document.getElementById("loader").classList.toggle("hidden", !on);
  document.getElementById("predictBtn").disabled = on;
}
function hideResult() { document.getElementById("resultCard").classList.add("hidden"); }
function showError(msg) {
  const el = document.getElementById("errorMsg");
  el.textContent = "⚠️ " + msg;
  el.classList.remove("hidden");
}
function hideError() { document.getElementById("errorMsg").classList.add("hidden"); }
