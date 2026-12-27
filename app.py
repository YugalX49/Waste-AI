"""
app.py — AI Waste Management System — Full multi-page Flask backend.
"""
import os, json
import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template, Response
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
from datetime import datetime, timedelta
import csv, io
from db_config import get_connection, init_db

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
CLASSES    = ["Biodegradable", "Non-biodegradable", "Recyclable", "Hazardous"]
IMG_SIZE   = 128
MODEL_PATH = "model.h5"
model      = None

def get_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"{MODEL_PATH} not found. Run train.py first.")
        model = load_model(MODEL_PATH)
    return model

def allowed_file(f):
    return "." in f and f.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(file_bytes):
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image file.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return np.expand_dims(img.astype("float32") / 255.0, axis=0)

def save_prediction(filename, label, confidence):
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute(
        "INSERT INTO predictions (filename, predicted_label, confidence) VALUES (%s,%s,%s)",
        (filename, label, float(confidence))
    )
    conn.commit(); cur.close(); conn.close()

def db_rows(query, params=()):
    conn = get_connection()
    cur  = conn.cursor(dictionary=True)
    cur.execute(query, params)
    rows = cur.fetchall()
    cur.close(); conn.close()
    return rows

# ── Page routes ───────────────────────────────────────────────────────────────
@app.route("/")
def home():        return render_template("home.html")

@app.route("/classify")
def classify():    return render_template("classify.html")

@app.route("/analytics")
def analytics():   return render_template("analytics.html")

@app.route("/history-page")
def history_page():return render_template("history.html")

@app.route("/guide")
def guide():       return render_template("guide.html")

@app.route("/about")
def about():       return render_template("about.html")

# ── API: predict ──────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided."}), 400
    file = request.files["image"]
    if not file.filename or not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type."}), 400
    try:
        raw        = file.read()
        tensor     = preprocess_image(raw)
        preds      = get_model().predict(tensor, verbose=0)[0]
        idx        = int(np.argmax(preds))
        label      = CLASSES[idx]
        confidence = float(preds[idx]) * 100
        filename   = secure_filename(file.filename)
        with open(os.path.join(app.config["UPLOAD_FOLDER"], filename), "wb") as f:
            f.write(raw)
        try:
            save_prediction(filename, label, confidence)
        except Exception:
            pass
        return jsonify({
            "label":      label,
            "confidence": round(confidence, 2),
            "all_scores": {CLASSES[i]: round(float(preds[i])*100, 2) for i in range(4)}
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── API: history (JSON) ───────────────────────────────────────────────────────
@app.route("/history")
def history_api():
    try:
        rows = db_rows("SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 200")
        for r in rows:
            r["timestamp"] = r["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
        return jsonify(rows)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── API: stats for home + analytics ──────────────────────────────────────────
@app.route("/api/stats")
def api_stats():
    try:
        rows = db_rows("SELECT predicted_label, confidence, timestamp FROM predictions")
        total = len(rows)
        if total == 0:
            return jsonify({"total": 0, "by_label": {}, "daily": [], "recyclable_pct": 0, "compostable_pct": 0, "hazardous_count": 0})

        by_label = {}
        for r in rows:
            lbl = r["predicted_label"]
            by_label[lbl] = by_label.get(lbl, 0) + 1

        # Daily counts last 7 days
        today = datetime.now().date()
        daily = []
        for i in range(6, -1, -1):
            d = today - timedelta(days=i)
            count = sum(1 for r in rows if r["timestamp"].date() == d)
            daily.append({"date": d.strftime("%b %d"), "count": count})

        recyclable_pct  = round(by_label.get("Recyclable", 0)    / total * 100, 1)
        compostable_pct = round(by_label.get("Biodegradable", 0) / total * 100, 1)
        hazardous_count = by_label.get("Hazardous", 0)

        return jsonify({
            "total": total,
            "by_label": by_label,
            "daily": daily,
            "recyclable_pct":  recyclable_pct,
            "compostable_pct": compostable_pct,
            "hazardous_count": hazardous_count,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── API: delete single record ─────────────────────────────────────────────────
@app.route("/api/history/<int:rid>", methods=["DELETE"])
def delete_record(rid):
    try:
        conn = get_connection()
        cur  = conn.cursor()
        cur.execute("DELETE FROM predictions WHERE id=%s", (rid,))
        conn.commit(); cur.close(); conn.close()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── API: clear all history ────────────────────────────────────────────────────
@app.route("/api/history/clear", methods=["DELETE"])
def clear_history():
    try:
        conn = get_connection()
        cur  = conn.cursor()
        cur.execute("DELETE FROM predictions")
        conn.commit(); cur.close(); conn.close()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── API: export CSV ───────────────────────────────────────────────────────────
@app.route("/api/history/export")
def export_csv():
    try:
        rows = db_rows("SELECT id, filename, predicted_label, confidence, timestamp FROM predictions ORDER BY timestamp DESC")
        buf  = io.StringIO()
        w    = csv.writer(buf)
        w.writerow(["ID", "Filename", "Predicted Label", "Confidence (%)", "Timestamp"])
        for r in rows:
            w.writerow([r["id"], r["filename"], r["predicted_label"],
                        round(r["confidence"], 2), r["timestamp"].strftime("%Y-%m-%d %H:%M:%S")])
        buf.seek(0)
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=waste_history.csv"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    os.makedirs("uploads", exist_ok=True)
    try:
        init_db()
        print("[DB] MySQL connected.")
    except Exception as e:
        print(f"[DB WARNING] {e}\n[DB WARNING] History/analytics features disabled.")
    app.run(debug=True, host="0.0.0.0", port=5000)
