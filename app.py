"""
app.py — Flask backend for AI Waste Management System.

Routes:
    GET  /           → Main UI page
    POST /predict    → Accept image, return prediction JSON
    GET  /history    → Prediction history from MySQL
    GET  /history-page → History HTML page
"""
import os
import io
import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
from datetime import datetime
from db_config import get_connection, init_db

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB limit

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
CLASSES   = ["Biodegradable", "Non-biodegradable", "Recyclable", "Hazardous"]
IMG_SIZE  = 128
MODEL_PATH = "model.h5"

# Load model once at startup
model = None

def get_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"{MODEL_PATH} not found. Run train.py first.")
        model = load_model(MODEL_PATH)
    return model

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(file_bytes):
    """Decode, resize, and normalize image for model input."""
    np_arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image file.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)   # shape: (1, 128, 128, 3)

def save_prediction(filename, label, confidence):
    """Persist prediction record to MySQL."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO predictions (filename, predicted_label, confidence) VALUES (%s, %s, %s)",
        (filename, label, float(confidence))
    )
    conn.commit()
    cursor.close()
    conn.close()

# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid or unsupported file type."}), 400

    try:
        file_bytes = file.read()
        img_tensor = preprocess_image(file_bytes)

        net = get_model()
        preds = net.predict(img_tensor, verbose=0)[0]       # shape: (4,)
        idx        = int(np.argmax(preds))
        label      = CLASSES[idx]
        confidence = float(preds[idx]) * 100

        # Save uploaded file
        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        with open(save_path, "wb") as f:
            f.write(file_bytes)

        save_prediction(filename, label, confidence)

        return jsonify({
            "label":      label,
            "confidence": round(confidence, 2),
            "all_scores": {CLASSES[i]: round(float(preds[i]) * 100, 2) for i in range(len(CLASSES))}
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/history")
def history_api():
    """Return prediction history as JSON."""
    try:
        conn   = get_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 100")
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        # Convert datetime to string for JSON serialization
        for row in rows:
            row["timestamp"] = row["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
        return jsonify(rows)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/history-page")
def history_page():
    return render_template("history.html")

if __name__ == "__main__":
    os.makedirs("uploads", exist_ok=True)
    init_db()
    app.run(debug=True, host="0.0.0.0", port=5000)
