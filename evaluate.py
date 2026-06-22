"""
evaluate.py — Standalone evaluation of the saved model.

Usage:
    python evaluate.py
"""
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model

DATASET_DIR = "dataset"
MODEL_PATH  = "model.h5"
IMG_SIZE    = 128
CLASSES     = ["Biodegradable", "Non-biodegradable", "Recyclable", "Hazardous"]

def load_test_data():
    images, labels = [], []
    for idx, category in enumerate(CLASSES):
        folder = os.path.join(DATASET_DIR, category)
        if not os.path.exists(folder):
            continue
        files = os.listdir(folder)
        # Use last 20% as a held-out test set (mirrors train.py split)
        test_files = files[int(len(files) * 0.8):]
        for fname in test_files:
            img = cv2.imread(os.path.join(folder, fname))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(idx)
    return np.array(images, dtype="float32") / 255.0, np.array(labels)

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] {MODEL_PATH} not found. Run train.py first.")
        return

    print("Loading model…")
    model = load_model(MODEL_PATH)

    print("Loading test data…")
    X, y_true = load_test_data()
    if len(X) == 0:
        print("[ERROR] No test data found in dataset/")
        return

    y_pred_prob = model.predict(X, verbose=1)
    y_pred      = np.argmax(y_pred_prob, axis=1)

    print("\n── Classification Report ──")
    print(classification_report(y_true, y_pred, target_names=CLASSES))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Confusion Matrix — Evaluation")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    os.makedirs("static", exist_ok=True)
    plt.savefig("static/confusion_matrix.png")
    plt.show()
    print("Confusion matrix saved → static/confusion_matrix.png")

if __name__ == "__main__":
    main()
