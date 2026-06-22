"""
train.py — CNN model training for waste classification.

Dataset format expected:
    dataset/
        Biodegradable/   *.jpg
        Non-biodegradable/ *.jpg
        Recyclable/      *.jpg
        Hazardous/       *.jpg

Outputs: model.h5
"""
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten,
                                     Dense, Dropout, BatchNormalization)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import tensorflow as tf

# ── Config ─────────────────────────────────────────────────────────────────
DATASET_DIR = "dataset"
MODEL_PATH  = "model.h5"
IMG_SIZE    = 128
BATCH_SIZE  = 32
EPOCHS      = 30
CLASSES     = ["Biodegradable", "Non-biodegradable", "Recyclable", "Hazardous"]

# ── 1. Load & preprocess images ─────────────────────────────────────────────
def load_dataset():
    images, labels = [], []
    for idx, category in enumerate(CLASSES):
        folder = os.path.join(DATASET_DIR, category)
        if not os.path.exists(folder):
            print(f"[WARNING] Folder not found: {folder}")
            continue
        for fname in os.listdir(folder):
            fpath = os.path.join(folder, fname)
            img = cv2.imread(fpath)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(idx)
    images = np.array(images, dtype="float32") / 255.0   # normalize to [0,1]
    labels = np.array(labels)
    print(f"Loaded {len(images)} images across {len(CLASSES)} classes.")
    return images, labels

# ── 2. Build CNN ─────────────────────────────────────────────────────────────
def build_model(num_classes):
    model = Sequential([
        # Block 1
        Conv2D(32, (3,3), activation="relu", padding="same", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        BatchNormalization(),
        Conv2D(32, (3,3), activation="relu", padding="same"),
        MaxPooling2D(2,2),
        Dropout(0.25),

        # Block 2
        Conv2D(64, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(64, (3,3), activation="relu", padding="same"),
        MaxPooling2D(2,2),
        Dropout(0.25),

        # Block 3
        Conv2D(128, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2,2),
        Dropout(0.40),

        # Classifier head
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(num_classes, activation="softmax")
    ])
    model.compile(optimizer="adam",
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()
    return model

# ── 3. Train ─────────────────────────────────────────────────────────────────
def train():
    images, labels = load_dataset()
    y_cat = to_categorical(labels, num_classes=len(CLASSES))

    X_train, X_test, y_train, y_test, lbl_train, lbl_test = train_test_split(
        images, y_cat, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Augmentation only on training data
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True
    )
    datagen.fit(X_train)

    model = build_model(len(CLASSES))

    callbacks = [
        EarlyStopping(patience=6, restore_best_weights=True, monitor="val_accuracy"),
        ReduceLROnPlateau(factor=0.5, patience=3, monitor="val_loss")
    ]

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        callbacks=callbacks
    )

    model.save(MODEL_PATH)
    print(f"\nModel saved → {MODEL_PATH}")

    # ── 4. Evaluate ────────────────────────────────────────────────────────
    evaluate(model, X_test, y_test, lbl_test, history)

def evaluate(model, X_test, y_test, lbl_test, history):
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy : {acc:.4f}")
    print(f"Test Loss     : {loss:.4f}")

    y_pred_prob = model.predict(X_test)
    y_pred      = np.argmax(y_pred_prob, axis=1)

    print("\nClassification Report:")
    print(classification_report(lbl_test, y_pred, target_names=CLASSES))

    # Confusion matrix
    cm = confusion_matrix(lbl_test, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("static/confusion_matrix.png")
    print("Confusion matrix saved → static/confusion_matrix.png")

    # Training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history["accuracy"],     label="Train")
    ax1.plot(history.history["val_accuracy"], label="Val")
    ax1.set_title("Accuracy")
    ax1.legend()
    ax2.plot(history.history["loss"],     label="Train")
    ax2.plot(history.history["val_loss"], label="Val")
    ax2.set_title("Loss")
    ax2.legend()
    plt.tight_layout()
    plt.savefig("static/training_curves.png")
    print("Training curves saved → static/training_curves.png")

if __name__ == "__main__":
    train()
