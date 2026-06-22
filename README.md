# AI Based Waste Management System

Classifies waste images into **Biodegradable**, **Non-biodegradable**, **Recyclable**, and **Hazardous** using a CNN trained with TensorFlow/Keras. A Flask backend serves a web UI; predictions are stored in MySQL.

---

## Project Structure

```
ai based/
├── app.py                  # Flask app (routes: /, /predict, /history, /history-page)
├── train.py                # Dataset loading, CNN training, evaluation
├── evaluate.py             # Standalone evaluation script
├── db_config.py            # MySQL config & init
├── requirements.txt
├── dataset/                # ← Place your dataset here
│   ├── Biodegradable/
│   ├── Non-biodegradable/
│   ├── Recyclable/
│   └── Hazardous/
├── uploads/                # Auto-created — stores uploaded images
├── templates/
│   ├── index.html          # Main classifier UI
│   └── history.html        # Prediction history page
└── static/
    ├── style.css
    ├── app.js
    ├── confusion_matrix.png   # Generated after training
    └── training_curves.png    # Generated after training
```

---

## Prerequisites

- Python 3.10+
- MySQL Server (running locally)
- A GPU is optional but speeds up training

---

## Setup Instructions

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure MySQL

Open `db_config.py` and update your credentials:

```python
DB_CONFIG = {
    "host":     "localhost",
    "user":     "root",       # your MySQL username
    "password": "",           # your MySQL password
    "database": "waste_db"
}
```

The database and table are created automatically on first run.

### 3. Prepare the dataset

Organise images in the following structure (standard folder format):

```
dataset/
    Biodegradable/      *.jpg / *.png
    Non-biodegradable/  *.jpg / *.png
    Recyclable/         *.jpg / *.png
    Hazardous/          *.jpg / *.png
```

Recommended minimum: **200+ images per class**.

> **Suggested public dataset:** [Garbage Classification on Kaggle](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification) — rename/merge folders to match the four class names above.

### 4. Train the model

```bash
python train.py
```

This will:
- Load and augment the dataset
- Train the CNN for up to 30 epochs (early stopping enabled)
- Save `model.h5`
- Print accuracy / precision / recall
- Save `static/confusion_matrix.png` and `static/training_curves.png`

### 5. Run the Flask app

```bash
python app.py
```

Open your browser at: **http://localhost:5000**

---

## Usage

| Page | URL | Description |
|------|-----|-------------|
| Classifier | `http://localhost:5000/` | Upload or capture an image and get a prediction |
| History (UI) | `http://localhost:5000/history-page` | View all past predictions in a table |
| History (API) | `http://localhost:5000/history` | JSON response with last 100 predictions |
| Predict (API) | `POST /predict` | Send `multipart/form-data` with field `image` |

### Example API call

```bash
curl -X POST http://localhost:5000/predict \
     -F "image=@/path/to/waste.jpg"
```

Response:
```json
{
  "label": "Recyclable",
  "confidence": 94.3,
  "all_scores": {
    "Biodegradable": 1.2,
    "Non-biodegradable": 3.1,
    "Recyclable": 94.3,
    "Hazardous": 1.4
  }
}
```

---

## Evaluation

Run after training to regenerate metrics on the held-out test set:

```bash
python evaluate.py
```

Outputs:
- **Accuracy, Precision, Recall, F1** per class (classification report)
- **Confusion matrix** saved to `static/confusion_matrix.png`

---

## CNN Architecture

| Layer | Details |
|-------|---------|
| Input | 128 × 128 × 3 |
| Conv Block 1 | 2 × Conv2D(32) + BN + MaxPool + Dropout(0.25) |
| Conv Block 2 | 2 × Conv2D(64) + BN + MaxPool + Dropout(0.25) |
| Conv Block 3 | Conv2D(128) + BN + MaxPool + Dropout(0.40) |
| Dense | 256 units + Dropout(0.5) |
| Output | Softmax(4) |

- Optimizer: Adam
- Loss: Categorical Cross-entropy
- Augmentation: rotation, shift, zoom, horizontal flip
- Callbacks: EarlyStopping (patience=6), ReduceLROnPlateau

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `model.h5 not found` | Run `python train.py` first |
| MySQL connection error | Check credentials in `db_config.py` and ensure MySQL is running |
| Camera not working | Use HTTPS or localhost; browser blocks camera on plain HTTP non-localhost |
| CUDA/GPU errors | Set `CUDA_VISIBLE_DEVICES=-1` to force CPU: `set CUDA_VISIBLE_DEVICES=-1 && python app.py` |
