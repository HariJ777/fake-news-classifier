"""
app.py
------
Flask REST API for the Fake News Classifier.

Start server:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import json
import joblib
import re
from flask import Flask, request, jsonify, render_template

# ─────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────
BASE_DIR   = os.path.dirname(__file__)
MODEL_DIR  = os.path.join(BASE_DIR, "model")
PIPELINE_PATH = os.path.join(MODEL_DIR, "pipeline.pkl")
SAMPLES_PATH  = os.path.join(MODEL_DIR, "sample_news.json")

app = Flask(__name__)

# Load model at startup
pipeline = None
if os.path.exists(PIPELINE_PATH):
    pipeline = joblib.load(PIPELINE_PATH)
    print("✓ Model loaded successfully.")
else:
    print("⚠  Model not found. Run 'python train_model.py' first.")


# ─────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if pipeline is None:
        return jsonify({
            "error": "Model not trained yet. Run 'python train_model.py' first."
        }), 503

    data = request.get_json(force=True, silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided."}), 400
    if len(text) < 10:
        return jsonify({"error": "Text too short to classify. Please provide more context."}), 400

    cleaned = clean_text(text)
    proba   = pipeline.predict_proba([cleaned])[0]   # [P(REAL), P(FAKE)]

    label_idx   = int(proba.argmax())
    label       = "FAKE" if label_idx == 1 else "REAL"
    confidence  = float(proba[label_idx])

    return jsonify({
        "label":       label,
        "confidence":  round(confidence, 4),
        "probabilities": {
            "REAL": round(float(proba[0]), 4),
            "FAKE": round(float(proba[1]), 4),
        },
        "word_count": len(text.split()),
    })


@app.route("/samples")
def samples():
    if not os.path.exists(SAMPLES_PATH):
        return jsonify({"error": "Sample file not found. Run train_model.py first."}), 404
    with open(SAMPLES_PATH) as f:
        return jsonify(json.load(f))


@app.route("/health")
def health():
    return jsonify({
        "status":      "ok",
        "model_loaded": pipeline is not None,
    })


# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
