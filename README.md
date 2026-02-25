# 🛡️ FakeGuard — AI Fake News Classifier

A fully functional **fake news classifier** web application built with Python (Flask + scikit-learn) and a premium dark-mode frontend.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.x-lightgrey?logo=flask)](https://flask.palletsprojects.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LR-orange?logo=scikit-learn)](https://scikit-learn.org)

---

## ✨ Features

- 🔍 **Instant classification** — paste any headline or article and get a REAL / FAKE verdict
- 📊 **Confidence score** — animated SVG ring + probability bars for REAL and FAKE
- 🎲 **Demo samples** — one-click loading of real and fake example articles
- 📋 **History panel** — last 10 analyses stored in browser `localStorage`
- 📋 **Copy result** — clipboard export of verdict + confidence
- 🌑 **Premium dark-mode UI** — glassmorphism cards, smooth animations, responsive layout

---

## 🧠 How It Works

| Step | Detail |
|------|--------|
| **Text input** | User pastes a news headline or article body |
| **TF-IDF vectoriser** | Converts text into weighted unigram + bigram feature vectors (30k features) |
| **Logistic Regression** | Classifies as REAL (0) or FAKE (1) with probability output |
| **REST API** | Flask `/predict` endpoint returns label + confidence + word count |
| **Frontend** | JavaScript animates the result card, confidence ring, and probability bars |

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/fake-news-classifier.git
cd fake-news-classifier
```

### 2. Install dependencies
```bash
pip install flask scikit-learn pandas numpy joblib requests
```

### 3. Train the model
```bash
python train_model.py
```
Expected output:
```
[1/5] Building training dataset …  Total samples: 300
[2/5] Cleaning text …
[3/5] Training TF-IDF + Logistic Regression pipeline …
[4/5] Evaluating …  Accuracy: 98.x%
[5/5] Saving model artefacts …
✅  Training complete!
```

### 4. Start the server
```bash
python app.py
```
Open **http://127.0.0.1:5000** in your browser.

---

## 📂 Project Structure

```
fake-news-classifier/
├── app.py               # Flask REST API (/predict, /samples, /health)
├── train_model.py       # Dataset builder + model training script
├── requirements.txt     # Python dependencies
├── model/               # Generated after training (gitignored)
│   ├── pipeline.pkl     # Trained TF-IDF + Logistic Regression pipeline
│   └── sample_news.json # Demo articles for the UI
├── templates/
│   └── index.html       # Main web page
└── static/
    ├── style.css        # Dark-mode premium CSS
    └── app.js           # Frontend logic (fetch, animations, history)
```

---

## 🔌 API Reference

### `POST /predict`
```json
// Request
{ "text": "Your news article or headline here." }

// Response
{
  "label": "FAKE",
  "confidence": 0.97,
  "probabilities": { "REAL": 0.03, "FAKE": 0.97 },
  "word_count": 14
}
```

### `GET /samples`
Returns 5 real and 5 fake demo articles for the "Try a Sample" button.

### `GET /health`
```json
{ "status": "ok", "model_loaded": true }
```

---

## ⚠️ Disclaimer

This tool is for **educational purposes only**. It was trained on a synthetic
dataset and should not be used as the sole arbiter of news truthfulness.
Always cross-check information with trusted, independent sources.

---

## 📄 License

MIT
