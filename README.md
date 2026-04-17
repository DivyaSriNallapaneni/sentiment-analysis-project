# Sentiment Analysis Mini Project
**TechX AI Engineering Basics Assignment**  
**Author:** Divya Nallapaneni

---

## Overview

A Python sentiment analysis tool that classifies text as **Positive**, **Negative**, or **Neutral** using **TextBlob**. Includes input validation, a 12-sentence test suite, and an optional FastAPI REST endpoint.

---

## Tech Stack

| Component | Choice | Reason |
|-----------|--------|--------|
| NLP Library | TextBlob 0.18 | Lightweight, no GPU needed, built-in polarity scoring |
| API Framework | FastAPI (optional) | Modern, auto-docs, Pydantic validation |
| Python | 3.9+ | f-strings, type hints |

---

## Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/sentiment-analysis-techx.git
cd sentiment-analysis-techx
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
python -m textblob.download_corpora   # Downloads TextBlob's NLTK data
```

### 4. Run the test suite (main deliverable)
```bash
python sentiment_analyzer.py
```

Expected output: a formatted report showing 12 predictions, accuracy summary, and analysis of edge cases.

### 5. (Optional) Run the REST API
```bash
uvicorn api:app --reload
```
Then send a POST request:
```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
     -H "Content-Type: application/json" \
     -d '{"text": "I love this so much!"}'
```
Response:
```json
{"sentiment": "Positive", "polarity": 0.5, "subjectivity": 0.6, "error": null}
```

---

## How It Works

```
Input text
    │
    ▼
Input Validation ──► error response if empty / non-string
    │
    ▼
TextBlob.sentiment  ──► polarity ∈ [-1.0, +1.0]
    │
    ▼
Threshold Classification
    polarity > +0.05  →  Positive
    polarity < -0.05  →  Negative
    otherwise         →  Neutral
    │
    ▼
Return {sentiment, polarity, subjectivity}
```

---

## Test Results

12 sentences tested: 4 positive, 4 negative, 4 neutral.  
See `sentiment_analyzer.py` → `run_tests()` for the full report.

---

## Analysis of Uncertain Predictions

**1. Factual neutral sentences with opinion-adjacent words**  
Declarative sentences (e.g., "The report contains data from the last three fiscal quarters") may receive small non-zero polarity scores because individual words carry subtle weights in TextBlob's lexicon. A wider neutral band or a context-aware model (VADER, RoBERTa) mitigates this.

**2. Implicit or sarcastic negativity**  
TextBlob cannot detect sarcasm or negativity expressed without explicitly negative words (e.g., "Great, another Monday"). Fine-tuned transformer models handle this far better.

---

## Project Structure

```
sentiment-analysis-techx/
├── sentiment_analyzer.py   # Core logic + test suite
├── api.py                  # Optional FastAPI wrapper
├── requirements.txt
└── README.md
```
