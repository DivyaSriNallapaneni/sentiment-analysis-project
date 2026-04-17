"""
Optional FastAPI wrapper for the sentiment analyzer.
Run with: uvicorn api:app --reload
Then POST to http://127.0.0.1:8000/analyze
"""

try:
    from fastapi import FastAPI
    from pydantic import BaseModel
except ImportError:
    raise SystemExit("Install FastAPI first: pip install fastapi uvicorn")

from sentiment_analyzer import analyze_sentiment

app = FastAPI(title="Sentiment Analysis API", version="1.0.0")


class TextInput(BaseModel):
    text: str


@app.get("/")
def root():
    return {"message": "Sentiment Analysis API is running. POST to /analyze"}


@app.post("/analyze")
def analyze(payload: TextInput):
    result = analyze_sentiment(payload.text)
    if result["error"]:
        return {"error": result["error"]}, 400
    return result
