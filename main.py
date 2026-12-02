
import os
import pickle
import logging

from flask import Flask, request, jsonify
from flask_cors import CORS

from app.preprocessing import clean_text
from app.predictor import predict_sentiment
from app.news_api import fetch_news
from monitoring import PredictionMonitor

# -------------------------------
# IntelliSent Application Setup
# -------------------------------

app = Flask(__name__)

CORS(app, resources={r"/*": {"origins": "*"}})

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)
monitor = PredictionMonitor()

DEBUG_MODE = os.environ.get("DEBUG", "false").lower() in (
    "1", "true", "yes"
)

# -------------------------------
# Load ML Model
# -------------------------------

try:
    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("models/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    print("IntelliSent: ML model loaded successfully.")

except FileNotFoundError:
    logger.exception("Required model file not found.")
    raise SystemExit(
        "Model files not found. Check models/model.pkl "
        "and models/vectorizer.pkl."
    )

# -------------------------------
# Health Check
# -------------------------------

@app.route("/", methods=["GET"])
def health_check():
    return jsonify({
        "application": "IntelliSent",
        "message": "IntelliSent News Sentiment API is running",
        "status": "healthy"
    })

# -------------------------------
# Prediction Statistics
# -------------------------------

@app.route("/stats", methods=["GET"])
def stats():
    return jsonify(monitor.get_stats())

# -------------------------------
# Single Text Sentiment Prediction
# -------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not data or not isinstance(data.get("text"), str):
            return jsonify({
                "error": "Please provide a valid text field."
            }), 400

        text = data["text"].strip()

        if not text:
            return jsonify({"error": "Text cannot be empty."}), 400

        cleaned_text = clean_text(text)
        text_vector = vectorizer.transform([cleaned_text])

        prediction = model.predict(text_vector)[0]

        if not hasattr(model, "predict_proba"):
            return jsonify({
                "error": "The loaded model does not support confidence scores."
            }), 500

        confidence = float(model.predict_proba(text_vector).max())

        monitor.log_prediction(text, prediction, confidence)

        return jsonify({
            "text": text,
            "sentiment": str(prediction),
            "confidence": round(confidence, 4)
        })

    except Exception:
        logger.exception("Text sentiment prediction failed.")
        return jsonify({
            "error": "Unable to analyze the text."
        }), 500

# -------------------------------
# Live News Sentiment Analysis
# -------------------------------

@app.route("/news-sentiment", methods=["POST"])
def news_sentiment():
    try:
        data = request.get_json(silent=True)

        if not data or not isinstance(data.get("topic"), str):
            return jsonify({
                "error": "Please provide a valid topic field."
            }), 400

        topic = data["topic"].strip()

        if not topic:
            return jsonify({"error": "Topic cannot be empty."}), 400

        logger.info("News sentiment requested for topic: %s", topic)

        articles = fetch_news(topic)
        results = []

        for article in articles:
            title = article.get("title")

            if not title:
                continue

            prediction = predict_sentiment(title)

            sentiment = prediction["sentiment"]
            confidence = float(prediction["confidence"])

            monitor.log_prediction(
                title, sentiment, confidence
            )

            results.append({
                "title": title,
                "source": article.get("source", {}).get("name"),
                "published_at": article.get("publishedAt"),
                "url": article.get("url"),
                "sentiment": sentiment,
                "confidence": confidence
            })

        return jsonify({
            "application": "IntelliSent",
            "topic": topic,
            "total_articles": len(results),
            "articles": results
        })

    except Exception:
        logger.exception("Live news sentiment analysis failed.")
        return jsonify({
            "error": "Unable to fetch or analyze news. Check the API configuration and logs."
        }), 500

# -------------------------------
# Run IntelliSent
# -------------------------------

if __name__ == "__main__":
    print("=" * 50)
    print("IntelliSent - AI-Powered News Sentiment Analyzer")
    print("=" * 50)

    app.run(
        host="0.0.0.0",
        port=8000,
        debug=DEBUG_MODE
    )
