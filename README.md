
# IntelliSent — AI-Powered News Sentiment Analyzer

IntelliSent is a machine-learning-based NLP application for analyzing
sentiment in news headlines and text. It uses TF-IDF feature extraction
and a trained Scikit-learn classifier to generate sentiment predictions
and confidence scores.

## Features

- Live news headline analysis by topic
- Sentiment prediction for individual text inputs
- Confidence scores for predictions
- Prediction statistics and monitoring
- Flask REST API
- Docker-based deployment support

## Technology Stack

- Python
- Flask and Flask-CORS
- Scikit-learn
- TF-IDF
- Pandas and NumPy
- Requests
- Docker

## Project Setup

1. Create a virtual environment:

   `python -m venv venv`

2. Activate it on Windows:

   `venv\Scripts\activate`

3. Install dependencies:

   `pip install -r requirements.txt`

4. Ensure the trained model files exist:

   - `models/model.pkl`
   - `models/vectorizer.pkl`

5. Configure the required news API credentials
   according to your existing `app/news_api.py` implementation.

6. Start the application from the project root:

   `python main.py`

7. Open `http://localhost:8000/` to check the API status.

## API Endpoints

### GET /

Returns application status.

### POST /predict

Example request:

`{"text": "The company reported strong quarterly growth."}`

Returns the input text, predicted sentiment, and confidence score.

### POST /news-sentiment

Example request:

`{"topic": "artificial intelligence"}`

Fetches news articles for the requested topic and returns
their sentiment predictions.

### GET /stats

Returns prediction statistics collected by the monitoring module.

## Docker

The project includes Docker-related configuration.
Follow the instructions in the existing Docker configuration
to build and run the application.

## Notes

The supported sentiment labels, model training procedure,
dataset requirements, and deployment configuration depend
on the actual model and files included in this repository.
