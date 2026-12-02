import sys
from pathlib import Path

# Add the project root directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pickle

from app.preprocessing import clean_text


def test_model_loads():
    assert Path('models/model.pkl').exists()
    try:
        with open('models/model.pkl', 'rb') as f:
            model = pickle.load(f)

        assert model is not None
        print("Model loaded successfully")

    except Exception as e:
        pytest.fail(f"Failed to load model: {e}")


def test_model_accuracy():
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)

    with open('models/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)

    import pandas as pd
    df = pd.read_csv(
        'data/twitter_training.csv',
        header=None,
        names=['id', 'entity', 'sentiment', 'text']
    )

    df = df.dropna(subset=['text'])

    from sklearn.model_selection import train_test_split
    X = df['text']
    y = df['sentiment']
    X, X_test, y, y_test = train_test_split(
        X, y, test_size=0.2,
        random_state=42
    )

    # Apply the same cleaning used at training time - previously this
    # test fed raw, uncleaned text into a vectorizer that was fitted on
    # cleaned text, which understated accuracy.
    X_test_cleaned = X_test.apply(clean_text)
    X_test_vec = vectorizer.transform(X_test_cleaned)

    accuracy = model.score(X_test_vec, y_test)

    print(f"Model accuracy: {accuracy:.2%}")

    assert accuracy >= 0.8, f"Accuracy {accuracy:.2%} is below 80%"


def test_vectorizer():
    with open('models/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)

    sample_text = ["I love this"]

    result = vectorizer.transform(sample_text)

    assert result is not None, "Vectorizer returned None"

    # max_features=10000 in train_model.py, so the vectorizer can have
    # up to 10000 columns - not exactly 1000. Check it produced *some*
    # reasonable number of features instead of a hardcoded wrong value.
    assert result.shape[1] > 0, "Vectorizer produced no features"

    print("vectorizer works correctly")


def test_prediction_format():
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)

    with open('models/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)

    sample = vectorizer.transform([clean_text("Good movie")])

    prediction = model.predict(sample)[0]

    assert isinstance(prediction, str), "Prediction is not string"

    print(f"Prediction format valid: {prediction}")

if __name__ == "__main__":
    test_model_loads()
    test_model_accuracy()
    test_vectorizer()
    test_prediction_format()

    print("\nAll tests passed successfully!")