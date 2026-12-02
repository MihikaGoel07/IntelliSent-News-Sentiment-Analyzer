import requests
from config import NEWS_API_KEY, NEWS_API_URL


def fetch_news(topic, page_size=10):
    params = {
        "q": topic,
        "language": "en",
        "pageSize": page_size,
        "apiKey": NEWS_API_KEY,
    }

    response = requests.get(NEWS_API_URL, params=params)

    if response.status_code != 200:
        raise Exception(f"News API Error: {response.text}")

    data = response.json()

    return data.get("articles", [])