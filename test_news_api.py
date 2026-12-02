from app.news_api import fetch_news

topic = "Artificial Intelligence"

articles = fetch_news(topic)

print(f"\nTotal Articles Found: {len(articles)}\n")

for i, article in enumerate(articles, start=1):
    print("=" * 70)
    print(f"Article {i}")
    print(f"Title      : {article.get('title')}")
    print(f"Source     : {article.get('source', {}).get('name')}")
    print(f"Published  : {article.get('publishedAt')}")