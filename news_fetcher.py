"""Google News RSS fetcher — pure Python, no Temporal dependency."""

from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import feedparser

GOOGLE_NEWS_RSS = (
    "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
)


def fetch_news(query: str, freshness_minutes: int) -> list[dict]:
    """Fetch articles from Google News RSS for a query.

    Returns list of dicts with keys: title, link, published, source, guid.
    Filters out articles older than freshness_minutes.
    """
    url = GOOGLE_NEWS_RSS.format(query=quote(query))
    feed = feedparser.parse(url)
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=freshness_minutes)

    articles = []
    for entry in feed.entries:
        published_parsed = entry.get("published_parsed")
        if published_parsed:
            pub_dt = datetime(*published_parsed[:6], tzinfo=timezone.utc)
            if pub_dt < cutoff:
                continue

        articles.append({
            "title": entry.get("title", ""),
            "link": entry.get("link", ""),
            "published": entry.get("published", ""),
            "source": entry.get("source", {}).get("title", "Unknown")
            if isinstance(entry.get("source"), dict)
            else str(entry.get("source", "Unknown")),
            "guid": entry.get("id", entry.get("link", "")),
        })

    return articles
