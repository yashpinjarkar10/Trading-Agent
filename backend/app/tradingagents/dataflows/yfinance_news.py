"""yfinance-based news data fetching functions."""

import logging
import re
from email.utils import parsedate_to_datetime
from typing import Optional
from urllib.parse import quote

import feedparser
import requests
import yfinance as yf
from datetime import datetime, timezone
from itertools import chain, zip_longest
from dateutil.relativedelta import relativedelta

from app.symbols import company

from .config import get_config
from .stockstats_utils import yf_retry

logger = logging.getLogger(__name__)


def _extract_article_data(article: dict) -> dict:
    """Extract article data from yfinance news format (handles nested 'content' structure)."""
    # Handle nested content structure
    if "content" in article:
        content = article["content"]
        title = content.get("title", "No title")
        summary = content.get("summary", "")
        provider = content.get("provider", {})
        publisher = provider.get("displayName", "Unknown")

        # Get URL from canonicalUrl or clickThroughUrl
        url_obj = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
        link = url_obj.get("url", "")

        # Get publish date
        pub_date_str = content.get("pubDate", "")
        pub_date = None
        if pub_date_str:
            try:
                pub_date = datetime.fromisoformat(pub_date_str.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                pass

        return {
            "title": title,
            "summary": summary,
            "publisher": publisher,
            "link": link,
            "pub_date": pub_date,
        }
    else:
        # Fallback for flat structure
        return {
            "title": article.get("title", "No title"),
            "summary": article.get("summary", ""),
            "publisher": article.get("publisher", "Unknown"),
            "link": article.get("link", ""),
            "pub_date": datetime.fromtimestamp(article["providerPublishTime"], timezone.utc)
            if article.get("providerPublishTime") else None,
        }


ENOUGH_STORIES = 5
# Permanent price pages that Google lists as if they were news.
_PRICE_PAGE = re.compile(r"(share|stock) price|stock analysis|price & chart|option chain|market cap", re.I)


def _yahoo_company_news(ticker: str, limit: int) -> list[dict]:
    articles = yf_retry(lambda: yf.Ticker(ticker).get_news(count=limit))
    return [_extract_article_data(a) for a in articles or []]


def _google_company_news(ticker: str, limit: int) -> list[dict]:
    """Fills in where Yahoo is thin, which is most Indian companies."""
    info = company(ticker)
    name = info.get("longName") or info.get("shortName")
    if not name:
        return []
    name = re.sub(r"[,.]?\s+(Limited|Ltd|Inc|Corporation|Corp|plc)\.?$", "", name, flags=re.I)
    region = "hl=en-IN&gl=IN&ceid=IN:en" if ticker.endswith((".NS", ".BO")) else "hl=en-US&gl=US&ceid=US:en"
    query = quote(f'"{name}" when:7d')
    response = requests.get(f"https://news.google.com/rss/search?q={query}&{region}", timeout=10)
    response.raise_for_status()

    stories = []
    for entry in feedparser.parse(response.content).entries:
        publisher = (entry.get("source") or {}).get("title", "Unknown")
        title = entry.title.removesuffix(f" - {publisher}")
        if not _PRICE_PAGE.search(title):
            stories.append({
                "title": title, "summary": "", "publisher": publisher, "link": "",
                "pub_date": parsedate_to_datetime(entry.published) if entry.get("published") else None,
            })
    return stories[:limit]


def get_news_yfinance(
    ticker: str,
    start_date: str,
    end_date: str,
) -> str:
    """
    Retrieve news for a specific stock ticker using yfinance.

    Args:
        ticker: Stock ticker symbol (e.g., "AAPL")
        start_date: Start date in yyyy-mm-dd format
        end_date: End date in yyyy-mm-dd format

    Returns:
        Formatted string containing news articles
    """
    article_limit = get_config()["news_article_limit"]
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d") + relativedelta(days=1)

    def in_range(stories):
        return [s for s in stories if s["pub_date"] and start_dt <= s["pub_date"].replace(tzinfo=None) <= end_dt]

    stories, working = [], False
    for source in (_yahoo_company_news, _google_company_news):
        try:
            seen = {s["title"] for s in stories}
            stories += [s for s in in_range(source(ticker, article_limit)) if s["title"] not in seen]
            working = True
        except Exception as exc:
            logger.warning("%s failed for %s: %s", source.__name__, ticker, exc)
        if len(stories) >= ENOUGH_STORIES:
            break

    if not working:
        return f"<news for {ticker} unavailable right now. Say so and do not guess the headlines.>"
    if not stories:
        return f"No news found for {ticker} between {start_date} and {end_date}"

    text = ""
    for story in stories[:article_limit]:
        text += f"### {story['title']} (source: {story['publisher']}, {story['pub_date']:%Y-%m-%d})\n"
        if story["summary"]:
            text += f"{story['summary']}\n"
        if story["link"]:
            text += f"Link: {story['link']}\n"
        text += "\n"
    return f"## {ticker} News, from {start_date} to {end_date}:\n\n{text}"


def get_global_news_yfinance(
    curr_date: str,
    look_back_days: Optional[int] = None,
    limit: Optional[int] = None,
) -> str:
    """
    Retrieve global/macro economic news using yfinance Search.

    Args:
        curr_date: Current date in yyyy-mm-dd format
        look_back_days: Number of days to look back. ``None`` falls back to
            ``global_news_lookback_days`` from the active config.
        limit: Maximum number of articles to return. ``None`` falls back to
            ``global_news_article_limit`` from the active config.

    Returns:
        Formatted string containing global news articles
    """
    config = get_config()
    if look_back_days is None:
        look_back_days = config["global_news_lookback_days"]
    if limit is None:
        limit = config["global_news_article_limit"]
    search_queries = config["global_news_queries"]

    curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    start_dt = curr_dt - relativedelta(days=look_back_days)
    end_dt = curr_dt + relativedelta(days=1)

    by_topic = []
    for query in search_queries:
        try:
            found = yf_retry(lambda: yf.Search(query, news_count=limit, enable_fuzzy_query=True)).news
        except Exception as exc:
            logger.warning("News search failed for %r: %s", query, exc)
            continue
        by_topic.append([_extract_article_data(a) for a in found or []])

    if not by_topic:
        return "Global news is unavailable right now."

    # One story from each topic in turn, so no single topic fills the list.
    stories, seen = [], set()
    for story in chain.from_iterable(zip_longest(*by_topic)):
        if not story or story["title"] in seen or not story["pub_date"]:
            continue
        if start_dt <= story["pub_date"].replace(tzinfo=None) <= end_dt:
            seen.add(story["title"])
            stories.append(story)

    if not stories:
        return f"No global news found for {curr_date}"

    text = ""
    for story in stories[:limit]:
        text += f"### {story['title']} (source: {story['publisher']}, {story['pub_date']:%Y-%m-%d})\n"
        if story["summary"]:
            text += f"{story['summary']}\n"
        if story["link"]:
            text += f"Link: {story['link']}\n"
        text += "\n"
    return f"## Global Market News, from {start_dt:%Y-%m-%d} to {curr_date}:\n\n{text}"
