"""Find stocks by name or symbol, and turn what people type into a Yahoo symbol.

Yahoo needs an exchange suffix (RELIANCE.NS). Nobody should have to know that,
so the search box, the chat and the reports all go through this module.
"""
from __future__ import annotations

import re
import warnings

import yfinance as yf

from app.cache import cache
from app.config.settings import settings

SEARCH_TTL = 6 * 3600

# Yahoo exchange code -> name people know. Listings elsewhere are mostly
# thinly traded copies of these, so search leaves them out.
EXCHANGES = {
    "NSI": "NSE", "BSE": "BSE",
    "NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ", "NYQ": "NYSE",
    "PCX": "NYSE Arca", "ASE": "NYSE American", "BTS": "Cboe",
    "LSE": "London", "TOR": "Toronto", "JPX": "Tokyo", "HKG": "Hong Kong",
    "GER": "Xetra", "ASX": "Australia", "PAR": "Paris", "AMS": "Amsterdam",
    "SES": "Singapore", "KSC": "Korea", "CCC": "Crypto",
    "SNP": "S&P", "DJI": "Dow Jones",
}
TYPES = {"EQUITY": "Stock", "ETF": "ETF", "INDEX": "Index", "CRYPTOCURRENCY": "Crypto"}

# Old names, nicknames and symbols that Yahoo's own search doesn't know.
ALIASES = {
    "ZOMATO": "ETERNAL.NS",
    "TATAMOTORS": "tata motors",
    "TATA MOTOR": "tata motors",
    "M&M": "M&M.NS",
    "MAHINDRA": "M&M.NS",
    "L&T": "LT.NS",
    "SBI": "SBIN.NS",
    "HUL": "HINDUNILVR.NS",
    "RIL": "RELIANCE.NS",
    "GOOGLE": "GOOGL",
    "FACEBOOK": "META",
    "BERKSHIRE": "BRK-B",
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "NIFTY": "^NSEI",
    "NIFTY50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "S&P": "^GSPC",
    "S&P 500": "^GSPC",
    "S&P500": "^GSPC",
}

_SYMBOL = re.compile(r"^\^?[A-Z0-9&]{1,20}([.\-][A-Z0-9]{1,6})*$")


class SymbolNotFound(ValueError):
    """Nothing on Yahoo Finance matches what was typed."""

    def __init__(self, text: str):
        super().__init__(f"No stock found for “{text}”.")


def clean(text: str) -> str:
    """Upper-case, and write share classes the way Yahoo does (BRK.B -> BRK-B)."""
    return re.sub(r"^([A-Z]+)\.([ABC])$", r"\1-\2", " ".join(text.split()).upper())


def short(symbol: str) -> str:
    """The symbol without Yahoo's exchange suffix: RELIANCE.NS -> RELIANCE."""
    return re.sub(r"(\.[A-Z]{1,3}|-USD)$", "", symbol).lstrip("^")


def _yahoo_search(text: str) -> list[dict]:
    found = []
    for q in yf.Search(text, max_results=20, news_count=0).quotes:
        symbol, kind = q.get("symbol", ""), TYPES.get(q.get("quoteType"))
        exchange = EXCHANGES.get(q.get("exchange"))
        if kind == "Index":
            exchange = exchange or q.get("exchDisp")
        # 0P... are fund share classes with unreadable symbols.
        if not kind or not exchange or symbol.startswith("0P"):
            continue
        found.append({
            "symbol": symbol,
            "ticker": short(symbol),
            "name": q.get("longname") or q.get("shortname") or symbol,
            "exchange": exchange,
            "type": kind,
        })
    return found


def search(text: str, limit: int = 10) -> list[dict]:
    """Suggestions for a half-typed name or symbol, best first."""
    query = clean(text)
    if not query:
        return []

    def load():
        alias = ALIASES.get(query)
        found = _yahoo_search(alias) if alias else []
        if alias and "." in alias or alias and alias.startswith("^"):
            found = [f for f in found if f["symbol"] == alias] or found[:1]
        seen = {f["symbol"] for f in found}
        found += [f for f in _yahoo_search(query) if f["symbol"] not in seen]
        return found

    return cache.get_or_set(f"search:{query}", load, SEARCH_TTL)[:limit]


def _has_prices(symbol: str) -> bool:
    return not yf.Ticker(symbol).history(period="1mo").empty


def resolve(text: str) -> str:
    """The Yahoo symbol for a symbol or company name. Raises SymbolNotFound."""
    query = clean(text or "")
    if not query:
        raise SymbolNotFound(text)

    def find():
        exact = bool(_SYMBOL.match(query))
        # Already complete (RELIANCE.NS, BTC-USD, ^NSEI): just check it trades.
        if exact and re.search(r"[.\-^]", query) and _has_prices(query):
            return query
        found = search(query, limit=20)
        for match in (
            lambda f: query in ALIASES,
            lambda f: f["symbol"] == query,
            lambda f: f["ticker"] == query,
            lambda f: True,
        ):
            hit = next((f["symbol"] for f in found if match(f)), None)
            if hit:
                return hit
        return query if exact and _has_prices(query) else None

    symbol = cache.get_or_set(f"resolve:{query}", find, settings.CACHE_TTL_TICKER_VALIDATION)
    if symbol is None:
        raise SymbolNotFound(text)
    return symbol


def company(symbol: str) -> dict:
    """Yahoo's facts about a company, cached for an hour.

    Yahoo often refuses the full details to cloud servers. The price feed still
    answers and carries the name, exchange and currency, so those never go missing.
    """
    def load():
        try:
            info = yf.Ticker(symbol).info or {}
        except Exception:
            info = {}
        return info if info.get("longName") or info.get("shortName") else None

    full = cache.get_or_set(f"company:{symbol}", load, 3600)
    if full:
        return full

    def basics():
        ticker = yf.Ticker(symbol)
        ticker.history(period="5d")
        meta = ticker.history_metadata or {}
        found = {k: meta.get(k) for k in ("longName", "shortName", "fullExchangeName", "currency")}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                found["marketCap"] = ticker.fast_info["marketCap"]
        except Exception:
            pass  # indices and crypto have no share count
        return found if found.get("longName") or found.get("shortName") else None

    # Kept briefly, so the full details are tried again soon.
    return cache.get_or_set(f"basics:{symbol}", basics, 300) or {}
