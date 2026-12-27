"""Symbol search, latest price and price history (Yahoo Finance, no API key)."""
import asyncio
import logging
import math

import yfinance as yf
from fastapi import APIRouter, HTTPException, Query

from app.cache import cache
from app.symbols import SymbolNotFound, clean, resolve, search

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["quote"])

QUOTE_TTL = 60
HISTORY_TTL = 900


def _num(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _prices(symbol: str, period: str):
    # Yahoo sends a row of blanks for a day that hasn't traded yet.
    return yf.Ticker(symbol).history(period=period).dropna(subset=["Close"])


def _load_quote(symbol: str) -> dict | None:
    days = _prices(symbol, "1y")
    if days.empty:
        return None
    try:
        info = yf.Ticker(symbol).info or {}
    except Exception:
        info = {}
    return {
        "ticker": symbol,
        "name": info.get("longName") or info.get("shortName") or symbol,
        "exchange": info.get("fullExchangeName") or info.get("exchange"),
        "sector": info.get("sector"),
        "currency": info.get("currency"),
        "price": _num(days["Close"].iloc[-1]),
        "previous_close": _num(days["Close"].iloc[-2]) if len(days) > 1 else None,
        "day_low": _num(days["Low"].iloc[-1]),
        "day_high": _num(days["High"].iloc[-1]),
        "year_low": _num(days["Low"].min()),
        "year_high": _num(days["High"].max()),
        "volume": _num(days["Volume"].iloc[-1]),
        "market_cap": _num(info.get("marketCap")),
        "pe": _num(info.get("trailingPE")),
        "as_of": days.index[-1].date().isoformat(),
    }


def _quote(text: str) -> dict:
    def fetch(symbol):
        return cache.get_or_set(f"quote:{symbol}", lambda: _load_quote(symbol), QUOTE_TTL)

    data = fetch(clean(text)) or fetch(resolve(text))
    if data is None:
        raise SymbolNotFound(text)
    return data


def _history(text: str) -> list[dict]:
    def load():
        days = _prices(clean(text), "2y")
        return [
            {"time": day.date().isoformat(), "open": _num(row.Open), "high": _num(row.High),
             "low": _num(row.Low), "close": _num(row.Close)}
            for day, row in zip(days.index, days.itertuples())
        ] or None

    data = cache.get_or_set(f"history:{clean(text)}", load, HISTORY_TTL)
    if data is None:
        raise SymbolNotFound(text)
    return data


async def _answer(work, text: str):
    """Run blocking Yahoo calls off the event loop, with honest status codes."""
    try:
        return await asyncio.to_thread(work, text)
    except SymbolNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception:
        logger.exception("%s failed for %r", work.__name__, text)
        raise HTTPException(status_code=502, detail="Yahoo Finance isn’t answering right now.")


@router.get("/search")
async def search_symbols(q: str = Query(..., min_length=1, max_length=60)):
    return {"results": await _answer(search, q)}


@router.get("/quote/{ticker}")
async def quote(ticker: str):
    return await _answer(_quote, ticker[:60])


@router.get("/history/{ticker}")
async def history(ticker: str):
    return {"days": await _answer(_history, ticker[:60])}
