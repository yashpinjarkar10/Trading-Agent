"""Latest price and key figures for one stock (Yahoo Finance, no API key)."""
import asyncio
import logging
import math

import yfinance as yf
from fastapi import APIRouter, HTTPException

from app.cache import cache

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["quote"])

QUOTE_TTL = 60


def _num(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _load_quote(symbol: str) -> dict | None:
    # Yahoo writes share classes with a dash (BRK-B), the rest of the app with a dot.
    head, dot, tail = symbol.rpartition(".")
    yahoo = f"{head}-{tail}" if dot and tail in {"A", "B"} else symbol
    ticker = yf.Ticker(yahoo)
    closes = ticker.history(period="1y")
    if closes.empty:
        return None
    try:
        info = ticker.info or {}
    except Exception:
        info = {}
    last = _num(closes["Close"].iloc[-1])
    previous = _num(closes["Close"].iloc[-2]) if len(closes) > 1 else None
    return {
        "ticker": symbol,
        "name": info.get("longName") or info.get("shortName") or symbol,
        "exchange": info.get("fullExchangeName") or info.get("exchange"),
        "sector": info.get("sector"),
        "currency": info.get("currency"),
        "price": last,
        "previous_close": previous,
        "day_low": _num(closes["Low"].iloc[-1]),
        "day_high": _num(closes["High"].iloc[-1]),
        "year_low": _num(closes["Low"].min()),
        "year_high": _num(closes["High"].max()),
        "volume": _num(closes["Volume"].iloc[-1]),
        "market_cap": _num(info.get("marketCap")),
        "pe": _num(info.get("trailingPE")),
        "as_of": closes.index[-1].date().isoformat(),
    }


@router.get("/quote/{ticker}")
async def quote(ticker: str):
    symbol = ticker.strip().upper()
    if not symbol or len(symbol) > 20:
        raise HTTPException(status_code=422, detail="Enter a stock symbol, for example AAPL.")
    try:
        data = await asyncio.to_thread(
            cache.get_or_set, f"quote:{symbol}", lambda: _load_quote(symbol), QUOTE_TTL
        )
    except Exception:
        logger.exception("quote failed for %s", symbol)
        raise HTTPException(status_code=502, detail="Prices are unavailable right now.")
    if data is None:
        raise HTTPException(status_code=404, detail=f"No stock found for {symbol}.")
    return data
