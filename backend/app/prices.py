"""Daily prices from Yahoo, including the newest day.

For hours after a session, and often all night for Indian stocks, Yahoo's daily
table leaves that day blank or out, though its live price is already right.
Without this, the site and the reports would show the day before as the latest.
"""
import logging

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

def daily(symbol: str, **span) -> pd.DataFrame:
    """Daily rows for `period=...` or `start=..., end=...` (end is left out)."""
    ticker = yf.Ticker(symbol)
    days = ticker.history(**span)
    if days.empty:
        return days
    meta = ticker.history_metadata or {}
    days = days.dropna(subset=["Close"])
    price, when = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
    if not price or when is None or days.empty:
        return days
    if not isinstance(when, pd.Timestamp):
        when = pd.Timestamp(when, unit="s", tz="UTC")
    day = when.tz_convert(days.index.tz).normalize()
    end = span.get("end")
    if day <= days.index[-1] or (end and day.date() >= pd.Timestamp(end).date()):
        return days
    return pd.concat([days, _session(symbol, day, price, meta)])


def _session(symbol: str, day: pd.Timestamp, price: float, meta: dict) -> pd.DataFrame:
    """One day's row, built from its five-minute prices and the live price."""
    opened = price
    high, low = meta.get("regularMarketDayHigh") or price, meta.get("regularMarketDayLow") or price
    volume = meta.get("regularMarketVolume") or 0
    try:
        parts = yf.Ticker(symbol).history(period="1d", interval="5m").dropna(subset=["Close"])
        parts = parts[parts.index.tz_convert(day.tz).normalize() == day]
        if not parts.empty:
            opened = parts["Open"].iloc[0]
            high, low = max(high, parts["High"].max()), min(low, parts["Low"].min())
            volume = volume or parts["Volume"].sum()
    except Exception as exc:
        logger.warning("No five-minute prices for %s: %s", symbol, exc)
    row = {"Open": opened, "High": max(high, opened, price), "Low": min(low, opened, price), "Close": price, "Volume": volume}
    return pd.DataFrame([row], index=pd.DatetimeIndex([day], name="Date"))
