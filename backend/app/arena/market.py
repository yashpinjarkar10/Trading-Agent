"""Picks a piece of real price history for a battle and disguises it.

Anyone who knew the market and the date could open another chart and read the
future. So until the battle ends players get no name and no date, prices are
rescaled to start at 1,000, volume is relative, and the clock starts at 00:00.
This stops looking it up by eye. A script that compares the shape of the chart
with public history can still find it.
"""
from __future__ import annotations

import logging
import random
import threading
import time
from collections import Counter, OrderedDict

import pandas as pd
import yfinance as yf

from app.symbols import resolve

logger = logging.getLogger(__name__)

CONTEXT = 150  # bars shown before the battle starts
# timeframe -> (how far back Yahoo goes, most recent bars to pick from)
TIMEFRAMES = {"5m": ("60d", None), "15m": ("60d", None), "1h": ("730d", None), "1d": ("max", 3800)}
BASE_TIME = 978_307_200  # Jan 1, 2001: day 1 on every chart
DAY = 86_400
_EPOCH = pd.Timestamp("1970-01-01")

BASE_PRICE = 1000.0
FEE = 0.0002  # of each buy or sell. The same everywhere, so it gives no hint

MARKETS = [
    {"group": group, "symbol": symbol, "name": name}
    for group, rows in {
        "India": [("^NSEI", "Nifty 50"), ("^NSEBANK", "Bank Nifty"), ("RELIANCE.NS", "Reliance"), ("TCS.NS", "TCS"), ("HDFCBANK.NS", "HDFC Bank"),
                  ("INFY.NS", "Infosys"), ("SBIN.NS", "SBI"), ("ICICIBANK.NS", "ICICI Bank"), ("ITC.NS", "ITC"), ("TITAN.NS", "Titan")],
        "US": [("AAPL", "Apple"), ("NVDA", "NVIDIA"), ("TSLA", "Tesla"), ("MSFT", "Microsoft"), ("AMZN", "Amazon"), ("META", "Meta"),
               ("GOOGL", "Google"), ("AMD", "AMD"), ("NFLX", "Netflix"), ("^GSPC", "S&P 500")],
        "Crypto": [("BTC-USD", "Bitcoin"), ("ETH-USD", "Ethereum"), ("SOL-USD", "Solana"), ("XRP-USD", "XRP"), ("DOGE-USD", "Dogecoin"), ("BNB-USD", "BNB")],
        "Forex and gold": [("EURUSD=X", "Euro / US dollar"), ("GBPUSD=X", "Pound / US dollar"), ("USDJPY=X", "US dollar / Yen"), ("AUDUSD=X", "Australian / US dollar"), ("GC=F", "Gold"), ("CL=F", "Crude oil")],
    }.items()
    for symbol, name in rows
]
GROUPS = list(dict.fromkeys(m["group"] for m in MARKETS))
_NAMES = {m["symbol"]: m["name"] for m in MARKETS}
_GROUP = {m["symbol"]: m["group"] for m in MARKETS}


class NotEnoughHistory(ValueError):
    pass


_frames: OrderedDict[tuple, tuple] = OrderedDict()
_lock = threading.Lock()
KEEP_FRAMES, FRAME_TTL = 24, 3600


def _precision(symbol: str, price: float) -> int:
    if symbol.endswith("=X"):
        return 3 if price > 20 else 5
    return 2 if price >= 10 else 4 if price >= 1 else 6


def _load(symbol: str, timeframe: str) -> tuple[str, list]:
    """(name, [[local wall-clock seconds, open, high, low, close, volume], ...])"""
    key = (symbol, timeframe)
    with _lock:
        hit = _frames.get(key)
        if hit and hit[0] > time.time():
            _frames.move_to_end(key)
            return hit[1], hit[2]
    period, newest = TIMEFRAMES[timeframe]
    ticker = yf.Ticker(symbol)
    table = ticker.history(period=period, interval=timeframe).dropna(subset=["Open", "High", "Low", "Close"])
    meta = ticker.history_metadata or {}
    table = table[table["Low"] > 0].iloc[:-1]  # the newest bar may still be forming
    if newest:
        table = table.iloc[-newest:]
    rows = []
    for at, o, h, low, c, v in zip(table.index.tz_localize(None), table["Open"], table["High"], table["Low"], table["Close"], table["Volume"]):
        digits = _precision(symbol, c) + 1
        rows.append([int((at - _EPOCH).total_seconds()), round(float(o), digits), round(float(max(h, o, c)), digits),
                     round(float(min(low, o, c)), digits), round(float(c), digits), int(v) if v == v else 0])
    name = _NAMES.get(symbol) or meta.get("longName") or meta.get("shortName") or symbol
    if rows:
        with _lock:
            _frames[key] = (time.time() + FRAME_TTL, name, rows)
            while len(_frames) > KEEP_FRAMES:
                _frames.popitem(last=False)
    return name, rows


def hide_dates(times: list[int]) -> list[int]:
    """Count days from 1 and start each market's day at 00:00."""
    first = min(t % DAY for t in times)
    out, day, seen = [], -1, None
    for real in times:
        if real // DAY != seen:
            day, seen = day + 1, real // DAY
        t = BASE_TIME + day * DAY + real % DAY - first
        out.append(max(t, out[-1] + 1) if out else t)
    return out


def disguise(rows: list) -> tuple[list, float]:
    """(bars as players see them, what real prices were multiplied by)"""
    scale = BASE_PRICE / rows[CONTEXT - 1][4]
    usual = sum(r[5] for r in rows[:CONTEXT]) / CONTEXT  # later bars would give away how busy they are
    times = hide_dates([r[0] for r in rows])
    return [[t, *(round(v * scale, 3) for v in r[1:5]), round(r[5] / usual * 1000) if usual else 0] for t, r in zip(times, rows)], scale


def _lively(rows: list) -> bool:
    """False for stretches where the price barely traded."""
    flat = sum(1 for r in rows if r[2] == r[3])
    return flat < len(rows) * 0.2


def _full_days(rows: list) -> list:
    """Without half-days: a day before a holiday is easy to recognise."""
    count = Counter(r[0] // DAY for r in rows)
    usual = Counter(count.values()).most_common(1)[0][0]
    return [r for r in rows if count[r[0] // DAY] >= usual * 0.9]


def pick(symbol: str | None, group: str | None, timeframe: str, bars: int) -> dict:
    """A random window: CONTEXT bars to study, then `bars` to trade.

    Without a symbol the market is random too, from one group or from all.
    """
    if symbol:
        return _window(symbol if symbol in _NAMES else resolve(symbol), timeframe, bars)
    choices = [m["symbol"] for m in MARKETS if group in (None, m["group"])]
    picks = random.SystemRandom().sample(choices, min(4, len(choices)))
    for i, choice in enumerate(picks):
        try:
            return _window(choice, timeframe, bars, secret=True)
        except Exception as exc:
            logger.warning("Arena: skipped %s %s (%s)", choice, timeframe, exc)
            if i == len(picks) - 1:
                raise RuntimeError("no market answered") from exc


def _window(symbol: str, timeframe: str, bars: int, secret: bool = False) -> dict:
    name, rows = _load(symbol, timeframe)
    if secret and rows and timeframe != "1d" and _GROUP.get(symbol) in ("India", "US"):
        rows = _full_days(rows)
    need = CONTEXT + bars
    if len(rows) < need:
        raise NotEnoughHistory(f"There isn’t enough {timeframe} history for {name}. Try a longer candle size or a shorter battle.")
    rng = random.SystemRandom()
    for _ in range(12):
        start = rng.randrange(len(rows) - need + 1)
        cut = rows[start:start + need]
        if _lively(cut):
            break
    else:
        raise NotEnoughHistory(f"{name} trades too rarely for a {timeframe} battle. Try another market or a longer candle size.")
    seen, scale = disguise(cut)
    return {"symbol": symbol, "name": name, "precision": _precision(symbol, cut[CONTEXT][4]), "seed": f"{rng.getrandbits(64):x}",
            "bars": seen, "real": cut, "scale": scale}
