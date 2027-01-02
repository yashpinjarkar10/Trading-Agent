"""The AI side: a desk of six simple chart checks that vote on every candle.

What the site shows of its "research" is this work, not a show: each check
reads the same candles the player sees, votes buy, sell or nothing, and the
votes decide. To make it smarter, write a new function with the same inputs and
outputs as `desk_v1` and point BOT at it. Give it a new id: each version keeps
its own record.
"""
from __future__ import annotations

from app.arena.engine import C, H, L, MIN_STOP, O

BOT = {"id": "ai-desk-v1", "name": "AI desk", "label": "Six chart checks vote on every candle"}
NEEDED = 3  # votes on one side to open a trade
LOG = 60


def decide(bars: list, me: dict, rules: dict) -> tuple[dict | None, dict]:
    """(what to do after the newest bar, what it was thinking). `bars` never holds anything later.

    The move is None, {"action": "close"} or an order:
    {"action": "open", "side", "type", "price", "sl", "tp", "risk", "note"}.
    There is no luck in it, so everyone meets the same AI on the same chart.
    """
    return desk_v1(bars, me, rules)


def _ema(values: list[float], n: int) -> float:
    last = values[0]
    for v in values[1:]:
        last += (v - last) * 2 / (n + 1)
    return last


def _rsi(close: list[float], n: int = 14) -> float:
    gain = loss = 0.0
    for a, b in zip(close, close[1:]):
        gain += (max(b - a, 0) - gain) / n
        loss += (max(a - b, 0) - loss) / n
    return 100 * gain / (gain + loss) if gain + loss else 50.0


def _atr(bars: list, n: int = 14) -> float:
    return sum(max(b[H], a[C]) - min(b[L], a[C]) for a, b in zip(bars[-n - 1:], bars[-n:])) / n


def checks(bars: list) -> list[dict]:
    close = [b[C] for b in bars]
    now, before, atr = bars[-1], bars[-2], _atr(bars) or close[-1] * MIN_STOP
    up = now[C] >= now[O]

    def check(id: str, vote: int, says: str) -> dict:
        return {"id": id, "vote": vote, "says": says}

    fast, slow = _ema(close, 21), _ema(close, 55)
    gap = (fast - slow) / atr
    trend = check("trend", (gap > 0.3) - (gap < -0.3), "EMA 21 above EMA 55" if gap > 0.3 else "EMA 21 below EMA 55" if gap < -0.3 else "EMAs are flat")

    rsi = _rsi(close[-120:])
    momentum = check("momentum", 0 if rsi > 75 or rsi < 25 else (rsi > 55) - (rsi < 45), f"RSI {rsi:.0f}" + (", stretched" if rsi > 75 or rsi < 25 else ""))

    line = [_ema(close[:i], 12) - _ema(close[:i], 26) for i in range(len(close) - 12, len(close) + 1)]
    bar = (line[-1] - _ema(line, 9)) / atr
    swing = check("swing", (bar > 0.05) - (bar < -0.05), f"MACD bar {'rising' if bar > 0.05 else 'falling' if bar < -0.05 else 'near zero'}")

    usual = sum(b[5] for b in bars[-21:-1]) / 20
    times = now[5] / usual if usual else 0
    volume = check("volume", (1 if up else -1) if times > 1.3 else 0, f"{times:.1f}× usual volume" if usual else "No volume on this market")

    top, low = max(b[H] for b in bars[-51:-1]), min(b[L] for b in bars[-51:-1])
    if now[C] > top or now[C] < low:
        levels = check("levels", 1 if now[C] > top else -1, "Broke the 50-candle " + ("high" if now[C] > top else "low"))
    elif top - now[C] < atr or now[C] - low < atr:
        levels = check("levels", -1 if top - now[C] < atr else 1, "Right under resistance" if top - now[C] < atr else "Right above support")
    else:
        levels = check("levels", 0, f"{(now[C] - low) / (top - low) * 100:.0f}% up the 50-candle range")

    body, size = abs(now[C] - now[O]), now[H] - now[L] or 1e-9
    if body > abs(before[C] - before[O]) and up != (before[C] >= before[O]) and body > atr * 0.5:
        candle = check("candle", 1 if up else -1, f"{'Bullish' if up else 'Bearish'} engulfing")
    elif min(now[O], now[C]) - now[L] > size * 0.6 and size > atr * 0.7:
        candle = check("candle", 1, "Long lower wick, buyers stepped in")
    elif now[H] - max(now[O], now[C]) > size * 0.6 and size > atr * 0.7:
        candle = check("candle", -1, "Long upper wick, sellers stepped in")
    else:
        candle = check("candle", 0, "Nothing special")
    return [trend, momentum, swing, volume, levels, candle]


def _votes(n: int) -> str:
    return f"{n:+d}".replace("-", "−") if n else "0"


def desk_v1(bars: list, me: dict, rules: dict) -> tuple[dict | None, dict]:
    found = checks(bars)
    score = sum(c["vote"] for c in found)
    mind = {"checks": found, "score": score, "needed": NEEDED, "act": "wait", "says": ""}
    p, close = me["position"], bars[-1][C]
    if p:
        d = 1 if p["side"] == "buy" else -1
        if score * d <= -NEEDED:
            mind.update(act="close", says=f"Votes turned {abs(score)} against the trade. Getting out.")
            return {"action": "close"}, mind
        mind.update(act="hold", says=f"Holding. Votes {_votes(score * d)} for the trade.")
        return None, mind
    if me["pending"] or abs(score) < NEEDED:
        mind["says"] = f"Votes {_votes(score)}. Needs {NEEDED} on one side, so it waits."
        return None, mind
    d = 1 if score > 0 else -1
    stop = max(_atr(bars) * 2, close * MIN_STOP * 2)
    rr = 2 if abs(score) > NEEDED else 1.5
    if close - stop * rr <= 0:
        mind["says"] = "The stop would be too wide. Skipping."
        return None, mind
    side = "buy" if d > 0 else "sell"
    risk = max(0.25, round(rules["risk"] * (0.75 if abs(score) > NEEDED else 0.5), 2))
    mind.update(act=side, says=f"{abs(score)} votes to {side}. Risking {risk:g}% for {rr:g}R.")
    return {"action": "open", "side": side, "type": "market", "sl": close - d * stop, "tp": close + d * stop * rr, "risk": risk, "note": mind["says"]}, mind
