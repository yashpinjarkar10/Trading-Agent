"""The battle rules. Plain dicts in and out, so a battle can be saved as JSON.

Both sides get the same bars, money, fees and limits. Inside a bar: a level the
price jumped over fills at the open; otherwise, when both the stop and the
target were touched, we can't know which came first, so the stop counts.

A bar is [time, open, high, low, close, volume].
"""
from __future__ import annotations

import math

START = 100_000.0
MAX_LEVERAGE = 30
MIN_STOP = 0.0005  # smallest stop distance, as a part of the price
MIN_RISK = 0.25    # percent of the starting money
MIN_TRADES = 3     # fewer real trades than this and a win doesn't count, unless the target was hit
MIN_PROFIT = 0.5   # percent. Without it, sitting still beats an AI that loses money
O, H, L, C = 1, 2, 3, 4


class OrderError(ValueError):
    """The order breaks a rule. The message is shown to the player."""


def new_side() -> dict:
    return {"balance": START, "equity": START, "status": "active", "position": None,
            "pending": None, "trades": [], "fees": 0.0, "curve": [START]}


def _dir(side: str) -> int:
    return 1 if side == "buy" else -1


def _check_levels(side: str, price: float, sl: float, tp: float | None) -> None:
    d = _dir(side)
    if (price - sl) * d <= 0:
        raise OrderError(f"The stop loss must be {'below' if d > 0 else 'above'} the entry price.")
    if abs(price - sl) < price * MIN_STOP:
        raise OrderError("The stop loss is too close to the entry price.")
    if tp is not None and (tp - price) * d <= 0:
        raise OrderError(f"The take profit must be {'above' if d > 0 else 'below'} the entry price.")


def _numbers(*values) -> None:
    if any(v is not None and not (math.isfinite(v) and v > 0) for v in values):
        raise OrderError("Prices must be above zero.")


def place(me: dict, order: dict, i: int, close: float, rules: dict) -> None:
    """Open at the current price, or leave a limit or stop order waiting."""
    if me["status"] != "active":
        raise OrderError("This side has finished trading.")
    if me["position"] or me["pending"]:
        raise OrderError("One trade at a time. Close or cancel the current one first.")
    side, kind, risk = order["side"], order.get("type", "market"), order["risk"]
    sl, tp = order["sl"], order.get("tp")
    price = close if kind == "market" else order.get("price")
    if price is None:
        raise OrderError("Set the entry price.")
    _numbers(price, sl, tp)
    if not MIN_RISK - 1e-9 <= risk <= rules["risk"] + 1e-9:
        raise OrderError(f"Risk must be between {MIN_RISK:g} and {rules['risk']:g}% a trade.")
    _check_levels(side, price, sl, tp)
    if kind != "market":
        better = (close - price) * _dir(side)  # above zero: waiting for a better price
        if kind == "limit" and better <= 0:
            raise OrderError(f"A {side} limit must be {'below' if side == 'buy' else 'above'} the current price.")
        if kind == "stop" and better >= 0:
            raise OrderError(f"A {side} stop must be {'above' if side == 'buy' else 'below'} the current price.")
        if kind == "stop" and (close - sl) * _dir(side) <= 0:
            # Else the bar that fills it has always touched the stop loss too, and the trade can't survive.
            raise OrderError(f"The stop loss of a {side} stop must be {'below' if side == 'buy' else 'above'} the current price too.")
        me["pending"] = {"side": side, "type": kind, "price": price, "sl": sl, "tp": tp,
                         "risk": risk, "placed": i, "note": order.get("note")}
        return
    _open(me, order, i, price, rules)


def _open(me: dict, order: dict, i: int, price: float, rules: dict) -> None:
    fee, sl = rules["fee"], order["sl"]
    # Sized so that a stopped trade costs the chosen risk, fees included.
    loss_per_unit = abs(price - sl) + fee * (price + sl)
    qty = START * order["risk"] / 100 / loss_per_unit
    qty = min(qty, max(me["balance"], 0) * MAX_LEVERAGE / price)
    paid = fee * qty * price
    me["balance"] -= paid
    me["fees"] += paid
    me["position"] = {"side": order["side"], "qty": qty, "entry": price, "sl": sl, "sl_start": sl,
                      "tp": order.get("tp"), "risk_cash": qty * loss_per_unit, "fee_in": paid,
                      "opened": i, "note": order.get("note")}


def _close(me: dict, i: int, price: float, reason: str, rules: dict) -> None:
    p = me["position"]
    gain = _dir(p["side"]) * p["qty"] * (price - p["entry"])
    paid = rules["fee"] * p["qty"] * price
    me["balance"] += gain - paid
    me["fees"] += paid
    pnl = gain - paid - p["fee_in"]
    me["trades"].append({
        "side": p["side"], "qty": p["qty"], "entry": p["entry"], "exit": price, "sl": p["sl_start"],
        "tp": p["tp"], "risk_cash": p["risk_cash"], "opened": p["opened"], "closed": i, "reason": reason, "pnl": pnl,
        "r": pnl / p["risk_cash"] if p["risk_cash"] else 0.0, "note": p["note"],
    })
    me["position"] = None


def _price_for_equity(me: dict, equity: float, rules: dict) -> float:
    """The price at which closing now would leave exactly this much money."""
    p, d = me["position"], _dir(me["position"]["side"])
    return (equity - me["balance"] + d * p["qty"] * p["entry"]) / (p["qty"] * (d - rules["fee"]))


def _floor(rules: dict) -> float:
    return START * (1 - rules["max_loss"] / 100)


def _goal(rules: dict) -> float:
    return START * (1 + rules["target"] / 100)


def _mark(me: dict, close: float, rules: dict) -> None:
    """Update equity, and retire a side that hit the max loss or the target."""
    p = me["position"]
    me["equity"] = me["balance"]
    if p:
        me["equity"] += _dir(p["side"]) * p["qty"] * (close - p["entry"]) - rules["fee"] * p["qty"] * close
    elif me["status"] == "active":
        if me["balance"] <= _floor(rules) + 0.01:
            me["status"] = "out"
        elif me["balance"] >= _goal(rules) - 0.01:
            me["status"] = "target"
        if me["status"] != "active":
            me["pending"] = None


def _fill_pending(me: dict, i: int, bar: list, rules: dict) -> str | None:
    """Returns how the order filled: "open" (the whole bar follows), "limit" or "stop"."""
    o = me["pending"]
    d, price = _dir(o["side"]), o["price"]
    if o["type"] == "limit":
        at_open, touched = (bar[O] - price) * d <= 0, (bar[L] <= price if d > 0 else bar[H] >= price)
    else:
        at_open, touched = (bar[O] - price) * d >= 0, (bar[H] >= price if d > 0 else bar[L] <= price)
    if not at_open and not touched:
        return None
    me["pending"] = None
    fill = bar[O] if at_open else price
    try:
        _check_levels(o["side"], fill, o["sl"], o["tp"])
    except OrderError:
        return None  # the price jumped past the stop or the target: order cancelled
    _open(me, o, i, fill, rules)
    return "open" if at_open else o["type"]


def _check_exit(me: dict, i: int, bar: list, rules: dict, filled: str | None) -> None:
    p = me["position"]
    d = _dir(p["side"])
    knocked, goal = _price_for_equity(me, _floor(rules), rules), _price_for_equity(me, _goal(rules), rules)
    stop, stop_reason = (p["sl"], "stop") if (p["sl"] - knocked) * d >= 0 else (knocked, "max loss")
    take, take_reason = (p["tp"], "take profit") if p["tp"] is not None and (goal - p["tp"]) * d >= 0 else (goal, "target")
    worst, best = (bar[L], bar[H]) if d > 0 else (bar[H], bar[L])
    after_open = filled in (None, "open")
    if after_open and (bar[O] - stop) * d <= 0:
        _close(me, i, bar[O], stop_reason, rules)
    elif after_open and (bar[O] - take) * d >= 0:
        _close(me, i, bar[O], take_reason, rules)
    elif (worst - stop) * d <= 0:
        _close(me, i, stop, stop_reason, rules)
    # A limit order fills on the way down, so this bar's high may have come before it.
    # Its close can't have.
    elif ((bar[C] if filled == "limit" else best) - take) * d >= 0:
        _close(me, i, take, take_reason, rules)


def on_bar(me: dict, i: int, bar: list, rules: dict) -> None:
    filled = None
    if me["status"] == "active":
        if me["pending"]:
            filled = _fill_pending(me, i, bar, rules)
        if me["position"]:
            _check_exit(me, i, bar, rules, filled)
    _mark(me, bar[C], rules)
    me["curve"].append(round(me["equity"], 2))


def close_now(me: dict, i: int, close: float, rules: dict, reason: str = "closed") -> None:
    if not me["position"]:
        raise OrderError("There is no open trade to close.")
    _close(me, i, close, reason, rules)
    _mark(me, close, rules)
    me["curve"][-1] = round(me["equity"], 2)


def modify(me: dict, change: dict, close: float, rules: dict) -> None:
    """Move the stop, the take profit or a waiting order's entry."""
    p, o = me["position"], me["pending"]
    if "sl" in change and change["sl"] is None:
        raise OrderError("Every trade needs a stop loss.")
    if o:
        order = {**o, **change}
        waiting, me["pending"] = o, None
        try:
            place(me, order, o["placed"], close, rules)
        except OrderError:
            me["pending"] = waiting
            raise
        return
    if not p:
        raise OrderError("There is no open trade to change.")
    sl, tp, d = change.get("sl", p["sl"]), change.get("tp", p["tp"]), _dir(p["side"])
    _numbers(sl, tp)
    if (close - sl) * d <= 0:
        raise OrderError(f"The stop loss must be {'below' if d > 0 else 'above'} the current price.")
    if tp is not None and (tp - close) * d <= 0:
        raise OrderError(f"The take profit must be {'above' if d > 0 else 'below'} the current price.")
    loss = p["qty"] * ((p["entry"] - sl) * d + rules["fee"] * (p["entry"] + sl))
    if (sl - p["sl"]) * d < 0 and loss > START * rules["risk"] / 100 + 0.01:
        raise OrderError(f"That stop would risk more than {rules['risk']:g}%.")
    p["sl"], p["tp"] = sl, tp


def real_trades(side: dict) -> int:
    """Trades that count towards the minimum: held for a bar or more, with real risk."""
    return sum(1 for t in side["trades"] if t["closed"] > t["opened"] and t["risk_cash"] >= START * MIN_RISK / 100 * 0.8)


def verdict(you: dict, ai: dict, last: bool) -> dict | None:
    """Who won and why, or None while the battle goes on."""
    enough, ahead = real_trades(you) >= MIN_TRADES, you["equity"] - ai["equity"]
    profit = START * (1 + MIN_PROFIT / 100)
    if "target" in (you["status"], ai["status"]):
        winner = ("you" if you["status"] == "target" else "ai") if you["status"] != ai["status"] else "draw" if abs(ahead) < 1 else "you" if ahead > 0 else "ai"
        return {"winner": winner, "reason": "target"}
    if you["status"] == "out":
        return {"winner": "draw" if ai["status"] == "out" else "ai", "reason": "max loss"}
    if ai["status"] == "out":
        if enough and not you["position"] and you["equity"] >= profit:
            return {"winner": "you", "reason": "max loss"}
        if not last:
            return None  # the player still has to earn it
    elif not last:
        return None
    best = max(you["equity"], ai["equity"])
    winner = "draw" if best < profit or abs(ahead) < 1 else "you" if ahead > 0 else "ai"
    return {"winner": winner if winner == "ai" or enough else "none", "reason": "time"}


def finish(side: dict, i: int, close: float, rules: dict) -> None:
    side["pending"] = None
    if side["position"]:
        close_now(side, i, close, rules, "battle ended")
