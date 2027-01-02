"""Demo players: sample data for showing the site before it has real visitors.

Only with DEMO_PLAYERS=true, and never on a site with real visitors: they are shown
like anyone else. A new server with its own database starts without them.

They play real battles against the same AI, on the same kind of hidden charts and
by the same rules as everyone, and only see the bars a person would. Their ratings
are whatever they earn. They leave the board once enough people are ranked.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from datetime import timedelta

from app.arena import engine, store
from app.arena.bot import _atr, checks
from app.arena.engine import C, MIN_STOP

logger = logging.getLogger(__name__)

REST = timedelta(hours=2)  # between battles, once everyone has played their first ones
DAILY = 6                  # of them play today's chart: three at once, then one an hour
DAILY_AT_ONCE, DAILY_REST = 3, timedelta(hours=1)
CHUNK = 5                  # bars played per database write, so visitors never wait long

# first: battles to play on arrival. likes: how much each check counts (default 1).
# needed: votes to open. stop: in usual bar sizes. reward: target against the stop.
PLAYERS = [
    {"id": "demo-01", "name": "Rohan_K", "first": 24, "time": "1h", "preset": "standard", "likes": {"trend": 2, "candle": 0}, "needed": 3, "stop": 2.5, "reward": 2.5, "risk": 1.5},
    {"id": "demo-02", "name": "Priya S", "first": 14, "time": "1d", "preset": "standard", "likes": {"trend": 2}, "needed": 4, "stop": 3, "reward": 2, "risk": 1, "only": "buy"},
    {"id": "demo-03", "name": "arjun.trades", "first": 19, "time": "1h", "preset": "blitz", "likes": {"levels": 3, "volume": 2, "candle": 0}, "needed": 4, "stop": 2, "reward": 3, "risk": 1.5},
    {"id": "demo-04", "name": "Kabir_fx", "first": 21, "time": "15m", "preset": "standard", "likes": {"trend": -1, "momentum": -2, "swing": 0}, "needed": 2, "stop": 2, "reward": 1, "risk": 1},
    {"id": "demo-05", "name": "Meera", "first": 11, "time": "1d", "preset": "standard", "likes": {"trend": 2, "candle": 0, "volume": 0}, "needed": 4, "stop": 4, "reward": 1.5, "risk": 1},
    {"id": "demo-06", "name": "Daniel M", "first": 17, "time": "1h", "preset": "standard", "likes": {"candle": 3, "swing": 0}, "needed": 3, "stop": 1.5, "reward": 2, "risk": 1},
    {"id": "demo-07", "name": "vikram77", "first": 22, "time": "1h", "preset": "blitz", "likes": {"momentum": 2, "swing": 2, "levels": 0}, "needed": 4, "stop": 2, "reward": 1.5, "risk": 2},
    {"id": "demo-08", "name": "Ananya", "first": 16, "time": "15m", "preset": "blitz", "likes": {}, "needed": 3, "stop": 2, "reward": 2, "risk": 2},
    {"id": "demo-09", "name": "Sofia L", "first": 13, "time": "1h", "preset": "standard", "likes": {"levels": 2, "trend": 0, "momentum": -1}, "needed": 2, "stop": 2.5, "reward": 1, "risk": 1},
    {"id": "demo-10", "name": "Nikhil", "first": 26, "time": "1h", "preset": "standard", "likes": {}, "needed": 3, "stop": 3, "reward": 1, "risk": 0.75},
    {"id": "demo-11", "name": "Zoya", "first": 12, "time": "1d", "preset": "blitz", "likes": {"volume": 3}, "needed": 4, "stop": 2, "reward": 2, "risk": 1.5},
    {"id": "demo-12", "name": "Ethan_R", "first": 9, "time": "1h", "preset": "marathon", "likes": {"trend": 2, "momentum": 2}, "needed": 5, "stop": 2, "reward": 2, "risk": 1.5},
]


def move(style: dict, bars: list, me: dict, rules: dict) -> dict | None:
    """This player's own reading of the chart. `bars` never holds anything later."""
    score = sum(c["vote"] * style["likes"].get(c["id"], 1) for c in checks(bars))
    p, close = me["position"], bars[-1][C]
    if p:
        against = -score if p["side"] == "buy" else score
        return {"action": "close"} if against >= style["needed"] else None
    side = "buy" if score > 0 else "sell"
    if me["pending"] or abs(score) < style["needed"] or style.get("only", side) != side:
        return None
    d, stop = 1 if side == "buy" else -1, max(_atr(bars) * style["stop"], close * MIN_STOP * 2)
    if close - stop * max(style["reward"], 1) <= 0:
        return None
    return {"side": side, "type": "market", "sl": close - d * stop, "tp": close + d * stop * style["reward"], "risk": min(style["risk"], rules["risk"])}


def _join() -> None:
    with store._db(write=True) as db:
        for p in PLAYERS:
            if db.execute("SELECT 1 FROM players WHERE id = ?", (p["id"],)).fetchone():
                continue
            taken = db.execute("SELECT 1 FROM players WHERE name = ?", (p["name"],)).fetchone()
            db.execute("INSERT INTO players (id, name, kind, elo, peak, created) VALUES (?, ?, 'demo', ?, ?, ?)",
                       (p["id"], f"{p['name']} {p['id'][-2:]}" if taken else p["name"], store.START_ELO, store.START_ELO, store._text(store._now())))


def play(style: dict, daily: bool = False) -> str:
    """One battle from start to finish, or the rest of one a restart cut short."""
    with store._db() as db:
        me = db.execute("SELECT * FROM players WHERE id = ?", (style["id"],)).fetchone()
        open_ = db.execute("SELECT id FROM battles WHERE player = ? AND status = 'active'", (style["id"],)).fetchone()
    id = open_["id"] if open_ else store.start(me, None, None, style["time"], style["preset"], None, daily)
    done = False
    while not done:
        with store._db(write=True) as db:
            battle = store._Battle(db, id)
            for _ in range(CHUNK):
                if battle.done:
                    break
                if battle.you["status"] == "active":
                    wish = move(style, battle.bars[:battle.cursor + 1], battle.you, battle.rules)
                    try:
                        if wish and wish.get("action") == "close":
                            engine.close_now(battle.you, battle.cursor, battle.close, battle.rules)
                        elif wish:
                            engine.place(battle.you, wish, battle.cursor, battle.close, battle.rules)
                    except engine.OrderError:
                        pass
                battle.advance()
            battle.save()
            done = battle.done
        time.sleep(0.05)
    return id


def _next_daily() -> dict | None:
    """Who should play today's chart now. Different players each day, one try each, like everyone."""
    day = store.today().isoformat()
    chosen = sorted(PLAYERS, key=lambda p: hashlib.sha256(f"{day}{p['id']}".encode()).digest())[:DAILY]
    with store._db() as db:
        played = {r["player"]: r["created"] for r in db.execute("SELECT player, created FROM battles WHERE day = ? AND player LIKE 'demo-%'", (day,))}
    left = [p for p in chosen if p["id"] not in played]
    if left and (len(played) < DAILY_AT_ONCE or max(played.values()) < store._text(store._now() - DAILY_REST)):
        return left[0]
    return None


def turn() -> bool:
    """Let the right player play, if it's time. True while first battles remain."""
    _join()
    if store.ranked_people() >= store.DEMO_LEAVES_AT:
        return False
    if today := _next_daily():
        play(today, daily=True)
        return True
    with store._db() as db:
        seen = {r["player"]: r for r in db.execute("SELECT player, count(*) AS n, max(created) AS last FROM battles WHERE player LIKE 'demo-%' AND day IS NULL GROUP BY player")}
    count = {p["id"]: seen[p["id"]]["n"] if p["id"] in seen else 0 for p in PLAYERS}
    fresh = [p for p in PLAYERS if count[p["id"]] < p["first"]]
    if fresh:
        play(min(fresh, key=lambda p: count[p["id"]] / p["first"]))
        return True
    last = max(r["last"] for r in seen.values())
    if last < store._text(store._now() - REST):
        play(min(PLAYERS, key=lambda p: seen[p["id"]]["last"]))
    return False


async def keep_playing() -> None:
    while True:
        try:
            wait = 1 if await asyncio.to_thread(turn) else 300
        except Exception:
            logger.exception("Battle: a demo player could not play")
            wait = 600
        await asyncio.sleep(wait)
