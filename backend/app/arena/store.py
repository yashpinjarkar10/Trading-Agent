"""Players, battles and ratings in one SQLite file.

A guest is a name plus a secret key kept in their browser; only the key's hash is
stored here. Signing in ties that same player to a Google account, and each other
browser they sign in on gets a key of its own. Every move runs inside one write
transaction, so a double tap can't play the same bar twice.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import secrets
import sqlite3
import threading
import uuid
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta, timezone

from app.arena import engine, market
from app.arena.bot import BOT, LOG, decide
from app.arena.engine import C
from app.config.settings import settings

INDIA = timezone(timedelta(hours=5, minutes=30))  # days and seasons start at midnight in India
START_ELO = 1000
# Everyone plays one AI that stays at 1,000, so a rating says how often you beat it:
# 1,070 is 60% of the time, 1,150 is 70%, 1,240 is 80%.
TIERS = [(1240, "Diamond"), (1150, "Platinum"), (1070, "Gold"), (1000, "Silver"), (0, "Bronze")]
ABANDONED_AFTER = timedelta(hours=24)
SIGNED_IN_FOR = timedelta(days=180)
PRESETS = {
    "blitz": {"name": "Blitz", "bars": 60, "target": 5, "max_loss": 4, "risk": 2},
    "standard": {"name": "Standard", "bars": 150, "target": 8, "max_loss": 5, "risk": 2},
    "marathon": {"name": "Marathon", "bars": 300, "target": 10, "max_loss": 6, "risk": 2},
}
DAILY_TIMEFRAME = "1h"
MAX_BATTLES_A_DAY = 100
DEMO_LEAVES_AT = 12  # ranked people. From then on the board is theirs alone

_SCHEMA = """
CREATE TABLE IF NOT EXISTS players (
    id TEXT PRIMARY KEY, key_hash TEXT UNIQUE, name TEXT NOT NULL COLLATE NOCASE UNIQUE,
    kind TEXT NOT NULL, elo REAL NOT NULL, peak REAL NOT NULL, created TEXT NOT NULL,
    settings TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS identities (
    provider TEXT NOT NULL, subject TEXT NOT NULL, player TEXT NOT NULL, email TEXT, picture TEXT,
    created TEXT NOT NULL, last_sign_in TEXT NOT NULL, PRIMARY KEY (provider, subject)
);
CREATE INDEX IF NOT EXISTS identity_player ON identities (player);
CREATE TABLE IF NOT EXISTS sessions (key_hash TEXT PRIMARY KEY, player TEXT NOT NULL, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS windows (id TEXT PRIMARY KEY, day TEXT UNIQUE, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS battles (
    id TEXT PRIMARY KEY, player TEXT NOT NULL, ai TEXT NOT NULL, mode TEXT NOT NULL, ranked INTEGER NOT NULL, day TEXT,
    symbol TEXT NOT NULL, name TEXT NOT NULL, timeframe TEXT NOT NULL, rules TEXT NOT NULL, window TEXT NOT NULL,
    cursor INTEGER NOT NULL, you TEXT NOT NULL, opponent TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active',
    winner TEXT, reason TEXT, you_pct REAL, ai_pct REAL, elo_after REAL, elo_change REAL, ai_change REAL,
    created TEXT NOT NULL, updated TEXT NOT NULL, ended TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active ON battles (player) WHERE status = 'active';
CREATE UNIQUE INDEX IF NOT EXISTS one_daily ON battles (player, day) WHERE day IS NOT NULL;
CREATE INDEX IF NOT EXISTS by_player ON battles (player, created);
CREATE INDEX IF NOT EXISTS by_end ON battles (status, ended);
"""
_ready: set[str] = set()
_setup = threading.Lock()  # two first visitors at once must not both set the file up


class Refused(Exception):
    """A request we turn down. `status` is the HTTP code, the text is for the player."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _text(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def today() -> date:
    return _now().astimezone(INDIA).date()


def _season(shift: int = 0) -> tuple[str, str, str]:
    """(name, start, end) of this month, or an earlier one, in UTC text."""
    first = today().replace(day=1)
    for _ in range(shift):
        first = (first - timedelta(days=1)).replace(day=1)
    after = (first + timedelta(days=32)).replace(day=1)
    edge = [_text(datetime(d.year, d.month, 1, tzinfo=INDIA).astimezone(timezone.utc)) for d in (first, after)]
    return first.strftime("%B %Y"), edge[0], edge[1]


def _prepare(db: sqlite3.Connection) -> None:
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(_SCHEMA)
    if "picture" not in [c["name"] for c in db.execute("PRAGMA table_info(identities)")]:  # files made before pictures
        db.execute("ALTER TABLE identities ADD COLUMN picture TEXT")
    db.execute("INSERT OR IGNORE INTO players (id, name, kind, elo, peak, created) VALUES (?, ?, 'ai', ?, ?, ?)", (BOT["id"], BOT["name"], START_ELO, START_ELO, _text(_now())))


@contextmanager
def _db(write: bool = False):
    path = pathlib.Path(settings.ARENA_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15, isolation_level=None)) as db:
        db.row_factory = sqlite3.Row
        with _setup:
            if str(path) not in _ready or not path.stat().st_size:
                _prepare(db)
                _ready.add(str(path))
        if not write:
            yield db
            return
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise


def tier(elo: float) -> dict:
    """The current tier and how far the next one is."""
    above = None
    for least, name in TIERS:
        if elo >= least:
            return {"name": name, "from": least, "next": above}
        above = {"name": name, "from": least}
    return {"name": TIERS[-1][1], "from": 0, "next": above}


# Players

def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _clean_name(name: str) -> str:
    name = " ".join(name.split())
    if not 3 <= len(name) <= 20:
        raise Refused(422, "Use 3 to 20 characters for your name.")
    if not all(ch.isalnum() or ch in " _.-" or 0x0900 <= ord(ch) <= 0x097F for ch in name):
        raise Refused(422, "Use letters, numbers, spaces, dots, dashes or underscores.")
    if name.casefold().split()[0] == "ai" or name.casefold().startswith(("ai-", "ai_", "ai.")):
        raise Refused(422, "Names starting with “AI” are kept for the AI.")
    return name


def _add_player(db: sqlite3.Connection, name: str, key_hash: str | None) -> str:
    id = uuid.uuid4().hex[:12]
    try:
        db.execute("INSERT INTO players (id, key_hash, name, kind, elo, peak, created) VALUES (?, ?, ?, 'human', ?, ?, ?)", (id, key_hash, name, START_ELO, START_ELO, _text(_now())))
    except sqlite3.IntegrityError:
        raise Refused(409, "That name is taken. Try another.")
    return id


def create_player(name: str) -> dict:
    name, key = _clean_name(name), secrets.token_urlsafe(32)
    with _db(write=True) as db:
        id = _add_player(db, name, _hash(key))
    return {"id": id, "key": key, "name": name}


def rename(player: sqlite3.Row, name: str) -> dict:
    name = _clean_name(name)
    with _db(write=True) as db:
        try:
            db.execute("UPDATE players SET name = ? WHERE id = ?", (name, player["id"]))
        except sqlite3.IntegrityError:
            raise Refused(409, "That name is taken. Try another.")
    return {"name": name}


def save_settings(player: sqlite3.Row, change: dict) -> dict:
    """Keep the player's battle setup, chart layout and sound choice. Only what is sent changes."""
    with _db(write=True) as db:
        kept = json.loads(db.execute("SELECT settings FROM players WHERE id = ?", (player["id"],)).fetchone()[0])
        kept.update(change)
        db.execute("UPDATE players SET settings = ? WHERE id = ?", (json.dumps(kept), player["id"]))
    return kept


def find_player(key: str | None) -> sqlite3.Row | None:
    if not key:
        return None
    with _db() as db:
        return db.execute(
            "SELECT * FROM players WHERE key_hash = ? OR id = (SELECT player FROM sessions WHERE key_hash = ? AND created > ?)",
            (_hash(key), _hash(key), _text(_now() - SIGNED_IN_FOR)),
        ).fetchone()


# Accounts

def _identity(db: sqlite3.Connection, player: sqlite3.Row | None) -> sqlite3.Row | None:
    return player and db.execute("SELECT * FROM identities WHERE player = ?", (player["id"],)).fetchone()


def account(player: sqlite3.Row | None) -> dict:
    with _db() as db:
        found = _identity(db, player)
    return {
        "signed_in": bool(found),
        "email": found["email"] if found else None,
        "picture": found["picture"] if found else None,
        "player": {"id": player["id"], "name": player["name"]} if player else None,
    }


def sign_in(provider: str, subject: str, email: str | None, guest: sqlite3.Row | None, name: str | None = None, switch: bool = False, picture: str | None = None) -> dict:
    """Open the player this account owns. `status` says what happened:

    signed_in     done. `key` is this browser's new key, or null to keep the one it has
    name_needed   a new account with no guest to keep: send it again with a name
    other_player  the account already has a player, and this guest has battles that
                  would stay behind: send it again with `switch` to go ahead
    """
    now = _text(_now())
    with _db(write=True) as db:
        owner = db.execute("SELECT p.* FROM identities i JOIN players p ON p.id = i.player WHERE i.provider = ? AND i.subject = ?", (provider, subject)).fetchone()
        is_guest = guest is not None and _identity(db, guest) is None
        if owner:
            id, shown = owner["id"], owner["name"]
            if is_guest and not switch and db.execute("SELECT 1 FROM battles WHERE player = ?", (guest["id"],)).fetchone():
                return {"status": "other_player", "name": shown, "guest": guest["name"]}
            db.execute("UPDATE identities SET email = ?, picture = ?, last_sign_in = ? WHERE provider = ? AND subject = ?", (email, picture, now, provider, subject))
        else:
            if is_guest:
                id, shown = guest["id"], guest["name"]
            elif name:
                shown = _clean_name(name)
                id = _add_player(db, shown, None)
            else:
                return {"status": "name_needed"}
            db.execute("INSERT INTO identities (provider, subject, player, email, picture, created, last_sign_in) VALUES (?, ?, ?, ?, ?, ?, ?)", (provider, subject, id, email, picture, now, now))
        key = None
        if guest is None or guest["id"] != id:
            key = secrets.token_urlsafe(32)
            db.execute("DELETE FROM sessions WHERE created <= ?", (_text(_now() - SIGNED_IN_FOR),))
            db.execute("INSERT INTO sessions (key_hash, player, created) VALUES (?, ?, ?)", (_hash(key), id, now))
    return {"status": "signed_in", "id": id, "name": shown, "key": key}


def sign_out(player: sqlite3.Row, key: str) -> None:
    """Make this browser's key useless. Other browsers stay signed in."""
    with _db(write=True) as db:
        if _identity(db, player) is None:
            raise Refused(409, "Sign in first, or this player would be lost.")
        db.execute("DELETE FROM sessions WHERE key_hash = ?", (_hash(key),))
        db.execute("UPDATE players SET key_hash = NULL WHERE key_hash = ?", (_hash(key),))


# Battles

def _rules(preset: str, custom: dict | None) -> dict:
    base = custom if preset == "custom" else PRESETS[preset]
    return {"bars": base["bars"], "target": base["target"], "max_loss": base["max_loss"], "risk": base["risk"],
            "fee": market.FEE, "start": engine.START, "min_trades": engine.MIN_TRADES, "min_profit": engine.MIN_PROFIT}


def start(player: sqlite3.Row, symbol: str | None, group: str | None, timeframe: str, preset: str, custom: dict | None, daily: bool) -> str:
    """Start a battle on a hidden market. Naming a `symbol` makes it practice, since you know what it is."""
    day = today().isoformat() if daily else None
    with _db() as db:
        _check_can_start(db, player["id"], day)
        row = db.execute("SELECT id, data FROM windows WHERE day = ?", (day,)).fetchone() if daily else None
    if daily:
        preset, symbol, group, timeframe = "standard", None, None, DAILY_TIMEFRAME
    bars = custom["bars"] if preset == "custom" else PRESETS[preset]["bars"]
    window_id, window = (row["id"], json.loads(row["data"])) if row else (uuid.uuid4().hex, market.pick(symbol, group, timeframe, bars))

    id, now = uuid.uuid4().hex[:12], _text(_now())
    with _db(write=True) as db:
        _check_can_start(db, player["id"], day)
        if not row:
            # Someone may have opened today's chart a moment earlier. Everyone gets that one.
            db.execute("INSERT OR IGNORE INTO windows VALUES (?, ?, ?)", (window_id, day, json.dumps(window, separators=(",", ":"))))
            if daily:
                row = db.execute("SELECT id, data FROM windows WHERE day = ?", (day,)).fetchone()
                window_id, window = row["id"], json.loads(row["data"])
        side = json.dumps(engine.new_side())
        db.execute(
            "INSERT INTO battles (id, player, ai, mode, ranked, day, symbol, name, timeframe, rules, window, cursor, you, opponent, created, updated)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (id, player["id"], BOT["id"], "daily" if daily else "practice" if symbol else preset, preset != "custom" and not symbol and not daily, day, window["symbol"], window["name"], timeframe,
             json.dumps(_rules(preset, custom)), window_id, market.CONTEXT - 1, side, side, now, now))
    return id


def _check_can_start(db, player: str, day: str | None) -> None:
    if db.execute("SELECT 1 FROM battles WHERE player = ? AND status = 'active'", (player,)).fetchone():
        raise Refused(409, "You already have a battle running. Finish it or give up first.")
    if day and db.execute("SELECT 1 FROM battles WHERE player = ? AND day = ?", (player, day)).fetchone():
        raise Refused(409, "You have already played today’s chart. A new one opens at midnight in India.")
    since = _text(_now() - timedelta(days=1))
    if db.execute("SELECT count(*) FROM battles WHERE player = ? AND created > ?", (player, since)).fetchone()[0] >= MAX_BATTLES_A_DAY:
        raise Refused(429, "That’s a lot of battles for one day. Come back tomorrow.")


class _Battle:
    """One battle while a request works on it."""

    def __init__(self, db, id: str):
        row = db.execute("SELECT * FROM battles WHERE id = ?", (id,)).fetchone()
        if row is None:
            raise Refused(404, "There is no such battle.")
        self.db, self.row, self.id = db, row, id
        self.rules, self.you, self.ai = (json.loads(row[k]) for k in ("rules", "you", "opponent"))
        self.window = json.loads(db.execute("SELECT data FROM windows WHERE id = ?", (row["window"],)).fetchone()["data"])
        self.bars, self.cursor, self.done = self.window["bars"], row["cursor"], row["status"] == "done"
        self.last = market.CONTEXT - 1 + self.rules["bars"]

    @property
    def close(self) -> float:
        return self.bars[self.cursor][C]

    def advance(self) -> None:
        self.cursor += 1
        i, bar = self.cursor, self.bars[self.cursor]
        engine.on_bar(self.you, i, bar, self.rules)
        engine.on_bar(self.ai, i, bar, self.rules)
        if self.ai["status"] == "active" and i < self.last:
            self._ai_moves(i)
        self.settle()

    def _ai_moves(self, i: int) -> None:
        # The AI only ever receives the bars both sides can see.
        move, mind = decide(self.bars[:i + 1], self.ai, self.rules)
        self.ai["mind"] = {**mind, "i": i}
        self.ai["log"] = [*self.ai.get("log", []), {"i": i, "act": mind["act"], "score": mind["score"], "says": mind["says"]}][-LOG:]
        try:
            if move and move["action"] == "close":
                engine.close_now(self.ai, i, self.close, self.rules)
            elif move:
                engine.place(self.ai, move, i, self.close, self.rules)
        except engine.OrderError:
            pass  # a bad AI order is simply not taken, like a human's

    def settle(self, forfeit: bool = False) -> None:
        """End the battle if the rules say so, and move the ratings."""
        result = {"winner": "ai", "reason": "gave up"} if forfeit else engine.verdict(self.you, self.ai, self.cursor >= self.last)
        if result is None:
            return
        for side in (self.you, self.ai):
            engine.finish(side, self.cursor, self.close, self.rules)
        if not forfeit:  # closing the last trades can change who is ahead
            result = engine.verdict(self.you, self.ai, self.cursor >= self.last) or result
        self.done = True
        change = {"elo_after": None, "elo_change": 0.0, "ai_change": 0.0}
        if self.row["ranked"] and result["winner"] != "none":
            change = self._rate({"you": 1, "draw": 0.5, "ai": 0}[result["winner"]])
        now = _text(_now())
        self.db.execute(
            "UPDATE battles SET status = 'done', winner = ?, reason = ?, you_pct = ?, ai_pct = ?, elo_after = ?, elo_change = ?, ai_change = ?, ended = ? WHERE id = ?",
            (result["winner"], result["reason"], self._pct(self.you), self._pct(self.ai), change["elo_after"], change["elo_change"], change["ai_change"], now, self.id))

    @staticmethod
    def _pct(side: dict) -> float:
        return (side["equity"] / engine.START - 1) * 100

    def _rate(self, score: float) -> dict:
        """Only the human's rating moves. If the AI's did, a result would depend on who played before."""
        elo = dict(self.db.execute("SELECT id, elo FROM players WHERE id IN (?, ?)", (self.row["player"], self.row["ai"])).fetchall())
        mine, theirs = elo[self.row["player"]], elo[self.row["ai"]]
        played = self.db.execute("SELECT count(*) FROM battles WHERE player = ? AND elo_after IS NOT NULL", (self.row["player"],)).fetchone()[0]
        change = max(12, 40 / (1 + played / 10)) * (score - 1 / (1 + 10 ** ((theirs - mine) / 400)))
        self.db.execute("UPDATE players SET elo = elo + ?, peak = max(peak, elo + ?) WHERE id = ?", (change, change, self.row["player"]))
        return {"elo_after": mine + change, "elo_change": change, "ai_change": -change}

    def save(self) -> None:
        self.db.execute("UPDATE battles SET cursor = ?, you = ?, opponent = ?, updated = ? WHERE id = ?",
                        (self.cursor, json.dumps(self.you), json.dumps(self.ai), _text(_now()), self.id))

    def update(self, after: int) -> dict:
        """What changed since bar `after`, and nothing about bars still to come."""
        row = self.db.execute("SELECT * FROM battles WHERE id = ?", (self.id,)).fetchone()
        slim = lambda side: {k: v for k, v in side.items() if k != "curve"}  # noqa: E731
        return {"cursor": self.cursor, "bars": self.bars[max(after, -1) + 1:self.cursor + 1],
                "you": {**slim(self.you), "counted": engine.real_trades(self.you)}, "ai": slim(self.ai), "result": _result(row)}

    def view(self, reveal: bool = True) -> dict:
        names = {r["id"]: r for r in self.db.execute("SELECT id, name, elo FROM players WHERE id IN (?, ?)", (self.row["player"], self.row["ai"]))}
        me, ai = names[self.row["player"]], names[self.row["ai"]]
        reveal = reveal and self.done
        known = reveal or self.row["mode"] == "practice"
        out = {
            "id": self.id, "symbol": self.row["symbol"] if known else None, "name": self.row["name"] if known else None,
            "timeframe": self.row["timeframe"], "mode": self.row["mode"], "ranked": bool(self.row["ranked"]), "day": self.row["day"],
            "rules": self.rules, "precision": 2, "context": market.CONTEXT, "last": self.last,
            "player": {"id": me["id"], "name": me["name"], "elo": round(me["elo"])},
            "opponent": {"id": ai["id"], "name": ai["name"], "elo": round(ai["elo"]), "label": BOT["label"] if ai["id"] == BOT["id"] else ""},
            "created": self.row["created"], **self.update(-1),
        }
        out["you"], out["ai"] = {**self.you, "counted": out["you"]["counted"]}, self.ai
        if reveal:  # lift the disguise: real dates and real prices
            real, scale = self.window["real"], self.window["scale"]
            out["bars"] = real[:self.cursor + 1]
            out["precision"] = self.window["precision"]
            out["real"] = {"from": real[market.CONTEXT][0], "to": real[self.cursor][0]}
            for side in (self.you, self.ai):
                for trade in side["trades"]:
                    trade["qty"] *= scale
                    for key in ("entry", "exit", "sl", "tp"):
                        trade[key] = trade[key] and trade[key] / scale
        return out


def _result(row) -> dict | None:
    if row["status"] != "done":
        return None
    return {"winner": row["winner"], "reason": row["reason"], "you_pct": row["you_pct"], "ai_pct": row["ai_pct"],
            "elo": row["elo_after"] and round(row["elo_after"]), "elo_change": round(row["elo_change"]), "ended": row["ended"]}


def act(player: sqlite3.Row, id: str, after: int, work) -> dict:
    """Run one move by the battle's own player, save it, and report what changed.

    A browser that has missed bars (a lost answer, a second tab) gets them
    instead, marked `stale`. It must not trade at a price it hasn't shown."""
    with _db(write=True) as db:
        battle = _Battle(db, id)
        if battle.row["player"] != player["id"]:
            raise Refused(403, "This is someone else’s battle.")
        if after < battle.cursor and not battle.done:
            return {**battle.update(after), "stale": True}
        if not battle.done:
            work(battle)
            battle.save()
        return battle.update(after)


def step(player, id: str, after: int, count: int) -> dict:
    def work(battle: _Battle):
        for _ in range(count):
            battle.advance()
            if battle.done:
                break
    return act(player, id, after, work)


def order(player, id: str, after: int, order: dict) -> dict:
    return act(player, id, after, lambda b: engine.place(b.you, order, b.cursor, b.close, b.rules))


def modify(player, id: str, after: int, change: dict) -> dict:
    return act(player, id, after, lambda b: engine.modify(b.you, change, b.close, b.rules))


def close(player, id: str, after: int, target: str | None = None) -> dict:
    """`target` says what the player meant, in case the order has filled in the meantime."""
    def work(battle: _Battle):
        if target == "order" and not battle.you["pending"]:
            raise Refused(409, "Your order has already filled, so the trade is open.")
        if target == "trade" and not battle.you["position"]:
            raise Refused(409, "There is no open trade to close.")
        if battle.you["pending"]:
            battle.you["pending"] = None
            return
        engine.close_now(battle.you, battle.cursor, battle.close, battle.rules)
        battle.settle()
    return act(player, id, after, work)


def give_up(player, id: str) -> dict:
    return act(player, id, 10**9, lambda b: b.settle(forfeit=True))


def get_battle(player: sqlite3.Row | None, id: str) -> dict:
    with _db() as db:
        battle = _Battle(db, id)
        mine = player is not None and battle.row["player"] == player["id"]
        if not mine and not battle.done:
            raise Refused(403, "This battle is still running. You can watch it once it’s over.")
        secret = battle.row["day"] in _secret_days(db, player)
        if not mine and secret:
            raise Refused(403, "This is today’s chart. Play it yourself first, then you can see how others did.")
        return {**battle.view(reveal=not secret), "mine": mine}


def _secret_days(db, player) -> set[str]:
    """Daily charts this player may not know yet: today's, and older ones someone is still
    playing, unless they played it through. Giving up doesn't count, or a second name
    could start today's chart just to see which market it is."""
    days = {today().isoformat(), *(r[0] for r in db.execute("SELECT day FROM battles WHERE status = 'active' AND day IS NOT NULL"))}
    if player is not None:
        days -= {r[0] for r in db.execute("SELECT day FROM battles WHERE player = ? AND day IS NOT NULL AND status = 'done' AND reason != 'gave up'", (player["id"],))}
    return days


# Lists

_ROW = """SELECT b.id, b.mode, b.ranked, b.day, b.symbol, b.name, b.timeframe, b.rules, b.status, b.winner, b.reason, b.you_pct, b.ai_pct,
    b.elo_after, b.elo_change, b.cursor, b.created, b.ended, p.name AS player FROM battles b JOIN players p ON p.id = b.player"""


def _card(row, secret_days: set[str]) -> dict:
    """A battle in a list. Markets still being played, and charts this player has yet to play, stay secret."""
    rules = json.loads(row["rules"])
    unplayed = row["day"] in secret_days
    secret = unplayed or (row["status"] == "active" and row["mode"] != "practice")
    # The AI makes the same moves for everyone on a daily chart, so its result is a hint too.
    return {**{k: row[k] for k in ("id", "mode", "day", "timeframe", "status", "winner", "you_pct", "created", "ended", "player")},
            "ai_pct": None if unplayed else row["ai_pct"], "reason": None if unplayed else row["reason"],
            "name": None if secret else row["name"],
            "ranked": bool(row["ranked"]), "elo_change": round(row["elo_change"] or 0), "elo": row["elo_after"] and round(row["elo_after"]),
            "rules": {k: rules[k] for k in ("bars", "target", "max_loss", "risk")}, "played": row["cursor"] - market.CONTEXT + 1}


def _score(db, since: str = "", until: str = "9") -> dict:
    found = dict(db.execute("SELECT winner, count(*) FROM battles WHERE status = 'done' AND (ranked OR day IS NOT NULL) AND ended >= ? AND ended < ? GROUP BY winner", (since, until)).fetchall())
    return {"humans": found.get("you", 0), "ai": found.get("ai", 0), "draws": found.get("draw", 0)}


def ranked_people() -> int:
    with _db() as db:
        return db.execute("SELECT count(DISTINCT b.player) FROM battles b JOIN players p ON p.id = b.player WHERE p.kind = 'human' AND b.elo_after IS NOT NULL").fetchone()[0]


def leaderboard(period: str = "all", limit: int = 100, shift: int = 0) -> list[dict]:
    """People, ranked from their first rated battle. Today's AI sits among them as the mark to beat, without a rank; its older versions are left out. Demo players fill the board until enough people are on it. `all` ranks by rating, `season` by rating won this month."""
    _, since, until = _season(shift) if period == "season" else ("", "", "9")
    order = "gained DESC" if period == "season" else "p.elo DESC"
    kinds = "('human')" if ranked_people() >= DEMO_LEAVES_AT else "('human', 'demo')"
    with _db() as db:
        rows = db.execute(f"""
            WITH results AS (
                SELECT player AS who, winner = 'you' AS won, winner = 'ai' AS lost, you_pct AS pct, elo_change AS gained, ended FROM battles WHERE status = 'done' AND ranked AND winner != 'none'
                UNION ALL
                SELECT ai, winner = 'ai', winner = 'you', ai_pct, ai_change, ended FROM battles WHERE status = 'done' AND ranked AND winner != 'none'
            )
            SELECT p.id, p.name, p.kind, p.elo, count(*) AS battles, sum(won) AS wins, sum(lost) AS losses, avg(pct) AS average, max(pct) AS best, sum(gained) AS gained
            FROM results r JOIN players p ON p.id = r.who WHERE r.ended >= ? AND r.ended < ? AND (p.kind IN {kinds} OR p.id = ?)
            GROUP BY p.id ORDER BY {order}, best DESC, wins DESC, p.created, p.rowid LIMIT ?""", (since, until, BOT["id"], limit)).fetchall()
    people = [r["id"] for r in rows if r["kind"] != "ai"]
    return [{"rank": people.index(r["id"]) + 1 if r["kind"] != "ai" else None, "id": r["id"], "name": r["name"], "kind": "ai" if r["kind"] == "ai" else "human", "elo": round(r["elo"]), "tier": tier(r["elo"])["name"],
             "battles": r["battles"], "wins": r["wins"], "losses": r["losses"], "draws": r["battles"] - r["wins"] - r["losses"],
             "average": r["average"], "best": r["best"], "gained": round(r["gained"])} for r in rows]


def _people(period: str, count: int, shift: int = 0) -> list[dict]:
    return [r for r in leaderboard(period, count + 1, shift) if r["kind"] != "ai"][:count]


def end_abandoned() -> None:
    """Leaving a losing battle open is a loss too. Runs when someone opens the lobby."""
    before = _text(_now() - ABANDONED_AFTER)
    with _db() as db:
        old = [r[0] for r in db.execute("SELECT id FROM battles WHERE status = 'active' AND updated < ?", (before,))]
    for id in old:
        with _db(write=True) as db:
            battle = _Battle(db, id)
            if not battle.done and battle.row["updated"] < before:
                battle.settle(forfeit=True)
                battle.save()


def lobby(player: sqlite3.Row | None) -> dict:
    end_abandoned()
    name, since, until = _season()
    day = today().isoformat()
    with _db() as db:
        seen = _secret_days(db, player)
        recent = [_card(r, seen) for r in db.execute(f"{_ROW} WHERE b.status = 'done' ORDER BY b.ended DESC LIMIT 12")]
        live = [_card(r, seen) for r in db.execute(f"{_ROW} WHERE b.status = 'active' AND b.updated > ? ORDER BY b.updated DESC LIMIT 6", (_text(_now() - timedelta(minutes=10)),))]
        ai = db.execute("SELECT * FROM players WHERE id = ?", (BOT["id"],)).fetchone()
        daily = [_card(r, seen) for r in db.execute(f"{_ROW} WHERE b.day = ? AND b.status = 'done' ORDER BY b.you_pct DESC LIMIT 10", (day,))]
        mine = db.execute("SELECT id, status FROM battles WHERE player = ? AND day = ?", (player["id"], day)).fetchone() if player else None
        score, season_score = _score(db), _score(db, since, until)
    return {
        "top": _people("all", 5), "score": score, "recent": recent, "live": live,
        "ai": {"id": ai["id"], "name": ai["name"], "label": BOT["label"], "elo": round(ai["elo"])},
        "season": {"name": name, "ends": until, "score": season_score, "podium": _people("season", 3)},
        "last_season": {"name": _season(1)[0], "podium": _people("season", 3, shift=1)},
        "daily": {"day": day, "timeframe": DAILY_TIMEFRAME, "rules": PRESETS["standard"],
                  "results": daily, "mine": dict(mine) if mine else None},
        "me": profile(player) if player else None,
    }


def _streak(days: list[str]) -> int:
    """Days in a row with today's chart finished. Today still to play doesn't break it."""
    played, day = set(days), today()
    if day.isoformat() not in played:
        day -= timedelta(days=1)
    count = 0
    while day.isoformat() in played:
        count, day = count + 1, day - timedelta(days=1)
    return count


def profile(player: sqlite3.Row) -> dict:
    with _db() as db:
        me = db.execute("SELECT * FROM players WHERE id = ?", (player["id"],)).fetchone()
        secret = _secret_days(db, me)
        history = [_card(r, secret) for r in db.execute(f"{_ROW} WHERE b.player = ? AND b.status = 'done' ORDER BY b.ended DESC, b.rowid DESC LIMIT 50", (me["id"],))]
        ratings = [round(r[0]) for r in db.execute("SELECT elo_after FROM battles WHERE player = ? AND elo_after IS NOT NULL ORDER BY ended, rowid", (me["id"],))]
        active = db.execute(f"{_ROW} WHERE b.player = ? AND b.status = 'active'", (me["id"],)).fetchone()
        days = [r[0] for r in db.execute("SELECT day FROM battles WHERE player = ? AND day IS NOT NULL AND status = 'done'", (me["id"],))]
        count = dict(db.execute("SELECT winner, count(*) FROM battles WHERE player = ? AND status = 'done' AND ranked GROUP BY winner", (me["id"],)).fetchall())
        best = db.execute("SELECT max(you_pct), avg(you_pct) FROM battles WHERE player = ? AND status = 'done' AND ranked AND winner != 'none'", (me["id"],)).fetchone()
        rated = [r[0] for r in db.execute("SELECT winner FROM battles WHERE player = ? AND status = 'done' AND ranked AND winner != 'none' ORDER BY ended DESC, rowid DESC", (me["id"],))]
    wins_in_row = next((i for i, winner in enumerate(rated) if winner != "you"), len(rated))
    rank = next((r["rank"] for r in leaderboard(limit=1_000_000) if r["id"] == me["id"]), None) if ratings else None
    return {
        "id": me["id"], "name": me["name"], "elo": round(me["elo"]), "peak": round(me["peak"]), "tier": tier(me["elo"]),
        "rank": rank, "wins": count.get("you", 0), "losses": count.get("ai", 0), "draws": count.get("draw", 0),
        "win_streak": wins_in_row, "daily_streak": _streak(days), "best": best[0], "average": best[1],
        "ratings": [START_ELO, *ratings[-99:]], "history": history, "active": _card(active, secret) if active else None,
        "settings": json.loads(me["settings"]),
    }
