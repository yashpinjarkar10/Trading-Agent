"""Battle rules, with no network. Run: uv run --with pytest pytest"""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.arena import engine, market, routes, store

RULES = {"bars": 60, "target": 8, "max_loss": 5, "risk": 2, "fee": 0.0, "start": engine.START, "min_trades": 3}


def bar(o, h, l, c):
    return [0, o, h, l, c, 1]


def opened(side="buy", sl=99.0, tp=102.0, rules=RULES, **extra):
    me = engine.new_side()
    engine.place(me, {"side": side, "sl": sl, "tp": tp, "risk": 1, **extra}, 0, 100.0, rules)
    return me


def test_a_stopped_trade_costs_exactly_the_chosen_risk_even_with_fees():
    me = opened(rules={**RULES, "fee": 0.0005})
    engine.on_bar(me, 1, bar(100, 100.5, 98, 98.5), {**RULES, "fee": 0.0005})
    assert me["balance"] == pytest.approx(99_000) and me["trades"][0]["r"] == pytest.approx(-1)
    assert me["trades"][0]["reason"] == "stop"


def test_take_profit_pays_the_reward_ratio():
    me = opened()
    engine.on_bar(me, 1, bar(100, 102.5, 99.5, 102), RULES)
    assert me["trades"][0]["r"] == pytest.approx(2) and me["trades"][0]["exit"] == 102


def test_stop_counts_when_one_bar_touches_both():
    me = opened()
    engine.on_bar(me, 1, bar(100, 103, 98, 102), RULES)
    assert me["trades"][0]["reason"] == "stop"


def test_gaps_fill_at_the_open():
    me = opened()
    engine.on_bar(me, 1, bar(97, 98, 96, 97), RULES)
    assert me["trades"][0]["exit"] == 97
    me = opened(side="sell", sl=101, tp=98)
    engine.on_bar(me, 1, bar(97, 98, 96, 97), RULES)
    assert me["trades"][0]["exit"] == 97 and me["trades"][0]["pnl"] > 0


def test_limit_order_cannot_profit_from_a_high_that_came_first():
    me = opened(type="limit", price=99.5, sl=99.0, tp=100.5)
    assert me["pending"] and not me["position"]
    engine.on_bar(me, 1, bar(100, 101, 99.4, 99.6), RULES)
    assert me["position"]["entry"] == 99.5 and not me["trades"]
    engine.on_bar(me, 2, bar(99.6, 100.6, 99.5, 100.5), RULES)
    assert me["trades"][0]["reason"] == "take profit"


def test_stop_order_waits_and_is_dropped_when_price_jumps_past_its_target():
    me = opened(type="stop", price=101, sl=99, tp=103)
    engine.on_bar(me, 1, bar(104, 105, 103.5, 104), RULES)
    assert me["pending"] is None and me["position"] is None and me["equity"] == engine.START


def test_max_loss_and_target_end_trading_inside_the_bar():
    rules = {**RULES, "max_loss": 1, "target": 1}
    me = engine.new_side()
    engine.place(me, {"side": "buy", "sl": 90.0, "tp": None, "risk": 2}, 0, 100.0, rules)
    up, down = dict(me, trades=[], curve=[1], position=dict(me["position"])), me
    engine.on_bar(down, 1, bar(100, 101, 92, 99), rules)
    assert down["status"] == "out" and down["balance"] == pytest.approx(99_000)
    engine.on_bar(up, 1, bar(100, 106, 99, 100), rules)
    assert up["status"] == "target" and up["balance"] == pytest.approx(101_000)


@pytest.mark.parametrize("order", [
    {"side": "buy", "sl": 101, "risk": 1}, {"side": "buy", "sl": 99, "tp": 99.5, "risk": 1},
    {"side": "sell", "sl": 99, "risk": 1}, {"side": "buy", "sl": 99, "risk": 3}, {"side": "buy", "sl": 99, "risk": float("nan")},
    {"side": "buy", "type": "limit", "price": 101, "sl": 99, "risk": 1}, {"side": "buy", "type": "stop", "price": 99, "sl": 98, "risk": 1},
    {"side": "buy", "sl": 99.999, "risk": 1}, {"side": "buy", "sl": 99, "risk": 0.01}, {"side": "buy", "type": "limit", "sl": 99, "risk": 1},
])
def test_bad_orders_are_refused(order):
    with pytest.raises(engine.OrderError):
        engine.place(engine.new_side(), order, 0, 100.0, RULES)


def test_stop_cannot_be_moved_to_risk_more_than_allowed():
    me = opened()
    engine.modify(me, {"sl": 98.0}, 100.0, RULES)  # 1% becomes 2%: still allowed
    with pytest.raises(engine.OrderError):
        engine.modify(me, {"sl": 97.0}, 100.0, RULES)
    engine.modify(me, {"sl": 99.5, "tp": None}, 100.0, RULES)
    assert me["position"]["tp"] is None


TRADE = {"opened": 1, "closed": 2, "risk_cash": 1000}


def side(equity, trades=3, status="active", trade=TRADE):
    return {**engine.new_side(), "equity": equity, "trades": [trade] * trades, "status": status}


def test_who_wins():
    v = engine.verdict
    assert v(side(101_000), side(99_000), False) is None
    assert v(side(101_000), side(99_000), True) == {"winner": "you", "reason": "time"}
    assert v(side(99_000), side(101_000, 0), True)["winner"] == "ai"
    assert v(side(108_000, 1, "target"), side(99_000), False) == {"winner": "you", "reason": "target"}
    assert v(side(101_000), side(108_000, 3, "target"), False)["winner"] == "ai"
    assert v(side(95_000, 3, "out"), side(99_000), False) == {"winner": "ai", "reason": "max loss"}
    assert v(side(101_000, 3), side(95_000, 3, "out"), False) == {"winner": "you", "reason": "max loss"}


def test_sitting_still_or_dust_trades_never_win():
    v, out = engine.verdict, side(95_000, 3, "out")
    assert v(side(100_000, 0), side(99_000), True)["winner"] == "none"
    assert v(side(100_000, 0), out, False) is None
    assert v(side(100_000, 3), side(99_000), True)["winner"] == "draw"  # ahead, but made nothing
    assert v(side(101_000, trade={**TRADE, "risk_cash": 1}), side(99_000), True)["winner"] == "none"
    assert v(side(101_000, trade={**TRADE, "closed": 1}), side(99_000), True)["winner"] == "none"


def test_a_jump_past_the_target_wins_even_if_the_stop_is_touched_later():
    me = opened(sl=95, tp=105)
    engine.on_bar(me, 1, bar(106, 107, 94, 95), RULES)
    assert me["trades"][0]["reason"] == "take profit" and me["trades"][0]["exit"] == 106


def test_limit_order_takes_profit_when_the_bar_closes_past_the_target():
    me = opened(type="limit", price=98, sl=95, tp=105)
    engine.on_bar(me, 1, bar(100, 107, 97, 106), RULES)
    assert me["trades"][0]["reason"] == "take profit" and me["trades"][0]["exit"] == 105


DAY = 86_400


def real_rows(count):
    return [[1_500_000_000 + i * 3600, 50.0, 50.1, 49.9, 50.0, 5] for i in range(count)]


def test_dates_are_hidden():
    hidden = market.hide_dates([1000 * DAY + 3600, 1000 * DAY + 7200, 1003 * DAY + 3600])
    assert [t - market.BASE_TIME for t in hidden] == [0, 3600, DAY]


def test_prices_are_disguised():
    bars, scale = market.disguise(real_rows(market.CONTEXT + 5))
    assert bars[market.CONTEXT - 1][1:] == [1000, 1002, 998, 1000, 1000] and scale == 20


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(store.settings, "ARENA_DB_PATH", str(tmp_path / "arena.sqlite"))
    monkeypatch.setattr(market, "_load", lambda symbol, timeframe: ("Secret Motors", real_rows(600)))
    monkeypatch.setattr(market, "resolve", lambda text: text)
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


def join(client, name="Asha"):
    return {"Authorization": "Bearer " + client.post("/api/arena/players", json={"name": name}).json()["key"]}


def begin(client, me, **body):
    r = client.post("/api/arena/battles", json={"preset": "blitz", **body}, headers=me)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_a_whole_battle_and_its_rating(client):
    me = join(client)
    id = begin(client, me)
    url = f"/api/arena/battles/{id}"
    seen = client.get(url, headers=me).json()
    assert len(seen["bars"]) == market.CONTEXT and "real" not in seen  # no future, no dates
    lists = client.get("/api/arena/lobby", headers=me).text
    assert seen["name"] is None and seen["symbol"] is None and "Secret" not in lists  # no market either
    at = seen["cursor"]
    for _ in range(3):
        r = client.post(f"{url}/order", json={"after": at, "side": "buy", "sl": 990, "tp": 1030, "risk": 1}, headers=me)
        assert r.status_code == 200 and r.json()["you"]["position"]
        at = client.post(f"{url}/step", json={"after": at}, headers=me).json()["cursor"]
        client.post(f"{url}/close", json={"after": at}, headers=me)
    while True:
        r = client.post(f"{url}/step", json={"after": at, "count": 10}, headers=me).json()
        at = r["cursor"]
        if r["result"]:
            break
    assert r["result"]["winner"] in ("you", "ai", "draw")
    done = client.get(url).json()  # anyone can look once it is over
    assert done["name"] == "Secret Motors" and done["bars"][0][4] == 50 and done["you"]["trades"][0]["entry"] == pytest.approx(50)
    assert done["real"]["from"] > 1_500_000_000 and len(done["you"]["curve"]) == 61 and not done["mine"]
    board = client.get("/api/arena/leaderboard").json()["rows"]
    assert {row["kind"] for row in board} == {"human", "ai"}
    human, ai = (next(row for row in board if row["kind"] == kind) for kind in ("human", "ai"))
    assert ai["elo"] == 1000 and ai["rank"] is None and human["rank"] == 1  # people are ranked from their first battle; the AI is the yardstick
    mine = client.get("/api/arena/lobby", headers=me).json()["me"]
    assert mine["active"] is None and len(mine["history"]) == 1


def test_lost_answers_do_not_skip_bars(client):
    me = join(client)
    url = f"/api/arena/battles/{begin(client, me)}"
    first = client.post(f"{url}/step", json={"after": market.CONTEXT - 1}, headers=me).json()
    again = client.post(f"{url}/step", json={"after": market.CONTEXT - 1}, headers=me).json()
    assert first["cursor"] == again["cursor"] and first["bars"] == again["bars"]


def test_players_cannot_touch_or_watch_each_others_running_battles(client):
    me, other = join(client), join(client, "Ravi")
    url = f"/api/arena/battles/{begin(client, me)}"
    assert client.post(f"{url}/step", json={"after": 149}, headers=other).status_code == 403
    assert client.post(f"{url}/step", json={"after": 149}).status_code == 401
    assert client.get(url, headers=other).status_code == 403
    assert client.post("/api/arena/battles", json={"symbol": "TCS.NS"}, headers=me).status_code == 409
    assert client.post(f"{url}/give-up", headers=me).json()["result"]["winner"] == "ai"
    begin(client, me)


def test_todays_chart_is_the_same_for_all_and_played_once(client, monkeypatch):
    me, other = join(client), join(client, "Ravi")
    id = begin(client, me, daily=True)
    client.post(f"/api/arena/battles/{id}/give-up", headers=me)
    assert client.post("/api/arena/battles", json={"daily": True}, headers=me).status_code == 409
    assert client.get(f"/api/arena/battles/{id}", headers=other).status_code == 403  # no peeking first
    assert "Secret" not in client.get("/api/arena/lobby", headers=other).text
    second = begin(client, other, daily=True)
    client.post(f"/api/arena/battles/{second}/give-up", headers=other)
    own = client.get(f"/api/arena/battles/{second}", headers=other).json()
    assert own["name"] is None and "real" not in own  # giving up is no way to find out which market it is
    assert client.get(f"/api/arena/battles/{id}", headers=other).status_code == 403
    third = join(client, "Meera")
    url, at = f"/api/arena/battles/{begin(client, third, daily=True)}", 149
    lists = client.get("/api/arena/lobby", headers=third).json()
    assert all(c["ai_pct"] is None for c in lists["recent"] + lists["daily"]["results"])
    tomorrow = store.today() + timedelta(days=1)
    with monkeypatch.context() as later:  # past midnight, while Meera is still playing
        later.setattr(store, "today", lambda: tomorrow)
        assert client.get(f"/api/arena/battles/{id}", headers=third).status_code == 403
        assert "Secret" not in client.get("/api/arena/lobby", headers=third).text
    while not (r := client.post(f"{url}/step", json={"after": at, "count": 10}, headers=third).json())["result"]:
        at = r["cursor"]
    assert client.get(url, headers=third).json()["name"] == "Secret Motors"
    assert client.get(f"/api/arena/battles/{id}", headers=third).status_code == 200
    with store._db() as db:
        assert db.execute("SELECT count(DISTINCT window) FROM battles").fetchone()[0] == 1
    assert client.get("/api/arena/lobby", headers=me).json()["me"]["daily_streak"] == 1


def test_an_abandoned_battle_is_a_loss(client):
    me = join(client)
    begin(client, me)
    with store._db(write=True) as db:
        db.execute("UPDATE battles SET updated = '2020-01-01T00:00:00Z'")
    mine = client.get("/api/arena/lobby", headers=me).json()["me"]
    assert mine["active"] is None and mine["losses"] == 1 and mine["elo"] < 1000


def test_practice_rules_do_not_move_ratings(client):
    me = join(client)
    id = begin(client, me, preset="custom", custom={"bars": 30, "target": 5, "max_loss": 5, "risk": 1})
    client.post(f"/api/arena/battles/{id}/give-up", headers=me)
    assert client.get("/api/arena/leaderboard").json()["rows"] == []


def test_picking_the_market_yourself_is_practice(client):
    me = join(client)
    seen = client.get(f"/api/arena/battles/{begin(client, me, symbol='AAPL')}", headers=me).json()
    assert seen["name"] == "Secret Motors" and not seen["ranked"]


def test_names_are_checked(client):
    join(client)
    for name, code in [("asha", 409), ("ab", 422), ("<script>", 422), ("AI boss", 422), ("आशा पाटील", 200)]:
        assert client.post("/api/arena/players", json={"name": name}).status_code == code


def test_settings_are_kept_with_the_player(client):
    me, other = join(client), join(client, "Ravi")
    setup = {"mystery": True, "group": None, "market": {"symbol": "AAPL", "name": "Apple"}, "timeframe": "5m", "preset": "blitz", "custom": {"bars": 100, "target": 8, "max_loss": 5, "risk": 2}}
    url = "/api/arena/players/me/settings"
    assert client.post(url, json={"setup": setup}, headers=me).status_code == 200
    assert client.post(url, json={"sound": False, "layout": {"type": "line"}}, headers=me).status_code == 200
    saved = lambda who: client.get("/api/arena/lobby", headers=who).json()["me"]["settings"]
    assert saved(me) == {"setup": setup, "sound": False, "layout": {"type": "line"}}
    assert saved(other) == {}
    assert client.post(url, json={"layout": {"x": "y" * 300_001}}, headers=me).status_code == 422
    assert client.post(url, json={"sound": True}).status_code == 401


def test_first_visitors_at_the_same_moment(client):
    with ThreadPoolExecutor(12) as pool:
        codes = list(pool.map(lambda _: client.get("/api/arena/lobby").status_code, range(24)))
    assert set(codes) == {200}


def test_people_are_ranked_against_each_other(client):
    for name, elo in [("Asha", 1030), ("Ravi", 990), ("Meera", 1030), ("Watcher", 1500)]:
        me = join(client, name)
        if name != "Watcher":  # never played, so never ranked
            id = begin(client, me)
            client.post(f"/api/arena/battles/{id}/give-up", headers=me)
        with store._db(write=True) as db:
            db.execute("UPDATE players SET elo = ? WHERE name = ?", (elo, name))
    lobby = client.get("/api/arena/lobby", headers=me).json()
    assert [(r["rank"], r["name"]) for r in lobby["top"]] == [(1, "Asha"), (2, "Meera"), (3, "Ravi")]
    assert lobby["me"]["rank"] is None
    assert [r["kind"] for r in client.get("/api/arena/leaderboard").json()["rows"]] == ["human", "human", "ai", "human"]
    with store._db(write=True) as db:  # an AI that has since been replaced leaves the board, its battles stay
        db.execute("INSERT INTO players (id, name, kind, elo, peak, created) VALUES ('ai-old', 'Old AI', 'ai', 1000, 1000, '2026-01-01')")
        db.execute("UPDATE battles SET ai = 'ai-old'")
    assert [r["kind"] for r in client.get("/api/arena/leaderboard").json()["rows"]] == ["human"] * 3


def test_moves_never_hit_something_the_player_has_not_seen(client):
    me = join(client)
    url = f"/api/arena/battles/{begin(client, me)}"
    client.post(f"{url}/step", json={"after": 149, "count": 3}, headers=me)  # say this answer got lost
    late = client.post(f"{url}/order", json={"after": 149, "side": "buy", "sl": 900, "risk": 1}, headers=me).json()
    assert late["stale"] and late["you"]["position"] is None and len(late["bars"]) == 3
    assert client.post(f"{url}/order", json={"after": 152, "side": "buy", "sl": 900, "risk": 1}, headers=me).json()["you"]["position"]
    assert client.post(f"{url}/close", json={"after": 152, "target": "order"}, headers=me).status_code == 409
    assert client.post(f"{url}/close", json={"after": 152, "target": "trade"}, headers=me).json()["you"]["position"] is None


def test_waiting_orders_need_a_workable_stop_loss():
    me = engine.new_side()
    order = {"side": "buy", "type": "stop", "price": 101.0, "sl": 100.5, "tp": 103.0, "risk": 1}
    with pytest.raises(engine.OrderError):  # it would be stopped out by the bar that fills it
        engine.place(me, order, 0, 100.0, RULES)
    engine.place(me, {**order, "sl": 99.0}, 0, 100.0, RULES)
    with pytest.raises(engine.OrderError):
        engine.modify(me, {"sl": None}, 100.0, RULES)


def test_half_days_and_future_volume_give_nothing_away():
    day = lambda n, bars: [[n * 86_400 + i * 3600, 1.0, 1.0, 1.0, 1.0, 5] for i in range(bars)]
    rows = [r for n in range(40) for r in day(n, 3 if n == 20 else 7)]
    assert {r[0] // 86_400 for r in market._full_days(rows)} == set(range(40)) - {20}
    rows = rows[:market.CONTEXT + 5]
    busy = [[*r[:5], 9_999] if i >= market.CONTEXT else r for i, r in enumerate(rows)]
    assert market.disguise(rows)[0][0][5] == market.disguise(busy)[0][0][5] == 1000


def test_the_ai_shows_the_checks_it_trades_on(client):
    me = join(client)
    seen = client.post(f"/api/arena/battles/{begin(client, me)}/step", json={"after": 149, "count": 5}, headers=me).json()["ai"]
    mind = seen["mind"]
    assert len(mind["checks"]) == 6 and mind["score"] == sum(c["vote"] for c in mind["checks"]) and mind["says"]
    assert mind["i"] == 154 and [line["i"] for line in seen["log"]] == [150, 151, 152, 153, 154]


# Accounts

@pytest.fixture
def google(monkeypatch):
    """Google says yes to anyone: the credential is used as their Google id."""
    monkeypatch.setattr(routes.config, "GOOGLE_CLIENT_ID", "test-client")
    monkeypatch.setattr(routes.signin, "google", lambda credential: {"subject": credential, "email": f"{credential}@example.com", "picture": f"https://pics.example.com/{credential}"})


def _as(key):
    return {"Authorization": f"Bearer {key}"}


def _join(client, name):
    return client.post("/api/arena/players", json={"name": name}).json()


def _google(client, who, key=None, **more):
    return client.post("/api/arena/account/google", json={"credential": who, **more}, headers=_as(key) if key else {})


def test_a_guest_who_signs_in_stays_the_same_player_everywhere(client, google):
    guest = _join(client, "Asha")
    first = _google(client, "g-asha", guest["key"]).json()
    assert first == {"status": "signed_in", "id": guest["id"], "name": "Asha", "key": None}
    assert client.get("/api/arena/account", headers=_as(guest["key"])).json() == {
        "signed_in": True, "email": "g-asha@example.com", "picture": "https://pics.example.com/g-asha",
        "player": {"id": guest["id"], "name": "Asha"}, "google_client_id": "test-client",
    }
    phone = _google(client, "g-asha").json()
    assert phone["id"] == guest["id"] and phone["key"] not in (None, guest["key"])
    assert client.post("/api/arena/players/me", json={"name": "Asha P"}, headers=_as(phone["key"])).status_code == 200
    assert store.find_player(guest["key"])["name"] == "Asha P"


def test_a_new_account_without_a_guest_picks_a_name(client, google):
    _join(client, "Taken")
    assert _google(client, "g-new").json() == {"status": "name_needed"}
    assert _google(client, "g-new", name="Taken").status_code == 409
    made = _google(client, "g-new", name="Ravi").json()
    assert made["status"] == "signed_in" and store.find_player(made["key"])["name"] == "Ravi"


def test_guest_battles_are_not_left_behind_without_asking(client, google):
    _google(client, "g-asha", _join(client, "Asha")["key"])
    fresh = _join(client, "Fresh")
    assert _google(client, "g-asha", fresh["key"]).json()["status"] == "signed_in"  # no battles, nothing to lose
    played = _join(client, "Played")
    assert client.post("/api/arena/battles", json={}, headers=_as(played["key"])).status_code == 200
    assert _google(client, "g-asha", played["key"]).json() == {"status": "other_player", "name": "Asha", "guest": "Played"}
    assert _google(client, "g-asha", played["key"], switch=True).json()["name"] == "Asha"


def test_a_second_account_never_takes_over_a_signed_in_player(client, google):
    asha = _join(client, "Asha")
    _google(client, "g-asha", asha["key"])
    assert _google(client, "g-other", asha["key"]).json() == {"status": "name_needed"}


def test_signing_out_ends_only_this_browser(client, google):
    guest = _join(client, "Asha")
    out = lambda key: client.post("/api/arena/account/sign-out", headers=_as(key)).status_code
    assert out(guest["key"]) == 409  # a guest's key is all they have
    _google(client, "g-asha", guest["key"])
    phone = _google(client, "g-asha").json()["key"]
    assert out(guest["key"]) == 200 and store.find_player(guest["key"]) is None
    assert store.find_player(phone)["name"] == "Asha"
    assert out(phone) == 200 and store.find_player(phone) is None


def test_old_sign_ins_run_out(client, google, monkeypatch):
    key = _google(client, "g-asha", name="Asha").json()["key"]
    later = store._now() + store.SIGNED_IN_FOR + timedelta(days=1)
    monkeypatch.setattr(store, "_now", lambda: later)
    assert store.find_player(key) is None


def test_forged_sign_ins_are_refused(client, monkeypatch):
    monkeypatch.setattr(routes.config, "GOOGLE_CLIENT_ID", "")
    assert _google(client, "anything").status_code == 503  # off until a client id is set
    monkeypatch.setattr(routes.config, "GOOGLE_CLIENT_ID", "test-client")
    assert _google(client, "not.a.token").status_code == 401


def test_a_file_from_before_pictures_still_works(client, google):
    import sqlite3
    with sqlite3.connect(store.settings.ARENA_DB_PATH) as db:
        db.execute("CREATE TABLE identities (provider TEXT NOT NULL, subject TEXT NOT NULL, player TEXT NOT NULL, email TEXT, created TEXT NOT NULL, last_sign_in TEXT NOT NULL, PRIMARY KEY (provider, subject))")
    key = _google(client, "g-asha", name="Asha").json()["key"]
    assert client.get("/api/arena/account", headers=_as(key)).json()["picture"] == "https://pics.example.com/g-asha"


# Backup and demo players

def _closed_wal(path):
    import sqlite3
    return sqlite3.connect(path).execute("SELECT count(*) FROM players WHERE kind = 'human'").fetchone()[0]


def test_battles_survive_a_wiped_disk(monkeypatch, tmp_path):
    from app.arena.backup import Backup
    bucket = tmp_path / "bucket"
    bucket.mkdir()

    def server(n):
        monkeypatch.setattr(store.settings, "ARENA_DB_PATH", str(tmp_path / f"disk{n}" / "arena.sqlite"))
        backup = Backup(store.settings.ARENA_DB_PATH, str(bucket))
        backup.start()
        return backup

    first = server(1)
    key = store.create_player("Asha")["key"]
    assert first.save() and not first.save()  # unchanged: nothing to copy
    second = server(2)
    assert store.find_player(key)["name"] == "Asha"
    store.create_player("Bela")
    assert second.save()
    # The old server is shutting down and must not write over the new one's copy.
    assert not first.save() and _closed_wal(bucket / "arena.sqlite") == 2
    # A broken newest copy: the one from today is used.
    (bucket / "arena.sqlite").write_bytes(b"broken")
    server(3)
    assert store.find_player(key)
    # Nothing readable: refuse, so good copies are never replaced by an empty file.
    for copy in bucket.glob("*.sqlite"):
        copy.write_bytes(b"broken")
    with pytest.raises(RuntimeError):
        server(4)


def test_demo_players_only_see_what_a_person_would(monkeypatch, tmp_path):
    import math

    from app.arena import demo
    monkeypatch.setattr(store.settings, "ARENA_DB_PATH", str(tmp_path / "arena.sqlite"))
    rows = [[1_500_000_000 + i * 3600, *(50 + 4 * math.sin(i / 9) + x for x in (0, 0.4, -0.4, 0.2 * math.cos(i))), 100 + i % 7] for i in range(700)]
    monkeypatch.setattr(market, "_load", lambda symbol, timeframe: ("Test", rows))
    monkeypatch.setattr(demo.time, "sleep", lambda s: None)
    seen = []
    real = demo.move
    monkeypatch.setattr(demo, "move", lambda style, bars, me, rules: seen.append(len(bars)) or real(style, bars, me, rules))
    assert demo.turn()
    assert seen[0] == market.CONTEXT and seen == sorted(set(seen))  # one more bar each time, never the future
    with store._db() as db:
        assert db.execute("SELECT count(*) FROM battles WHERE status = 'done' AND player LIKE 'demo-%'").fetchone()[0] == 1


def test_demo_players_fill_todays_chart_a_few_at_a_time(monkeypatch, tmp_path):
    import math

    from app.arena import demo
    monkeypatch.setattr(store.settings, "ARENA_DB_PATH", str(tmp_path / "arena.sqlite"))
    rows = [[1_500_000_000 + i * 3600, *(50 + 4 * math.sin(i / 9) + x for x in (0, 0.4, -0.4, 0.2 * math.cos(i))), 100 + i % 7] for i in range(700)]
    monkeypatch.setattr(market, "_load", lambda symbol, timeframe: ("Test", rows))
    monkeypatch.setattr(demo.time, "sleep", lambda s: None)

    def dailies():
        with store._db() as db:
            return db.execute("SELECT player, window, ranked FROM battles WHERE day = ? AND status = 'done'", (store.today().isoformat(),)).fetchall()

    for _ in range(5):
        demo.turn()
    assert len(dailies()) == 3  # the rest wait, and normal battles go on
    for n in (4, 5, 6, 6):  # an hour later, and so on, but never more than six
        with store._db(write=True) as db:
            db.execute("UPDATE battles SET created = '2000-01-01T00:00:00Z'")
        demo.turn()
        assert len(dailies()) == n
    found = dailies()
    assert len({r["player"] for r in found}) == 6 and len({r["window"] for r in found}) == 1 and not any(r["ranked"] for r in found)
    # A visitor sees who played and how they did, but not which market it was.
    daily = store.lobby(None)["daily"]
    assert len(daily["results"]) == 6 and all(r["name"] is None for r in daily["results"])
