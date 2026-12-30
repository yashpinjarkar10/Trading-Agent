"""Fast checks with no network and no Gemini. Run: uv run --with pytest pytest"""
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app import symbols
from app.tradingagents.chat_graph import MAX_TURNS, recent_messages
from app.utils.errors import explain


def call(id):
    return AIMessage("", tool_calls=[{"name": "t", "args": {}, "id": id}])


def test_symbols_are_written_the_way_yahoo_wants():
    assert symbols.clean(" brk.b ") == "BRK-B"
    assert symbols.clean("reliance.ns") == "RELIANCE.NS"
    assert symbols.short("RELIANCE.NS") == "RELIANCE"
    assert symbols.short("BTC-USD") == "BTC"


def test_company_name_and_bare_symbol_resolve(monkeypatch):
    rows = [{"symbol": "HDB", "ticker": "HDB"}, {"symbol": "HDFCBANK.NS", "ticker": "HDFCBANK"}]
    monkeypatch.setattr(symbols, "_yahoo_search", lambda text: rows)
    monkeypatch.setattr(symbols, "_has_prices", lambda symbol: False)
    monkeypatch.setattr(symbols.cache, "get_or_set", lambda key, producer, ttl: producer())
    assert symbols.resolve("hdfcbank") == "HDFCBANK.NS"
    assert symbols.resolve("some bank") == "HDB"
    rows.clear()
    try:
        symbols.resolve("nothing like this")
    except symbols.SymbolNotFound:
        return
    raise AssertionError("unknown names must not reach the analysts")


def test_stopped_answer_does_not_break_the_chat():
    chat = [HumanMessage("a"), call("1"), HumanMessage("b"), call("2"), ToolMessage("r", tool_call_id="2"), AIMessage("ok")]
    kept = recent_messages(chat)
    assert [m.type for m in kept] == ["human", "human", "ai", "tool", "ai"]


def test_long_chats_are_cut_at_a_question():
    chat = [m for i in range(20) for m in (HumanMessage(str(i)), AIMessage("x"))]
    kept = recent_messages(chat)
    assert len(kept) == MAX_TURNS * 2 and kept[0].content == "12"


def test_errors_never_leak_internals():
    assert explain(Exception("429 RESOURCE_EXHAUSTED key=abc"))[0] == 429
    assert "secret" not in explain(Exception("secret path"))[1]


def test_visitors_run_out_but_the_owner_does_not(monkeypatch, tmp_path):
    from app import usage
    monkeypatch.setattr(usage.settings, "USAGE_DB_PATH", str(tmp_path / "u.sqlite"))
    monkeypatch.setattr(usage.settings, "VISITOR_DAILY_UNITS", 5)
    monkeypatch.setattr(usage.settings, "SITE_DAILY_UNITS", 8)

    def allowed(who, units):
        usage.set_visitor(who)
        try:
            usage.spend(units)
            return True
        except usage.LimitReached:
            return False
        finally:
            usage.set_visitor(None)

    assert allowed("a", 5) and not allowed("a", 1)
    assert allowed("b", 3) and not allowed("c", 1)  # whole site is used up
    assert allowed(None, 1000)


def test_company_name_survives_yahoo_refusing_details(monkeypatch):
    class Refused:
        history_metadata = {"longName": "Apple Inc.", "currency": "USD"}
        fast_info = {"marketCap": 5}

        def __init__(self, symbol): ...
        def history(self, period): ...

        @property
        def info(self):
            raise RuntimeError("401")

    monkeypatch.setattr(symbols.yf, "Ticker", Refused)
    monkeypatch.setattr(symbols.cache, "get_or_set", lambda key, producer, ttl: producer())
    facts = symbols.company("AAPL")
    assert facts["longName"] == "Apple Inc." and facts["marketCap"] == 5


def test_price_questions_skip_the_analysts(monkeypatch):
    from app.routes import quote
    from app.tradingagents.tools import get_price

    monkeypatch.setattr(quote, "latest_quote", lambda text: {"ticker": text, "price": 5.0})
    assert '"price": 5.0' in get_price.invoke({"ticker": "AAPL"})
