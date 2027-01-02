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


def test_a_blank_newest_day_is_filled_from_the_live_price(monkeypatch):
    import pandas as pd

    from app import prices

    dates = pd.DatetimeIndex(["2026-12-29", "2026-12-30"], tz="Asia/Kolkata", name="Date")
    table = pd.DataFrame({c: [1221.0, None] for c in ["Open", "High", "Low", "Close", "Volume"]}, index=dates)

    class Ticker:
        history_metadata = {"regularMarketPrice": 1220.7, "regularMarketTime": pd.Timestamp("2026-12-30 15:40", tz="Asia/Kolkata")}

        def __init__(self, symbol):
            pass

        def history(self, interval="1d", **span):
            return table if interval == "1d" else table.iloc[:0]

    monkeypatch.setattr(prices.yf, "Ticker", Ticker)
    assert list(prices.daily("X", period="5d")["Close"]) == [1221.0, 1220.7]
    # A report written for an earlier day must not see the newer price.
    assert list(prices.daily("X", start="2026-12-01", end="2026-12-30")["Close"]) == [1221.0]


def test_chat_tries_again_when_gemini_is_busy(monkeypatch):
    from langchain_core.runnables import RunnableLambda
    from langgraph.checkpoint.memory import MemorySaver

    from app.tradingagents import chat_graph

    tries = []

    def answer(messages):
        tries.append(1)
        if len(tries) < 3:
            raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
        return AIMessage("ok")

    class Gemini:
        def __init__(self, **kwargs):
            pass

        def bind_tools(self, tools):
            return RunnableLambda(answer)

    monkeypatch.setattr(chat_graph, "ChatGoogleGenerativeAI", Gemini)
    graph = chat_graph.create_chat_graph(MemorySaver())
    result = graph.invoke({"messages": [HumanMessage("hi")]}, {"configurable": {"thread_id": "t"}})
    assert result["messages"][-1].content == "ok" and len(tries) == 3


def test_every_report_gets_one_call():
    from app.tradingagents.single_analyst_graph import with_call

    def never(question):
        raise AssertionError("asked although the report has a call")

    top = "FINAL TRANSACTION PROPOSAL: **SELL**\n\n"
    assert with_call("FINAL TRANSACTION PROPOSAL: **SELL**\n\n## Trend\nDown.", never) == top + "## Trend\nDown."
    # At the end, repeated, or sharing a line with the text
    assert with_call("## Trend\nDown.\n\n**FINAL TRANSACTION PROPOSAL: SELL**", never) == top + "## Trend\nDown."
    assert with_call("FINAL TRANSACTION PROPOSAL: **SELL** It fell.", never) == top + "It fell."
    # Missing, or the prompt's own wording copied out: ask once
    assert with_call("It fell.", lambda q: "**Sell**") == top + "It fell."
    for copied in ("**BUY/HOLD/SELL**", "**BUY** or **HOLD** or **SELL**"):
        assert with_call(f"FINAL TRANSACTION PROPOSAL: {copied}\n\nIt fell.", lambda q: "SELL") == top + "It fell."
    # No answer, or an unclear one: keep the report, never invent a call
    assert with_call("It fell.", lambda q: "BUY or SELL") == "It fell."
    assert with_call("It fell.", lambda q: 1 / 0) == "It fell."


def test_analysts_are_told_to_make_a_call(monkeypatch):
    from app.tradingagents import single_analyst_graph as single

    seen = []

    def analyst(state):
        seen.append(state["messages"][0].content)
        return {"messages": [AIMessage("Calm.")], "sentiment_report": "Calm."}

    class Gemini:
        def __init__(self, **kwargs):
            pass

        def invoke(self, question):
            return AIMessage("HOLD")

    monkeypatch.setattr(single, "ChatGoogleGenerativeAI", Gemini)
    monkeypatch.setattr(single, "create_sentiment_analyst", lambda llm: analyst)
    monkeypatch.setattr(single, "spend", lambda units: None)
    assert single.run_single_analyst("TEST", "sentiment", fresh=True) == "FINAL TRANSACTION PROPOSAL: **HOLD**\n\nCalm."
    assert seen[0].startswith("TEST") and "Always make a call" in seen[0]
