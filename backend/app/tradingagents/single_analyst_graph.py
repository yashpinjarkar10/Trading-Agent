import logging
import re
from datetime import datetime
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from app.tradingagents.agents.utils.agent_states import AgentState
from langchain_google_genai import ChatGoogleGenerativeAI
from app.config.settings import settings
from app.cache import cache
from app.usage import REPORT, spend
from app.utils.errors import RETRY_WHEN_BUSY

from app.tradingagents.agents.analysts.market_analyst import create_market_analyst
from app.tradingagents.agents.analysts.fundamentals_analyst import create_fundamentals_analyst
from app.tradingagents.agents.analysts.news_analyst import create_news_analyst
from app.tradingagents.agents.analysts.sentiment_analyst import create_sentiment_analyst

from app.tradingagents.agents.utils.agent_utils import (
    get_stock_data,
    get_indicators,
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement,
    get_news,
    get_global_news,
    get_insider_transactions
)

logger = logging.getLogger(__name__)

REPORT_TTL = 1800

# The shared prompts only ask for a call if an analyst happens to have one.
ASK_FOR_CALL = (
    "Once you have the data, write your report. Its first line must be your own call, based only on "
    "what you read, in exactly this form with one of the three words: "
    "FINAL TRANSACTION PROPOSAL: **BUY** or **HOLD** or **SELL**. "
    "Always make a call. If the evidence is mixed or thin, choose HOLD and say why."
)
CALL = re.compile(r"[*_#> \t]*FINAL TRANSACTION PROPOSAL[:*_ \t]*((?:BUY|HOLD|SELL)\b(?:[^\w\n]+(?:or[^\w\n]+)?(?:BUY|HOLD|SELL)\b)*)?[*_. \t]*", re.I)


def run_single_analyst(ticker: str, analyst_type: str, fresh: bool = False) -> str:
    """One analyst's markdown report. Reused for half an hour, because the free
    Gemini plan is small and the chat and the Reports page ask for the same ones."""
    key = f"report:{ticker}:{analyst_type}"
    if fresh:
        cache.delete(key)
    return cache.get_or_set(key, lambda: _write_report(ticker, analyst_type), REPORT_TTL)


def _write_report(ticker: str, analyst_type: str) -> str:
    spend(REPORT)

    # Initialize LLM directly
    llm = ChatGoogleGenerativeAI(
        model=settings.GEMINI_MODEL,
        api_key=settings.GEMINI_API_KEY
    )
    
    # Configure tools and analyst node
    tools = []
    analyst_node = None
    report_key = ""
    
    if analyst_type == "market":
        analyst_node = create_market_analyst(llm)
        tools = [get_stock_data, get_indicators]
        report_key = "market_report"
    elif analyst_type == "fundamentals":
        analyst_node = create_fundamentals_analyst(llm)
        tools = [get_fundamentals, get_balance_sheet, get_cashflow, get_income_statement]
        report_key = "fundamentals_report"
    elif analyst_type == "news":
        analyst_node = create_news_analyst(llm)
        tools = [get_news, get_global_news, get_insider_transactions]
        report_key = "news_report"
    elif analyst_type == "sentiment":
        analyst_node = create_sentiment_analyst(llm)
        tools = [get_news]
        report_key = "sentiment_report"
    else:
        raise ValueError(f"Unknown analyst type: {analyst_type}")
        
    tool_node = ToolNode(tools)
    
    # Build graph
    workflow = StateGraph(AgentState)
    workflow.add_node("analyst", analyst_node, retry_policy=RETRY_WHEN_BUSY)
    workflow.add_node("tools", tool_node)
    
    workflow.add_edge(START, "analyst")
    
    def should_continue(state: AgentState):
        messages = state.get("messages", [])
        if messages and hasattr(messages[-1], "tool_calls") and messages[-1].tool_calls:
            return "tools"
        return END
        
    workflow.add_conditional_edges("analyst", should_continue, {"tools": "tools", END: END})
    workflow.add_edge("tools", "analyst")
    
    graph = workflow.compile()
    
    today = datetime.now().strftime("%Y-%m-%d")
    initial_state = {
        "messages": [HumanMessage(content=f"{ticker}\n\n{ASK_FOR_CALL}")],
        "company_of_interest": ticker,
        "trade_date": today,
        "asset_type": "crypto" if ticker.endswith("-USD") else "stock",
        "market_report": "",
        "sentiment_report": "",
        "news_report": "",
        "fundamentals_report": ""
    }
    
    # Run the graph
    result = graph.invoke(initial_state)
    
    report = (result.get(report_key) or "").strip()
    if not report:
        raise RuntimeError(f"The {analyst_type} analyst returned an empty report for {ticker}")
    return with_call(report, lambda question: llm.invoke(question).text)


def with_call(report: str, ask) -> str:
    """The report with exactly one buy, hold or sell line, at the top. `ask` puts
    a question to the model, and is only used when the report has no clear call."""
    words = [(m.group(1) or "").upper() for m in CALL.finditer(report)]
    call = next((w for w in words if w in {"BUY", "HOLD", "SELL"}), None)
    body = CALL.sub("", report).strip()
    if call is None:
        try:
            answer = ask(
                "Based only on this report, would its writer buy, hold or sell? If it is mixed, say HOLD. "
                f"Answer with one word: BUY, HOLD or SELL.\n\n{body}"
            )
            found = set(re.findall(r"\b(BUY|HOLD|SELL)\b", answer.upper()))
            call = found.pop() if len(found) == 1 else None
        except Exception:
            # A finished report is worth keeping even when this question fails.
            logger.warning("Could not get a call for a finished report", exc_info=True)
    return f"FINAL TRANSACTION PROPOSAL: **{call}**\n\n{body}" if call else body
