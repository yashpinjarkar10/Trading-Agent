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

REPORT_TTL = 1800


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
        "messages": [HumanMessage(content=ticker)],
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
    # The shared prompt makes analysts open with a trade call meant for the full
    # team. One analyst alone shouldn't be handing out buy or sell.
    return re.sub(r"(?m)^.*FINAL TRANSACTION PROPOSAL.*$\n*", "", report).strip()
