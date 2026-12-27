import logging
import os
import pathlib
import warnings
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated, Optional

from typing_extensions import TypedDict
from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from app.config.settings import settings
from app.tradingagents.tools import CHAT_TOOLS

logger = logging.getLogger(__name__)

# Suppress verbose grpc / glog warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["GLOG_minloglevel"] = "2"

if settings.LANGSMITH_API_KEY:
    os.environ["LANGSMITH_API_KEY"] = settings.LANGSMITH_API_KEY
    os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "TradingAgent")
    os.environ["LANGSMITH_TRACING"] = "true" if settings.LANGSMITH_TRACING else "false"
else:
    os.environ["LANGSMITH_TRACING"] = "false"

if not settings.GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables")

os.environ["GEMINI_API_KEY"] = settings.GEMINI_API_KEY
os.environ["GEMINI_MODEL"] = settings.GEMINI_MODEL  # read by the Wikipedia scraper

SYSTEM_MESSAGE = """You are an expert stock trading analyst assistant.

You can answer general finance and trading education questions directly. Use tools only
when the user asks for analysis of specific tickers or companies.

Tool routing rules:
- For broad analysis, final recommendations, buy/sell/hold, or portfolio decisions, call `run_comprehensive_analysis`.
- For technical, price action, indicators, trend, support/resistance, RSI, MACD, or volume questions, call `run_market_analysis`.
- For valuation, earnings, revenue, margins, balance sheet, cash flow, financial statements, or fundamentals questions, call `run_fundamentals_analysis`.
- For recent news, catalysts, events, headlines, macro impact, or insider activity, call `run_news_analysis`.
- For Reddit, StockTwits, social media, market mood, crowd positioning, or sentiment questions, call `run_sentiment_analysis`.
- For compare, versus, ranking, "which is better", or multiple-ticker questions, call `compare_stocks`.

When a tool returns an error-like message, explain the limitation clearly and do not
invent unavailable data. Format final answers in concise Markdown.
"""


class State(TypedDict):
    """Conversation state representing user/agent messages and active ticker."""
    messages: Annotated[list, add_messages]
    current_ticker: Optional[str]


@asynccontextmanager
async def open_chat_graph():
    """Yield the chat graph with persistent SQLite memory, closing the DB on exit.

    The chat route streams with `astream_events`, which needs the async saver,
    and that saver can only be created inside a running event loop. So this is
    opened from the FastAPI lifespan instead of at import time.
    """
    async with AsyncExitStack() as stack:
        try:
            db_path = pathlib.Path(settings.LANGGRAPH_DB_PATH)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            saver = await stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(str(db_path))
            )
            await saver.setup()
            logger.info("LangGraph AsyncSqliteSaver initialized at %s", db_path)
        except Exception as exc:
            logger.warning("SQLite chat memory unavailable (%s); falling back to MemorySaver", exc)
            saver = MemorySaver()
        yield create_chat_graph(saver)


def create_chat_graph(checkpointer):
    """Factory function to build and compile the Trading Chat Graph."""
    llm = ChatGoogleGenerativeAI(
        model=settings.GEMINI_MODEL,
        api_key=settings.GEMINI_API_KEY,
        temperature=0.3,
    )
    llm_with_tools = llm.bind_tools(CHAT_TOOLS)

    def tool_calling_llm(state: State):
        messages = state["messages"]
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_MESSAGE)] + messages
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    builder = StateGraph(State)
    builder.add_node("tool_calling_llm", tool_calling_llm)
    builder.add_node("tools", ToolNode(CHAT_TOOLS))

    # Graph routing edges
    builder.add_edge(START, "tool_calling_llm")
    builder.add_conditional_edges(
        "tool_calling_llm",
        tools_condition,
        {
            "tools": "tools",
            END: END,
        },
    )
    builder.add_edge("tools", "tool_calling_llm")

    return builder.compile(checkpointer=checkpointer)
