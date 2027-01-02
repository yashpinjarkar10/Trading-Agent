# Trading Agent

Stock research with a team of AI analysts. Look up any company, see its price and chart, and have the analysts read the accounts, the news and the market mood.

**Live site: https://trading-agent-silk.vercel.app**

Built with FastAPI, LangGraph, Google Gemini and React. The AI can be wrong, and nothing here is financial advice.

## What it does

- **Markets:** click the name to search by company or symbol, with price, chart and a chat that knows which stock you are looking at.
- **Research:** four analysts (chart, financials, news, sentiment) each write a report and can say buy, hold or sell.
- **Full team:** ask the chat for the full team's view. Four analysts report, a bull and a bear argue, a risk panel reviews, and a portfolio manager decides.
- **World events:** earthquakes, disasters, economic releases and headlines on a map.
- **Battle:** trade a hidden chart against an AI on the same candles, and get ranked against everyone else who has played. The market and dates are revealed at the end. You trade in a full terminal (drawing tools, 1,800+ indicators, candle-by-candle replay with Space) while the AI works in the corner; click it to see its whole desk. Six simple chart checks vote on every candle and decide its trades.

## How the full team decides

```mermaid
graph LR
    Q[Your question] --> A[Four analysts<br/>market, sentiment, news, fundamentals]
    A --> D[Bull and bear researchers argue]
    D --> M[Research manager weighs the case]
    M --> T[Trader drafts a plan]
    T --> R[Three risk analysts challenge it]
    R --> P[Portfolio manager decides]
```

## Run it on your computer

You need Python 3.12, [uv](https://docs.astral.sh/uv/), Node.js 22 and a free Gemini key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
# Terminal 1: backend on http://localhost:8000
cd backend
cp .env.example .env      # then put your key in GEMINI_API_KEY
uv sync
uv run python -m app.main

# Terminal 2: website on http://localhost:5173
cd frontend
npm install
npm run dev
```

Tests: `cd backend && uv run --with pytest pytest`

## Put it online

The live site uses two free hosts: the website on Vercel and the backend in a Hugging Face Space.

- **Website:** publishes by itself when `main` changes. `frontend/vercel.json` holds the backend's address.
- **Backend:** `hosting/pre-push` tests and publishes it before backend changes reach `main`. To switch that on in a clone, link it as `.git/hooks/pre-push` and set `HF_TOKEN`. To publish by hand, run `HF_TOKEN=... hosting/push-space.sh`, or start the Deploy backend workflow on GitHub. The Space sleeps after 48 hours without visitors, so the next visit is slow.

### One container (simplest)

The root `Dockerfile` builds the website and serves it from the backend, so there is one address and nothing to connect.

```bash
docker build -t trading-agent .
docker run -p 7860:7860 -e GEMINI_API_KEY=your_key -v trading-data:/app/data trading-agent
```

On a host such as Render, choose Docker, leave the root directory empty and set `GEMINI_API_KEY`. The app reads the host's `PORT`.

### Backend and website on separate hosts

- **Backend:** root directory `backend`, install `pip install -r requirements.txt`, start `python -m app.main`. Set `GEMINI_API_KEY`, and set `CORS_ORIGINS` to the website's address.
- **Website:** root directory `frontend`, build `npm run build`, output `dist`. Set `VITE_API_URL` to the backend's address.

### Good to know

- Chats, world events, daily limits and Battle players and battles live in SQLite files in `backend/data`. Without a persistent disk the site still works, but these start empty after each restart or deploy.
- Run one copy of the server. The cache and the live progress are kept in its memory.

## Settings

All in `backend/.env` or the host's environment. `backend/.env.example` lists every one.

| Setting | Default | What it does |
|---|---|---|
| `GEMINI_API_KEY` | required | Your Gemini key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Works on a free key |
| `VISITOR_DAILY_UNITS` | `40` | AI allowance per visitor per day |
| `SITE_DAILY_UNITS` | `400` | AI allowance for the whole site per day |
| `PROXY_HOPS` | `1` | Proxies in front of the app, used to tell visitors apart |
| `CLIENT_IP_HEADER` | empty | More exact than `PROXY_HOPS`; use `cf-connecting-ip` on Render |
| `CORS_ORIGINS` | localhost | Only for a website on another address |
| `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` | empty | Adds Reddit to sentiment reports |

A chat question costs 1 unit, a new report 3 and the full team 15. Reports are reused for 30 minutes at no cost. Requests from the same computer are not limited.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/search?q=` | Find a stock by name or symbol |
| GET | `/api/quote/{ticker}` | Price and key figures |
| GET | `/api/history/{ticker}` | Two years of daily prices |
| POST | `/api/analysis/{market,fundamentals,news,sentiment}` | One analyst's report |
| POST | `/api/chat` | Chat, streamed as server-sent events |
| GET | `/api/events` | World events |
| GET, POST | `/api/arena/…` | Battle: players, battles, leaderboard |
| GET | `/api/health` | Health check |

## Where things are

```
backend/app/symbols.py          names and symbols to Yahoo symbols
backend/app/usage.py            daily limits
backend/app/routes/             API
backend/app/tradingagents/      analysts, debate and chat
backend/app/events/             world events store
backend/app/arena/              Battle: rules, AI player, prices, ratings
frontend/src/components/terminal/  Battle: the trading screen and the AI's desk
frontend/src/pages/             Research and World events
frontend/src/components/        chart, chat, search, map
```

The workflows in `.github/workflows` belong to an older setup that wrote to Supabase. The site no longer reads from it.

Prices and company data come from Yahoo Finance, charts from TradingView, posts from StockTwits, and extra headlines from Google News.
