"""Battle: both sides trade the same hidden piece of history, bar by bar.

engine.py  the rules: fills, stops, max loss, target, who won (no I/O)
bot.py     the AI's brain. Random for now; replace `decide` to make it smart
market.py  picks a piece of price history and hides its dates
store.py   players, battles, ratings (one SQLite file)
routes.py  the API
"""
