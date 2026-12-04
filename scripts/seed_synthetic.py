import argparse
import datetime as dt
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import psycopg

from portfolio.alpaca import Bar
from portfolio.db import init_schema, load_bars


def business_days(start: dt.date, end: dt.date) -> list[dt.date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def generate(n_tickers: int, days: list[dt.date], seed: int = 7):
    rng = np.random.default_rng(seed)
    T = len(days)
    market = rng.normal(0.0004, 0.011, T)
    names = ["SPY"] + [f"T{i:04d}" for i in range(n_tickers - 1)]
    for j, name in enumerate(names):
        if j == 0:
            r = market
        else:
            beta = rng.uniform(0.4, 1.8)
            r = beta * market + rng.normal(0.0001, rng.uniform(0.008, 0.025), T)
        close = 100 * np.exp(np.cumsum(r))
        spread = np.abs(rng.normal(0, 0.006, T))
        for k, d in enumerate(days):
            c = float(close[k])
            yield Bar(name, d, c * (1 - spread[k] / 2), c * (1 + spread[k]), c * (1 - spread[k]), c,
                      int(rng.integers(1e5, 5e6)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", type=int, default=500)
    ap.add_argument("--years", type=int, default=6)
    args = ap.parse_args()
    end = dt.date(2026, 11, 30)
    start = dt.date(end.year - args.years, end.month, 1)
    days = business_days(start, end)
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        init_schema(conn, start, end)
        n = load_bars(conn, generate(args.tickers, days))
        conn.execute("ANALYZE daily_prices")
    print(f"seeded {n} rows for {args.tickers} tickers over {len(days)} days")


if __name__ == "__main__":
    main()
