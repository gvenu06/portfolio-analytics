import argparse
import asyncio
import datetime as dt
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psycopg

from portfolio.alpaca import AlpacaClient
from portfolio.db import init_schema, load_bars


async def fetch(tickers: list[str], start: dt.date, end: dt.date, batch: int):
    client = AlpacaClient()
    try:
        bars = []
        for i in range(0, len(tickers), batch):
            chunk = tickers[i : i + batch]
            got = await client.daily_bars(chunk, start, end)
            print(f"{','.join(chunk)}: {len(got)} bars")
            bars.extend(got)
        return bars
    finally:
        await client.aclose()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--batch", type=int, default=20)
    args = ap.parse_args()
    end = dt.date.today()
    start = end - dt.timedelta(days=365 * args.years + 2)
    bars = asyncio.run(fetch([t.upper() for t in args.tickers], start, end, args.batch))
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        init_schema(conn, start, end)
        print(f"loaded {load_bars(conn, bars)} rows")


if __name__ == "__main__":
    main()
