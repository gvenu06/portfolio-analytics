import datetime as dt
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import psycopg
from psycopg_pool import AsyncConnectionPool

from portfolio.alpaca import Bar

SCHEMA = (Path(__file__).resolve().parents[1] / "sql" / "schema.sql").read_text()


def month_starts(start: dt.date, end: dt.date) -> list[dt.date]:
    cur = dt.date(start.year, start.month, 1)
    out = []
    while cur <= end:
        out.append(cur)
        cur = dt.date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
    return out


def partition_ddl(month: dt.date) -> str:
    nxt = dt.date(month.year + (month.month == 12), month.month % 12 + 1, 1)
    name = f"daily_prices_{month:%Y_%m}"
    return (
        f"CREATE TABLE IF NOT EXISTS {name} PARTITION OF daily_prices "
        f"FOR VALUES FROM ('{month}') TO ('{nxt}')"
    )


def init_schema(conn: psycopg.Connection, start: dt.date, end: dt.date) -> None:
    with conn.cursor() as cur:
        cur.execute(SCHEMA)
        for m in month_starts(start, end):
            cur.execute(partition_ddl(m))
    conn.commit()


def load_bars(conn: psycopg.Connection, bars: Iterable[Bar]) -> int:
    n = 0
    with conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE staging (LIKE daily_prices) ON COMMIT DROP")
        with cur.copy("COPY staging (ticker, day, open, high, low, close, volume) FROM STDIN") as cp:
            for b in bars:
                cp.write_row((b.ticker, b.day, b.open, b.high, b.low, b.close, b.volume))
                n += 1
        cur.execute(
            "INSERT INTO daily_prices SELECT * FROM staging "
            "ON CONFLICT (ticker, day) DO UPDATE SET open=EXCLUDED.open, high=EXCLUDED.high, "
            "low=EXCLUDED.low, close=EXCLUDED.close, volume=EXCLUDED.volume"
        )
        cur.execute(
            "INSERT INTO tickers SELECT ticker, min(day), max(day) FROM staging GROUP BY ticker "
            "ON CONFLICT (ticker) DO UPDATE SET first_day=LEAST(tickers.first_day, EXCLUDED.first_day), "
            "last_day=GREATEST(tickers.last_day, EXCLUDED.last_day)"
        )
    conn.commit()
    return n


class PriceRepository:
    def __init__(self, pool: AsyncConnectionPool, table: str = "daily_prices"):
        self.pool = pool
        self.table = table

    async def tickers(self) -> list[str]:
        async with self.pool.connection() as conn:
            rows = await (await conn.execute("SELECT ticker FROM tickers ORDER BY ticker")).fetchall()
        return [r[0] for r in rows]

    async def closes(self, tickers: Sequence[str], start: dt.date, end: dt.date) -> tuple[list[dt.date], np.ndarray]:
        sql = (
            f"SELECT day, ticker, close FROM {self.table} "
            "WHERE ticker = ANY(%s) AND day BETWEEN %s AND %s ORDER BY day"
        )
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(sql, (list(tickers), start, end))).fetchall()
        col = {t: i for i, t in enumerate(tickers)}
        days: list[dt.date] = []
        index: dict[dt.date, int] = {}
        for d, _, _ in rows:
            if d not in index:
                index[d] = len(days)
                days.append(d)
        mat = np.full((len(days), len(tickers)), np.nan)
        for d, t, c in rows:
            mat[index[d], col[t]] = c
        keep = ~np.isnan(mat).any(axis=1)
        return [d for d, k in zip(days, keep) if k], mat[keep]
