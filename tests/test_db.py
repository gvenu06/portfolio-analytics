import datetime as dt
import os

import pytest

from portfolio.alpaca import Bar
from portfolio.db import month_starts, partition_ddl

DSN = os.environ.get("TEST_DATABASE_URL")


def test_month_starts_crosses_year():
    assert month_starts(dt.date(2024, 11, 15), dt.date(2025, 2, 1)) == [
        dt.date(2024, 11, 1), dt.date(2024, 12, 1), dt.date(2025, 1, 1), dt.date(2025, 2, 1)]


def test_partition_ddl():
    ddl = partition_ddl(dt.date(2024, 12, 1))
    assert "daily_prices_2024_12" in ddl and "'2025-01-01'" in ddl


@pytest.mark.skipif(not DSN, reason="set TEST_DATABASE_URL to run against Postgres")
@pytest.mark.asyncio
async def test_load_and_query_round_trip():
    import psycopg
    from psycopg_pool import AsyncConnectionPool

    from portfolio.db import PriceRepository, init_schema, load_bars

    with psycopg.connect(DSN) as conn:
        conn.execute("DROP TABLE IF EXISTS daily_prices CASCADE")
        conn.execute("DROP TABLE IF EXISTS tickers")
        conn.commit()
        init_schema(conn, dt.date(2024, 1, 1), dt.date(2024, 3, 31))
        bars = [Bar(t, dt.date(2024, 1, 1) + dt.timedelta(days=i), 1, 1, 1, 10 + i + (t == "B"), 100)
                for t in ("A", "B") for i in range(60)]
        assert load_bars(conn, bars) == 120
        assert load_bars(conn, bars[:5]) == 5
        parts = conn.execute(
            "SELECT count(*) FROM pg_inherits WHERE inhparent = 'daily_prices'::regclass").fetchone()[0]
        assert parts == 4

    pool = AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False)
    await pool.open()
    repo = PriceRepository(pool)
    assert await repo.tickers() == ["A", "B"]
    days, mat = await repo.closes(["A", "B"], dt.date(2024, 1, 10), dt.date(2024, 2, 10))
    await pool.close()
    assert len(days) == 32 and mat.shape == (32, 2)
    assert mat[0, 1] - mat[0, 0] == 1
