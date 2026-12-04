import argparse
import asyncio
import datetime as dt
import os
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import psycopg
from psycopg_pool import AsyncConnectionPool
from redis.asyncio import Redis

from portfolio.api import create_app
from portfolio.cache import QueryCache
from portfolio.db import PriceRepository


def build_flat_copy(dsn: str):
    with psycopg.connect(dsn) as conn:
        conn.execute("DROP TABLE IF EXISTS daily_prices_flat")
        conn.execute("CREATE TABLE daily_prices_flat AS SELECT * FROM daily_prices")
        conn.execute("ANALYZE daily_prices_flat")
        conn.commit()


def workload(n: int, tickers: list[str], seed: int = 3):
    rng = random.Random(seed)
    windows = [(dt.date(2021, 1, 4), dt.date(2025, 12, 31)), (dt.date(2024, 1, 2), dt.date(2024, 12, 31)),
               (dt.date(2025, 6, 2), dt.date(2026, 5, 29)), (dt.date(2022, 3, 1), dt.date(2023, 3, 1))]
    hot = rng.sample(tickers, 25)
    return [(rng.choice(hot), *rng.choice(windows)) for _ in range(n)]


async def run_case(name: str, dsn: str, table: str, redis_url: str | None, queries) -> dict:
    pool = AsyncConnectionPool(dsn, min_size=4, max_size=4, open=False)
    await pool.open()
    redis = Redis.from_url(redis_url) if redis_url else None
    cache = QueryCache(redis, prefix=f"bench:{name}:")
    await cache.invalidate()
    app = create_app(repo=PriceRepository(pool, table=table), cache=cache)
    lat = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://pa") as c:
        for t, s, e in queries:
            t0 = time.perf_counter()
            r = await c.get(f"/metrics/{t}", params={"start": s.isoformat(), "end": e.isoformat(), "window": 63})
            r.raise_for_status()
            lat.append((time.perf_counter() - t0) * 1000)
    await pool.close()
    if redis:
        await cache.invalidate()
        await redis.aclose()
    lat.sort()
    return {"case": name, "mean_ms": statistics.fmean(lat), "p50_ms": lat[len(lat) // 2],
            "p95_ms": lat[int(len(lat) * 0.95)], "cache_hits": cache.hits, "cache_misses": cache.misses}


async def main_async(args):
    with psycopg.connect(args.dsn) as conn:
        tickers = [r[0] for r in conn.execute("SELECT ticker FROM tickers WHERE ticker <> 'SPY'").fetchall()]
    queries = workload(args.queries, tickers)
    cases = [
        ("flat table, no index", "daily_prices_flat", None),
        ("monthly partitions + (ticker, day) index", "daily_prices", None),
        ("partitions + index + redis", "daily_prices", args.redis),
    ]
    results = [await run_case(n, args.dsn, t, r, queries) for n, t, r in cases]
    base = results[0]["mean_ms"]
    for r in results:
        print(f"{r['case']:45s} mean {r['mean_ms']:7.2f}ms  p50 {r['p50_ms']:7.2f}ms  p95 {r['p95_ms']:7.2f}ms  "
              f"({(1 - r['mean_ms'] / base) * 100:5.1f}% faster)  hits={r['cache_hits']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=os.environ.get("DATABASE_URL"))
    ap.add_argument("--redis", default=os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    ap.add_argument("--queries", type=int, default=400)
    args = ap.parse_args()
    build_flat_copy(args.dsn)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
