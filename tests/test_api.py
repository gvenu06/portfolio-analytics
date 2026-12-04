import datetime as dt

import fakeredis.aioredis
import httpx
import numpy as np
import pytest

from portfolio.alpaca import AlpacaClient
from portfolio.api import create_app
from portfolio.cache import QueryCache

pytestmark = pytest.mark.asyncio


class FakeRepo:
    def __init__(self, n=300):
        rng = np.random.default_rng(5)
        self.days = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(n)]
        mkt = rng.normal(0.0005, 0.01, n)
        self.data = {
            "SPY": 100 * np.exp(np.cumsum(mkt)),
            "AAA": 50 * np.exp(np.cumsum(1.2 * mkt + rng.normal(0, 0.005, n))),
            "BBB": 20 * np.exp(np.cumsum(0.6 * mkt + rng.normal(0, 0.01, n))),
        }
        self.calls = 0

    async def tickers(self):
        return sorted(self.data)

    async def closes(self, tickers, start, end):
        self.calls += 1
        idx = [i for i, d in enumerate(self.days) if start <= d <= end]
        if any(t not in self.data for t in tickers):
            return [], np.empty((0, len(tickers)))
        return [self.days[i] for i in idx], np.column_stack([self.data[t][idx] for t in tickers])


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://pa")


async def test_tickers_and_prices():
    async with client(create_app(FakeRepo())) as c:
        assert (await c.get("/tickers")).json() == ["AAA", "BBB", "SPY"]
        r = (await c.get("/prices/AAA", params={"start": "2024-01-01", "end": "2024-01-31"})).json()
        assert len(r["days"]) == 31 and len(r["close"]) == 31


async def test_metrics_shapes():
    async with client(create_app(FakeRepo())) as c:
        r = await c.get("/metrics/AAA", params={"start": "2024-01-01", "end": "2024-10-01", "window": 20})
        body = r.json()
        assert r.status_code == 200
        n = len(body["days"])
        assert n == len(body["rolling_beta"]) == len(body["rolling_sharpe"]) == len(body["rolling_max_drawdown"])
        assert 0.9 < body["summary"]["beta"] < 1.5


async def test_metrics_errors():
    async with client(create_app(FakeRepo())) as c:
        assert (await c.get("/metrics/ZZZ", params={"start": "2024-01-01", "end": "2024-06-01"})).status_code == 404
        assert (await c.get("/metrics/AAA", params={"start": "2024-06-01", "end": "2024-01-01"})).status_code == 422
        r = await c.get("/metrics/AAA", params={"start": "2024-01-01", "end": "2024-02-01", "window": 63})
        assert r.status_code == 422


async def test_portfolio_metrics():
    async with client(create_app(FakeRepo())) as c:
        body = {"weights": {"AAA": 0.6, "BBB": 0.4}, "start": "2024-01-01", "end": "2024-09-01", "window": 20}
        r = (await c.post("/portfolio/metrics", json=body)).json()
        assert r["tickers"] == ["AAA", "BBB"]
        assert len(r["correlation"]) == 2
        assert r["summary"]["beta"] > 0
        body["weights"] = {"AAA": -1, "BBB": 0}
        assert (await c.post("/portfolio/metrics", json=body)).status_code == 422


async def test_redis_cache_skips_repository():
    repo = FakeRepo()
    cache = QueryCache(fakeredis.aioredis.FakeRedis())
    async with client(create_app(repo, cache)) as c:
        params = {"start": "2024-01-01", "end": "2024-10-01", "window": 20}
        a = (await c.get("/metrics/AAA", params=params)).json()
        b = (await c.get("/metrics/AAA", params=params)).json()
        assert a == b
        assert repo.calls == 1
        assert (await c.get("/health")).json()["cache_hits"] == 1
    assert await cache.invalidate() == 1


async def test_alpaca_pagination_and_retry():
    pages = iter([
        httpx.Response(429, headers={"retry-after": "0"}),
        httpx.Response(200, json={"bars": {"AAPL": [{"t": "2024-01-02T05:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 10}]},
                                  "next_page_token": "abc"}),
        httpx.Response(200, json={"bars": {"MSFT": [{"t": "2024-01-02T05:00:00Z", "o": 3, "h": 4, "l": 2, "c": 3.5, "v": 20}]},
                                  "next_page_token": None}),
    ])
    seen = []

    def handler(req):
        seen.append(dict(req.url.params))
        return next(pages)

    c = AlpacaClient("k", "s", transport=httpx.MockTransport(handler))
    bars = await c.daily_bars(["AAPL", "MSFT"], dt.date(2024, 1, 1), dt.date(2024, 1, 5))
    await c.aclose()
    assert [b.ticker for b in bars] == ["AAPL", "MSFT"]
    assert bars[1].close == 3.5
    assert seen[-1]["page_token"] == "abc"
    assert seen[0]["adjustment"] == "all"
