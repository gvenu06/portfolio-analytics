import datetime as dt
import math
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from portfolio import analytics as an
from portfolio.cache import QueryCache


def _clean(x):
    if isinstance(x, (list, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(x) or math.isinf(x) else round(float(x), 6)
    return x


class PortfolioRequest(BaseModel):
    weights: dict[str, float] = Field(min_length=1)
    start: dt.date
    end: dt.date
    benchmark: str = "SPY"
    window: int = Field(63, ge=5, le=756)


def create_app(repo=None, cache: QueryCache | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.repo is None:
            from psycopg_pool import AsyncConnectionPool
            from redis.asyncio import Redis

            from portfolio.db import PriceRepository

            pool = AsyncConnectionPool(os.environ["DATABASE_URL"], min_size=2, max_size=10, open=False)
            await pool.open()
            app.state.repo = PriceRepository(pool)
            app.state.cache = QueryCache(Redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0")))
            yield
            await pool.close()
        else:
            yield

    app = FastAPI(title="portfolio-analytics", lifespan=lifespan)
    app.state.repo = repo
    app.state.cache = cache or QueryCache(None)

    async def load(tickers, start, end):
        if start >= end:
            raise HTTPException(422, "start must be before end")
        days, mat = await app.state.repo.closes(tickers, start, end)
        if len(days) < 3:
            raise HTTPException(404, "not enough price history for that range")
        return days, mat

    @app.get("/tickers")
    async def tickers() -> list[str]:
        return await app.state.repo.tickers()

    @app.get("/prices/{ticker}")
    async def prices(ticker: str, start: dt.date, end: dt.date) -> dict:
        async def compute():
            days, mat = await load([ticker], start, end)
            return {"ticker": ticker, "days": [d.isoformat() for d in days], "close": _clean(mat[:, 0])}

        return await app.state.cache.get_or_compute("prices", {"t": ticker, "s": start, "e": end}, compute)

    @app.get("/metrics/{ticker}")
    async def metrics(ticker: str, start: dt.date, end: dt.date, benchmark: str = "SPY",
                      window: int = Query(63, ge=5, le=756), risk_free: float = 0.0) -> dict:
        async def compute():
            days, mat = await load([ticker, benchmark], start, end)
            px, mkt = mat[:, 0], mat[:, 1]
            if len(px) <= window + 1:
                raise HTTPException(422, "window longer than history")
            r, mr = an.simple_returns(px), an.simple_returns(mkt)
            s = an.summarize(ticker, px, mkt, risk_free)
            return {
                "summary": _clean_dict(s.__dict__),
                "window": window,
                "days": [d.isoformat() for d in days[window:]],
                "rolling_beta": _clean(an.rolling_beta(r, mr, window)),
                "rolling_sharpe": _clean(an.rolling_sharpe(r, window, risk_free)),
                "rolling_volatility": _clean(an.rolling_volatility(r, window)),
                "rolling_max_drawdown": _clean(an.rolling_max_drawdown(px, window + 1)),
            }

        params = {"t": ticker, "s": start, "e": end, "b": benchmark, "w": window, "rf": risk_free}
        return await app.state.cache.get_or_compute("metrics", params, compute)

    @app.post("/portfolio/metrics")
    async def portfolio(req: PortfolioRequest) -> dict:
        async def compute():
            names = list(req.weights)
            days, mat = await load(names + [req.benchmark], req.start, req.end)
            w = np.array([req.weights[n] for n in names])
            if (w < 0).any() or w.sum() <= 0:
                raise HTTPException(422, "weights must be non-negative and sum above zero")
            r = an.portfolio_returns(mat[:, :-1], w)
            value = np.concatenate([[1.0], np.cumprod(1 + r)])
            mr = an.simple_returns(mat[:, -1])
            s = an.summarize("portfolio", value, mat[:, -1])
            return {
                "summary": _clean_dict(s.__dict__),
                "correlation": _clean(an.correlation_matrix(mat[:, :-1]).tolist()),
                "tickers": names,
                "rolling_beta": _clean(an.rolling_beta(r, mr, req.window)),
                "rolling_sharpe": _clean(an.rolling_sharpe(r, req.window)),
            }

        return await app.state.cache.get_or_compute("portfolio", req.model_dump(), compute)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "cache_hits": app.state.cache.hits, "cache_misses": app.state.cache.misses}

    return app


def _clean_dict(d: dict) -> dict:
    return {k: _clean(v) for k, v in d.items()}


app = create_app()
