import asyncio
import datetime as dt
import os
from dataclasses import dataclass

import httpx

DATA_URL = "https://data.alpaca.markets"


@dataclass(frozen=True)
class Bar:
    ticker: str
    day: dt.date
    open: float
    high: float
    low: float
    close: float
    volume: int


class AlpacaClient:
    def __init__(self, key_id: str | None = None, secret: str | None = None, base_url: str = DATA_URL,
                 transport: httpx.AsyncBaseTransport | None = None, max_retries: int = 5):
        self.headers = {
            "APCA-API-KEY-ID": key_id or os.environ.get("APCA_API_KEY_ID", ""),
            "APCA-API-SECRET-KEY": secret or os.environ.get("APCA_API_SECRET_KEY", ""),
        }
        self.client = httpx.AsyncClient(base_url=base_url, headers=self.headers, timeout=30, transport=transport)
        self.max_retries = max_retries

    async def _get(self, path: str, params: dict) -> dict:
        delay = 0.5
        for attempt in range(self.max_retries):
            r = await self.client.get(path, params=params)
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == self.max_retries - 1:
                    r.raise_for_status()
                await asyncio.sleep(float(r.headers.get("retry-after", delay)))
                delay *= 2
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError("unreachable")

    async def daily_bars(self, tickers: list[str], start: dt.date, end: dt.date, feed: str = "iex") -> list[Bar]:
        params = {
            "symbols": ",".join(tickers),
            "timeframe": "1Day",
            "start": start.isoformat(),
            "end": end.isoformat(),
            "adjustment": "all",
            "feed": feed,
            "limit": 10000,
        }
        out: list[Bar] = []
        while True:
            data = await self._get("/v2/stocks/bars", params)
            for ticker, bars in (data.get("bars") or {}).items():
                for b in bars:
                    out.append(Bar(ticker, dt.date.fromisoformat(b["t"][:10]), b["o"], b["h"], b["l"], b["c"], int(b["v"])))
            token = data.get("next_page_token")
            if not token:
                return out
            params = {**params, "page_token": token}

    async def aclose(self):
        await self.client.aclose()
