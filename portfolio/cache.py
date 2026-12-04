import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import Any

from redis.asyncio import Redis


class QueryCache:
    def __init__(self, redis: Redis | None, ttl_seconds: int = 300, prefix: str = "pa:"):
        self.redis = redis
        self.ttl = ttl_seconds
        self.prefix = prefix
        self.hits = 0
        self.misses = 0

    def key(self, name: str, params: dict) -> str:
        blob = json.dumps(params, sort_keys=True, default=str)
        return self.prefix + name + ":" + hashlib.sha1(blob.encode()).hexdigest()

    async def get_or_compute(self, name: str, params: dict, compute: Callable[[], Awaitable[Any]]) -> Any:
        if self.redis is None:
            return await compute()
        k = self.key(name, params)
        raw = await self.redis.get(k)
        if raw is not None:
            self.hits += 1
            return json.loads(raw)
        self.misses += 1
        value = await compute()
        await self.redis.set(k, json.dumps(value, default=str), ex=self.ttl)
        return value

    async def invalidate(self) -> int:
        if self.redis is None:
            return 0
        n = 0
        async for k in self.redis.scan_iter(match=self.prefix + "*"):
            await self.redis.delete(k)
            n += 1
        return n
