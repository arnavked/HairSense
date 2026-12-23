"""Rate limiter backends (BE-006).

The default is a per-process in-memory sliding window. Set
``HAIRSENSE_REDIS_URL`` to share limits across uvicorn workers and replicas; the
Redis backend stores one sorted set per client and uses an atomic Lua script so
concurrent workers cannot over-admit requests.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger("hairsense.rate_limit")

DEFAULT_MAX_REQUESTS = 30
DEFAULT_WINDOW_SECONDS = 60

_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)
if count >= limit then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  local retry = window
  if oldest[2] then
    retry = math.max(1, math.ceil(window - (now - tonumber(oldest[2]))))
  end
  return {0, retry}
end

redis.call('ZADD', key, now, member)
redis.call('EXPIRE', key, window + 1)
return {1, 0}
"""


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    retry_after: int = 0


class InMemoryRateLimiter:
    """Per-process sliding-window limiter."""

    backend = "memory"

    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._history: dict[str, list[float]] = defaultdict(list)

    def check(self, key: str) -> RateLimitDecision:
        now = time.time()
        timestamps = [
            timestamp
            for timestamp in self._history[key]
            if now - timestamp < self.window_seconds
        ]

        if len(timestamps) >= self.max_requests:
            retry_after = max(
                1,
                int(self.window_seconds - (now - timestamps[0])),
            )
            self._history[key] = timestamps
            return RateLimitDecision(False, retry_after)

        timestamps.append(now)
        self._history[key] = timestamps
        if len(self._history) > 1000:
            self._prune(now)
        return RateLimitDecision(True)

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        stale_keys = [
            key
            for key, timestamps in self._history.items()
            if not timestamps or timestamps[-1] < cutoff
        ]
        for key in stale_keys:
            self._history.pop(key, None)

    def reset(self) -> None:
        self._history.clear()


class RedisRateLimiter:
    """Shared sliding-window limiter backed by Redis sorted sets."""

    backend = "redis"

    def __init__(
        self,
        client: Any,
        max_requests: int,
        window_seconds: int,
        prefix: str = "hairsense:ratelimit",
        fallback: Optional[InMemoryRateLimiter] = None,
    ):
        self.client = client
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.prefix = prefix
        self.fallback = fallback
        self._script = client.register_script(_SLIDING_WINDOW_LUA)

    def check(self, key: str) -> RateLimitDecision:
        now = time.time()
        member = f"{now}:{uuid.uuid4().hex}"
        try:
            allowed, retry_after = self._script(
                keys=[f"{self.prefix}:{key}"],
                args=[now, self.window_seconds, self.max_requests, member],
            )
            return RateLimitDecision(bool(int(allowed)), int(retry_after))
        except Exception as exc:  # pragma: no cover - depends on Redis failure
            logger.warning(
                "Redis rate limiter unavailable (%s); using in-process fallback",
                type(exc).__name__,
            )
            if self.fallback is not None:
                return self.fallback.check(key)
            return RateLimitDecision(True)

    def reset(self) -> None:
        """Delete this limiter's keys. Intended for tests, not runtime use."""
        keys = list(self.client.scan_iter(match=f"{self.prefix}:*"))
        if keys:
            self.client.delete(*keys)


def env_positive_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def build_rate_limiter_from_env() -> InMemoryRateLimiter | RedisRateLimiter:
    max_requests = env_positive_int(
        "HAIRSENSE_RATE_LIMIT_MAX", DEFAULT_MAX_REQUESTS
    )
    window_seconds = env_positive_int(
        "HAIRSENSE_RATE_LIMIT_WINDOW", DEFAULT_WINDOW_SECONDS
    )
    return build_rate_limiter(max_requests, window_seconds)


def build_rate_limiter(
    max_requests: int, window_seconds: int
) -> InMemoryRateLimiter | RedisRateLimiter:
    """Redis-backed when HAIRSENSE_REDIS_URL works, otherwise in this process."""
    fallback = InMemoryRateLimiter(max_requests, window_seconds)

    redis_url = os.getenv("HAIRSENSE_REDIS_URL", "").strip()
    if not redis_url:
        return fallback

    try:
        import redis
    except ImportError:
        logger.warning(
            "HAIRSENSE_REDIS_URL is set but the 'redis' package is not installed; "
            "using per-process rate limiting"
        )
        return fallback

    try:
        client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_timeout=2,
            socket_connect_timeout=2,
        )
        client.ping()
    except Exception as exc:
        logger.warning(
            "Redis is unreachable (%s); using per-process rate limiting",
            type(exc).__name__,
        )
        return fallback

    logger.info("Using Redis-backed rate limiting")
    return RedisRateLimiter(
        client,
        max_requests,
        window_seconds,
        fallback=fallback,
    )
