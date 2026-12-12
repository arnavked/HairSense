"""Tests for rate limiting backends and client identification (BE-006)."""

import os
import time
import unittest
from unittest.mock import patch

from starlette.requests import Request

from api import app as app_module
from api.rate_limit import (
    InMemoryRateLimiter,
    RedisRateLimiter,
    build_rate_limiter_from_env,
    env_positive_int,
)


def make_request(headers=None, client=("127.0.0.1", 50000)):
    raw_headers = [
        (key.lower().encode("latin-1"), value.encode("latin-1"))
        for key, value in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/styles",
        "headers": raw_headers,
        "client": client,
    }
    return Request(scope)


class TestClientKey(unittest.TestCase):
    def test_uses_client_host_when_proxy_trust_disabled(self):
        with patch.object(app_module, "TRUST_PROXY_HEADERS", False):
            request = make_request(
                {"X-Real-IP": "203.0.113.9", "X-Forwarded-For": "198.51.100.7"}
            )
            self.assertEqual(app_module._client_key(request), "127.0.0.1")

    def test_prefers_x_real_ip_when_proxy_is_trusted(self):
        with patch.object(app_module, "TRUST_PROXY_HEADERS", True):
            request = make_request(
                {"X-Real-IP": "203.0.113.9", "X-Forwarded-For": "198.51.100.7"}
            )
            self.assertEqual(app_module._client_key(request), "203.0.113.9")

    def test_ignores_client_supplied_first_forwarded_hop(self):
        # A client can prepend X-Forwarded-For; the trusted proxy appends the
        # address it actually saw, so only the last hop is trustworthy.
        with patch.object(app_module, "TRUST_PROXY_HEADERS", True):
            request = make_request({"X-Forwarded-For": "1.2.3.4, 203.0.113.9"})
            self.assertEqual(app_module._client_key(request), "203.0.113.9")

    def test_falls_back_to_client_host_without_proxy_headers(self):
        with patch.object(app_module, "TRUST_PROXY_HEADERS", True):
            self.assertEqual(app_module._client_key(make_request()), "127.0.0.1")


class TestRateLimitConfig(unittest.TestCase):
    def test_invalid_value_uses_default(self):
        with patch.dict(os.environ, {"HAIRSENSE_RATE_LIMIT_MAX": "not-a-number"}):
            self.assertEqual(env_positive_int("HAIRSENSE_RATE_LIMIT_MAX", 30), 30)

    def test_non_positive_value_uses_default(self):
        with patch.dict(os.environ, {"HAIRSENSE_RATE_LIMIT_WINDOW": "0"}):
            self.assertEqual(env_positive_int("HAIRSENSE_RATE_LIMIT_WINDOW", 60), 60)

    def test_valid_value_is_used(self):
        with patch.dict(os.environ, {"HAIRSENSE_RATE_LIMIT_MAX": "12"}):
            self.assertEqual(env_positive_int("HAIRSENSE_RATE_LIMIT_MAX", 30), 12)

    def test_missing_redis_url_uses_memory_backend(self):
        with patch.dict(os.environ, {"HAIRSENSE_REDIS_URL": ""}):
            limiter = build_rate_limiter_from_env()
        self.assertIsInstance(limiter, InMemoryRateLimiter)

    def test_unreachable_redis_falls_back_to_memory(self):
        with patch.dict(
            os.environ,
            {"HAIRSENSE_REDIS_URL": "redis://127.0.0.1:1/0"},
        ):
            limiter = build_rate_limiter_from_env()
        self.assertIsInstance(limiter, InMemoryRateLimiter)


class TestInMemoryRateLimiter(unittest.TestCase):
    def test_allows_up_to_limit_then_blocks(self):
        limiter = InMemoryRateLimiter(max_requests=2, window_seconds=60)

        self.assertTrue(limiter.check("client").allowed)
        self.assertTrue(limiter.check("client").allowed)

        decision = limiter.check("client")
        self.assertFalse(decision.allowed)
        self.assertGreaterEqual(decision.retry_after, 1)
        self.assertLessEqual(decision.retry_after, 60)

    def test_clients_have_independent_buckets(self):
        limiter = InMemoryRateLimiter(max_requests=1, window_seconds=60)
        self.assertTrue(limiter.check("a").allowed)
        self.assertFalse(limiter.check("a").allowed)
        self.assertTrue(limiter.check("b").allowed)

    def test_expired_entries_are_released(self):
        limiter = InMemoryRateLimiter(max_requests=1, window_seconds=0.05)
        self.assertTrue(limiter.check("client").allowed)
        self.assertFalse(limiter.check("client").allowed)
        time.sleep(0.06)
        self.assertTrue(limiter.check("client").allowed)

    def test_reset_clears_history(self):
        limiter = InMemoryRateLimiter(max_requests=1, window_seconds=60)
        limiter.check("client")
        limiter.reset()
        self.assertTrue(limiter.check("client").allowed)


class TestRedisRateLimiter(unittest.TestCase):
    def setUp(self):
        try:
            import fakeredis
        except ImportError:  # pragma: no cover - dev dependency only
            self.skipTest("fakeredis is not installed")
        self.client = fakeredis.FakeRedis(decode_responses=True)
        self.limiter = RedisRateLimiter(
            self.client, max_requests=2, window_seconds=60
        )

    def tearDown(self):
        self.client.flushall()

    def test_shared_counter_blocks_across_limit(self):
        self.assertTrue(self.limiter.check("client").allowed)
        self.assertTrue(self.limiter.check("client").allowed)

        decision = self.limiter.check("client")
        self.assertFalse(decision.allowed)
        self.assertGreaterEqual(decision.retry_after, 1)

    def test_redis_limiter_falls_back_when_script_fails(self):
        fallback = InMemoryRateLimiter(max_requests=1, window_seconds=60)

        def broken_script(**_kwargs):
            raise RuntimeError("redis down")

        self.limiter._script = broken_script
        self.limiter.fallback = fallback

        self.assertTrue(self.limiter.check("client").allowed)
        self.assertFalse(self.limiter.check("client").allowed)

    def test_reset_removes_keys(self):
        self.limiter.check("client")
        self.limiter.reset()
        self.assertEqual(list(self.client.scan_iter(match="hairsense:ratelimit:*")), [])
        self.assertTrue(self.limiter.check("client").allowed)


if __name__ == "__main__":
    unittest.main()
