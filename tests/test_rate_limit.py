"""Tests for rate-limiter client identification and configuration (BE-006)."""

import os
import unittest
from unittest.mock import patch

from starlette.requests import Request

from api import app as app_module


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
            self.assertEqual(
                app_module._env_positive_int("HAIRSENSE_RATE_LIMIT_MAX", 30), 30
            )

    def test_non_positive_value_uses_default(self):
        with patch.dict(os.environ, {"HAIRSENSE_RATE_LIMIT_WINDOW": "0"}):
            self.assertEqual(
                app_module._env_positive_int("HAIRSENSE_RATE_LIMIT_WINDOW", 60), 60
            )

    def test_valid_value_is_used(self):
        with patch.dict(os.environ, {"HAIRSENSE_RATE_LIMIT_MAX": "12"}):
            self.assertEqual(
                app_module._env_positive_int("HAIRSENSE_RATE_LIMIT_MAX", 30), 12
            )


if __name__ == "__main__":
    unittest.main()
