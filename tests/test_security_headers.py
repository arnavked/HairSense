"""Security and cache header tests for the FastAPI app."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import app as app_module
from api.rate_limit import InMemoryRateLimiter


class TestSecurityHeaders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app_module.app)

    def test_api_responses_disable_caching(self):
        for path in ("/health", "/api/styles"):
            with self.subTest(path=path):
                resp = self.client.get(path)
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers["Cache-Control"], "no-store")

    def test_static_assets_are_cacheable(self):
        resp = self.client.get("/static/app.js")
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.headers["Cache-Control"].startswith("public"))

    def test_frontend_and_api_have_baseline_security_headers(self):
        for path in ("/", "/health"):
            with self.subTest(path=path):
                resp = self.client.get(path)
                self.assertEqual(resp.headers["X-Content-Type-Options"], "nosniff")
                self.assertEqual(resp.headers["X-Frame-Options"], "DENY")
                self.assertEqual(
                    resp.headers["Referrer-Policy"], "strict-origin-when-cross-origin"
                )

    def test_rate_limited_response_keeps_headers(self):
        limiter = InMemoryRateLimiter(max_requests=1, window_seconds=60)
        with patch.object(app_module, "rate_limiter", limiter):
            first = self.client.get("/api/styles")
            second = self.client.get("/api/styles")

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 429)
        self.assertIn("Retry-After", second.headers)
        self.assertEqual(second.headers["Cache-Control"], "no-store")
        self.assertEqual(second.headers["X-Content-Type-Options"], "nosniff")


if __name__ == "__main__":
    unittest.main()
