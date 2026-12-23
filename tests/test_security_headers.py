"""Security and cache header tests for the FastAPI app."""

import base64
import hashlib
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import app as app_module
from api.rate_limit import InMemoryRateLimiter


class TestSecurityHeaders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app_module.app)

    def test_landing_page_files_are_served_and_others_are_not(self):
        for path in ("/", "/app", "/app.html", "/privacy.html", "/page.css",
                     "/favicon.svg", "/assets/system.css"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)
        for path in ("/app.js.map", "/.gitignore", "/README.md"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)

    def test_csp_allows_each_inline_landing_script_by_hash(self):
        html = (Path(app_module.FRONTEND_DIR) / "index.html").read_text(encoding="utf-8")
        policy = self.client.get("/").headers["Content-Security-Policy"]
        inline = re.findall(r"<script>(.*?)</script>", html, re.S)
        self.assertTrue(inline)
        for body in inline:
            digest = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
            self.assertIn(f"'sha256-{digest}'", policy)
            nginx = Path(app_module.FRONTEND_DIR).parent / "deploy" / "nginx.conf"
            self.assertIn(f"'sha256-{digest}'", nginx.read_text(encoding="utf-8"))

    def test_camera_is_allowed_for_this_origin_only(self):
        policy = self.client.get("/app").headers["Permissions-Policy"]
        self.assertIn("camera=(self)", policy)
        self.assertIn("microphone=()", policy)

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

    def test_transport_and_content_security_headers_are_set(self):
        for path in ("/", "/health", "/static/app.js"):
            with self.subTest(path=path):
                resp = self.client.get(path)
                self.assertEqual(
                    resp.headers["Strict-Transport-Security"],
                    "max-age=31536000; includeSubDomains",
                )
                self.assertIn("frame-ancestors 'none'", resp.headers["Content-Security-Policy"])
                self.assertIn("script-src 'self'", resp.headers["Content-Security-Policy"])

    def test_api_docs_allow_their_cdn_assets(self):
        resp = self.client.get("/docs")
        self.assertEqual(resp.status_code, 200)
        policy = resp.headers["Content-Security-Policy"]
        self.assertIn("https://cdn.jsdelivr.net", policy)
        self.assertNotIn("https://cdn.jsdelivr.net", self.client.get("/").headers["Content-Security-Policy"])

    def test_forwarded_http_requests_redirect_to_https_when_enabled(self):
        with patch.object(app_module, "FORCE_HTTPS", True):
            resp = self.client.get(
                "/", headers={"X-Forwarded-Proto": "http"}, follow_redirects=False
            )
        self.assertEqual(resp.status_code, 308)
        self.assertTrue(resp.headers["Location"].startswith("https://"))
        self.assertEqual(resp.headers["Strict-Transport-Security"], "max-age=31536000; includeSubDomains")

    def test_health_check_is_not_redirected(self):
        # Internal health probes must keep returning 200 even if the proxy
        # reports a plain-HTTP connection.
        with patch.object(app_module, "FORCE_HTTPS", True):
            resp = self.client.get(
                "/health", headers={"X-Forwarded-Proto": "http"}, follow_redirects=False
            )
        self.assertEqual(resp.status_code, 200)

    def test_forwarded_https_and_internal_requests_are_not_redirected(self):
        with patch.object(app_module, "FORCE_HTTPS", True):
            https_resp = self.client.get(
                "/health", headers={"X-Forwarded-Proto": "https"}, follow_redirects=False
            )
            internal_resp = self.client.get("/health", follow_redirects=False)
        self.assertEqual(https_resp.status_code, 200)
        self.assertEqual(internal_resp.status_code, 200)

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
