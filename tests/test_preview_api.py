"""The haircut preview endpoint, with the Google call faked."""

import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from api import app as app_module
from api.rate_limit import InMemoryRateLimiter


def photo():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "gray").save(buffer, "JPEG")
    return {"file": ("me.jpg", buffer.getvalue(), "image/jpeg")}


class TestPreviewApi(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app_module.app)
        app_module.rate_limiter.reset()
        patches = [
            patch.object(app_module, "preview_limiter", InMemoryRateLimiter(1, 3600)),
            patch.object(app_module.tryon, "api_key", return_value="k"),
            patch.object(app_module.tryon, "request_preview", return_value=b"\x89PNGnew"),
        ]
        self.mocks = [p.start() for p in patches]
        self.addCleanup(patch.stopall)

    def ask(self, consent="true", style="textured-quiff"):
        data = {"style_id": style, "consent": consent}
        return self.client.post("/api/preview", files=photo(), data=data)

    def test_returns_the_image(self):
        resp = self.ask()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "image/png")
        self.assertEqual(resp.headers["cache-control"], "no-store")

    def test_nothing_is_sent_without_consent_key_or_a_real_cut(self):
        self.assertEqual(self.ask(consent="false").status_code, 400)
        self.assertEqual(self.ask(style="nope").status_code, 404)
        self.mocks[1].return_value = None
        self.assertEqual(self.ask().status_code, 503)
        self.mocks[2].assert_not_called()

    def test_daily_cap_stops_further_paid_calls(self):
        self.assertEqual(self.ask().status_code, 200)
        self.assertEqual(self.ask().status_code, 429)
        self.assertEqual(self.mocks[2].call_count, 1)

    def test_upstream_failure_is_a_502(self):
        self.mocks[2].side_effect = RuntimeError("boom")
        self.assertEqual(self.ask().status_code, 502)


if __name__ == "__main__":
    unittest.main()
