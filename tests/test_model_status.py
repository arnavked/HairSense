"""Tests for model provenance and runtime status reporting in /health."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import app as app_module


class TestModelStatus(unittest.TestCase):
    def tearDown(self):
        app_module.get_model_status.cache_clear()

    def test_reports_committed_model_limitations(self):
        status = app_module.get_model_status()
        self.assertEqual(
            status["training_data_source"], "synthetic_feature_distributions"
        )
        self.assertEqual(status["real_photo_validation"], "not_evaluated")

    def test_missing_metadata_falls_back_to_unknown(self):
        with patch.object(app_module, "MODEL_META_PATH", "missing-meta.json"):
            app_module.get_model_status.cache_clear()
            status = app_module.get_model_status()

        self.assertEqual(
            status,
            {
                "training_data_source": "unknown",
                "real_photo_validation": "unknown",
            },
        )

    def test_health_reports_rate_limit_backend(self):
        response = TestClient(app_module.app).get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["rate_limit_backend"],
            app_module.rate_limiter.backend,
        )
        self.assertIn(response.json()["rate_limit_backend"], {"memory", "redis"})


if __name__ == "__main__":
    unittest.main()
