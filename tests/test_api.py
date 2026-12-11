"""
Integration and unit tests for Backend API (BE-001 to BE-008).
"""

import os
import unittest
import cv2
import numpy as np
from fastapi.testclient import TestClient

from api.app import app


class TestBackendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.sample_image_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "sample_images",
            "indian_male.jpg",
        )

    def test_health_check(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "ok")

    def test_list_styles(self):
        resp = self.client.get("/api/styles")
        self.assertEqual(resp.status_code, 200)
        styles = resp.json()
        self.assertGreaterEqual(len(styles), 30)

    def test_be001_and_be002_analyze_photo_success(self):
        with open(self.sample_image_path, "rb") as f:
            file_bytes = f.read()

        resp = self.client.post(
            "/api/analyze-photo",
            files={"file": ("photo.jpg", file_bytes, "image/jpeg")},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["passed"])
        self.assertIsNone(data["primary_error"])
        self.assertIn(
            data["face_shape"],
            {"oval", "round", "square", "oblong", "heart", "diamond"},
        )
        self.assertGreaterEqual(data["confidence"], 0.0)
        self.assertLessEqual(data["confidence"], 1.0)
        self.assertEqual(
            set(data["probabilities"]),
            {"oval", "round", "square", "oblong", "heart", "diamond"},
        )
        self.assertAlmostEqual(sum(data["probabilities"].values()), 1.0, places=3)
        self.assertEqual(
            max(data["probabilities"], key=data["probabilities"].get),
            data["face_shape"],
        )

    def test_be001_reject_invalid_mimetype(self):
        resp = self.client.post(
            "/api/analyze-photo",
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Unsupported file format", resp.json()["detail"])

    def test_be002_analyze_photo_quality_failure(self):
        img = cv2.imread(self.sample_image_path)
        blurred = cv2.GaussianBlur(img, (51, 51), 30)
        _, enc = cv2.imencode(".jpg", blurred)

        resp = self.client.post(
            "/api/analyze-photo",
            files={"file": ("blurred.jpg", enc.tobytes(), "image/jpeg")},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertFalse(data["passed"])
        self.assertIsNotNone(data["primary_error"])
        self.assertIn("blurry", data["primary_error"].lower())

    def test_be003_recommend_endpoint(self):
        payload = {
            "face_shape": "oval",
            "confidence": 0.91,
            "probabilities": {"oval": 0.91, "round": 0.05, "square": 0.04},
            "hair_texture": "wavy",
            "maintenance_preference": "low",
            "top_n": 5,
        }
        resp = self.client.post("/api/recommend", json=payload)
        self.assertEqual(resp.status_code, 200)
        recs = resp.json()
        self.assertEqual(len(recs), 5)
        self.assertEqual(recs[0]["rank"], 1)
        self.assertIn("French Crop", [r["style_name"] for r in recs])
        self.assertIn("barber_sheet", recs[0])

    def test_be004_explain_endpoint(self):
        payload = {
            "style_id": "french-crop",
            "face_shape": "oval",
            "hair_texture": "wavy",
            "maintenance_preference": "low",
            "compatibility_percentage": 96,
        }
        resp = self.client.post("/api/explain", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("French Crop", data["headline"])
        self.assertIn("oval", data["why_it_works"].lower())

    def test_be005_barber_sheet_endpoint(self):
        resp = self.client.get("/api/barber-sheet/french-crop")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["style_id"], "french-crop")
        self.assertIn("#1 to #2", data["sides_and_back"])
        self.assertIn("BARBER INSTRUCTION SHEET", data["summary_text"])

    def test_be005_barber_sheet_not_found(self):
        resp = self.client.get("/api/barber-sheet/unknown-style-xyz")
        self.assertEqual(resp.status_code, 404)

    def test_frontend_root_served(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("HairSense", resp.text)
        self.assertIn("text/html", resp.headers.get("content-type", ""))


if __name__ == "__main__":
    unittest.main()
