"""
Integration and unit tests for Backend API (BE-001 to BE-008).
"""

import os
import unittest
import cv2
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
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn(body["explanation_mode"], {"llm", "template"})
        self.assertIn("training_data_source", body["model"])
        self.assertIn("real_photo_validation", body["model"])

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

        # The page draws these on the photo, so they must match the measurements.
        face_map = data["face_map"]
        self.assertEqual(len(face_map["outline"]), 36)
        self.assertEqual(
            set(face_map["lines"]), {"length", "forehead", "cheekbones", "jaw"}
        )
        height, width = cv2.imread(self.sample_image_path).shape[:2]

        def pixels(name):
            (x1, y1), (x2, y2) = face_map["lines"][name]
            return (((x1 - x2) * width) ** 2 + ((y1 - y2) * height) ** 2) ** 0.5

        self.assertAlmostEqual(
            pixels("length") / pixels("cheekbones"),
            data["measurements"]["aspect_ratio"],
            places=2,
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
        self.assertTrue(all(r["barber_sheet"] for r in recs))
        self.assertTrue(all(r["hair_length"] in {"short", "medium", "long"} for r in recs))
        self.assertEqual(
            set(recs[0]["score_breakdown"]),
            {
                "face_shape",
                "texture",
                "maintenance",
                "specificity",
                "maintenance_fit",
            },
        )
        self.assertEqual(
            [r["rank"] for r in recs],
            list(range(1, 6)),
        )
        # Percentages should be ordered and not all identical.
        percentages = [r["compatibility_percentage"] for r in recs]
        self.assertEqual(percentages, sorted(percentages, reverse=True))
        self.assertGreater(len(set(percentages)), 1)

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

    def test_be001_reject_oversized_upload(self):
        oversized = b"x" * (10 * 1024 * 1024 + 1)
        resp = self.client.post(
            "/api/analyze-photo",
            files={"file": ("large.jpg", oversized, "image/jpeg")},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("10 MB", resp.json()["detail"])

    def test_be003_rejects_invalid_face_shape(self):
        payload = {
            "face_shape": "banana",
            "hair_texture": "wavy",
            "maintenance_preference": "low",
        }
        resp = self.client.post("/api/recommend", json=payload)
        self.assertEqual(resp.status_code, 422)

    def test_be003_rejects_invalid_texture_and_maintenance(self):
        payload = {
            "face_shape": "oval",
            "hair_texture": "silk",
            "maintenance_preference": "never",
        }
        resp = self.client.post("/api/recommend", json=payload)
        self.assertEqual(resp.status_code, 422)

    def test_be003_rejects_out_of_range_values(self):
        base = {
            "face_shape": "oval",
            "hair_texture": "wavy",
            "maintenance_preference": "low",
        }
        for override in (
            {"confidence": 5},
            {"top_n": 0},
            {"top_n": -1},
            {"top_n": 100},
        ):
            with self.subTest(override=override):
                resp = self.client.post(
                    "/api/recommend", json={**base, **override}
                )
                self.assertEqual(resp.status_code, 422, resp.text)

    def test_be003_rejects_invalid_probability(self):
        payload = {
            "face_shape": "oval",
            "confidence": 0.9,
            "probabilities": {"oval": 1.5},
            "hair_texture": "wavy",
            "maintenance_preference": "low",
        }
        resp = self.client.post("/api/recommend", json=payload)
        self.assertEqual(resp.status_code, 422)

    def test_be004_rejects_out_of_range_compatibility(self):
        payload = {
            "style_id": "french-crop",
            "face_shape": "oval",
            "hair_texture": "wavy",
            "maintenance_preference": "low",
            "compatibility_percentage": 9999,
        }
        resp = self.client.post("/api/explain", json=payload)
        self.assertEqual(resp.status_code, 422)

    def test_be004_rejects_invalid_style_id(self):
        payload = {
            "style_id": "French Crop",
            "face_shape": "oval",
            "hair_texture": "wavy",
            "maintenance_preference": "low",
        }
        resp = self.client.post("/api/explain", json=payload)
        self.assertEqual(resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()
