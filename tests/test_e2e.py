"""
End-to-end test: Full flow from photo intake to barber sheet (XC-002).

Simulates the entire user journey (PRD Section 6):
1. User uploads photo -> quality check passes -> face shape classified (Oval, 80%+ conf)
2. User provides hair texture (wavy) and maintenance preference (low)
3. Recommendation engine scores catalog -> returns ranked recommendations
4. User selects top style -> Explanation engine explains why it suits them
5. User requests barber instructions -> Barber sheet generator produces instruction sheet
"""

import os
import unittest
from fastapi.testclient import TestClient

from api.app import app


class TestEndToEndFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.sample_image_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "sample_images",
            "indian_male.jpg",
        )

    def test_xc002_full_pipeline_user_journey(self):
        # Step 1: Upload photo
        with open(self.sample_image_path, "rb") as f:
            photo_bytes = f.read()

        analyze_resp = self.client.post(
            "/api/analyze-photo",
            files={"file": ("selfie.jpg", photo_bytes, "image/jpeg")},
        )
        self.assertEqual(analyze_resp.status_code, 200)
        analyze_data = analyze_resp.json()

        self.assertTrue(analyze_data["passed"], f"Quality check failed: {analyze_data.get('primary_error')}")
        self.assertIn(
            analyze_data["face_shape"],
            {"oval", "round", "square", "oblong", "heart", "diamond"},
        )
        self.assertGreaterEqual(analyze_data["confidence"], 0.0)
        self.assertLessEqual(analyze_data["confidence"], 1.0)
        self.assertEqual(
            set(analyze_data["probabilities"]),
            {"oval", "round", "square", "oblong", "heart", "diamond"},
        )
        self.assertAlmostEqual(
            sum(analyze_data["probabilities"].values()), 1.0, places=3
        )
        self.assertEqual(
            max(analyze_data["probabilities"], key=analyze_data["probabilities"].get),
            analyze_data["face_shape"],
        )

        # Step 2 & 3: Submit preferences and get ranked recommendations
        rec_payload = {
            "face_shape": analyze_data["face_shape"],
            "confidence": analyze_data["confidence"],
            "probabilities": analyze_data["probabilities"],
            "hair_texture": "wavy",
            "maintenance_preference": "low",
            "top_n": 5,
        }
        rec_resp = self.client.post("/api/recommend", json=rec_payload)
        self.assertEqual(rec_resp.status_code, 200)
        recommendations = rec_resp.json()

        self.assertEqual(len(recommendations), 5)
        top_pick = recommendations[0]
        self.assertEqual(top_pick["rank"], 1)
        self.assertGreaterEqual(top_pick["compatibility_percentage"], 85)

        # Step 4: Request explanation for top recommended style
        explain_payload = {
            "style_id": top_pick["style_id"],
            "face_shape": analyze_data["face_shape"],
            "hair_texture": "wavy",
            "maintenance_preference": "low",
            "compatibility_percentage": top_pick["compatibility_percentage"],
        }
        explain_resp = self.client.post("/api/explain", json=explain_payload)
        self.assertEqual(explain_resp.status_code, 200)
        explanation = explain_resp.json()

        self.assertIn(top_pick["style_name"], explanation["headline"])
        self.assertIn(
            analyze_data["face_shape"].lower(),
            explanation["why_it_works"].lower(),
        )
        self.assertIn("wavy", explanation["why_it_works"].lower())
        self.assertTrue(explanation["styling_tip"])

        # Step 5: Generate barber sheet for top pick
        sheet_resp = self.client.get(f"/api/barber-sheet/{top_pick['style_id']}")
        self.assertEqual(sheet_resp.status_code, 200)
        sheet = sheet_resp.json()

        self.assertEqual(sheet["style_id"], top_pick["style_id"])
        self.assertEqual(sheet["style_name"], top_pick["style_name"])
        self.assertTrue(sheet["sides_and_back"])
        self.assertTrue(sheet["top_and_crown"])
        self.assertTrue(sheet["texture_and_technique"])
        self.assertTrue(sheet["styling_and_finish"])
        self.assertGreaterEqual(sheet["maintenance_interval_weeks"], 1)
        self.assertIn("BARBER INSTRUCTION SHEET", sheet["summary_text"])


if __name__ == "__main__":
    unittest.main()
