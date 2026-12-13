"""Static checks for the browser frontend (FE-001 to FE-012).

These tests do not run a browser. They catch the most common regressions from
editing the static files: JavaScript selecting an element that no longer exists,
missing assets, and accidental removal of the accessibility and privacy markup.
"""

import re
import unittest
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class TestFrontendAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
        cls.js = (FRONTEND_DIR / "app.js").read_text(encoding="utf-8")
        cls.css = (FRONTEND_DIR / "style.css").read_text(encoding="utf-8")

    def test_every_get_element_by_id_target_exists(self):
        selected_ids = set(
            re.findall(r"""getElementById\(\s*['"]([^'"]+)['"]\s*\)""", self.js)
        )
        html_ids = set(re.findall(r'id="([^"]+)"', self.html))

        self.assertGreater(len(selected_ids), 30)
        self.assertEqual(sorted(selected_ids - html_ids), [])

    def test_referenced_static_assets_exist(self):
        for asset in ("style.css", "app.js"):
            self.assertIn(f"/static/{asset}", self.html)
            self.assertTrue((FRONTEND_DIR / asset).is_file())

    def test_accessible_landmarks_and_live_region(self):
        self.assertIn('lang="en"', self.html)
        self.assertIn('class="skip-link"', self.html)
        self.assertIn('href="#main-content"', self.html)
        self.assertIn('id="main-content"', self.html)
        self.assertIn('id="sr-status"', self.html)
        self.assertIn('role="status"', self.html)
        self.assertIn('aria-live="polite"', self.html)

    def test_estimates_are_labeled_exploratory(self):
        self.assertIn("Classifier Confidence", self.html)
        self.assertIn("Exploratory estimate", self.html)
        self.assertIn("not a validated biometric measurement", self.html)

    def test_score_breakdown_lists_all_five_factors(self):
        for label in (
            "Face Geometry Alignment (50% wt)",
            "Hair Texture Match (25% wt)",
            "Maintenance Preference (15% wt)",
            "Shape Specificity (5% wt)",
            "Maintenance Interval Fit (5% wt)",
        ):
            self.assertIn(label, self.html)

    def test_question_groups_use_fieldset_and_legend(self):
        self.assertEqual(self.html.count('<fieldset class="question-block">'), 2)
        self.assertEqual(self.html.count('<legend class="question-label">'), 2)

    def test_privacy_notice_is_reachable_and_closable(self):
        for element_id in ("btn-privacy", "btn-privacy-note", "privacy-dialog", "btn-privacy-close"):
            self.assertIn(f'id="{element_id}"', self.html)
        self.assertIn("showModal", self.js)
        self.assertIn("close", self.js)

    def test_reduced_motion_and_focus_styles(self):
        self.assertIn("prefers-reduced-motion", self.css)
        self.assertIn(":focus-visible", self.css)
        self.assertIn(".skip-link", self.css)
        self.assertIn(".sr-only", self.css)

    def test_large_photos_are_downscaled_before_upload(self):
        self.assertIn("createImageBitmap", self.js)
        self.assertIn("MAX_UPLOAD_DIMENSION", self.js)
        self.assertIn("MAX_UPLOAD_BYTES", self.js)
        self.assertIn("toBlob", self.js)
        self.assertIn("resized in your browser", self.html)


if __name__ == "__main__":
    unittest.main()
