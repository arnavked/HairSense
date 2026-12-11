"""
Unit tests for Bucket 3: Quality Assessment Pre-Check Stage (CV-006 to CV-010).
"""

import os
import unittest
import cv2
import numpy as np

from vision.quality import (
    QualityChecker,
    QualityIssueCode,
    QualityIssueSeverity,
    compute_blur_score,
    compute_lighting_metrics,
    estimate_head_pose,
)
from vision.face_landmarks import FaceLandmarkExtractor
from vision.schemas import BoundingBox, FaceDetectionResult, FaceResult, Landmark


class TestQualityAssessment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = QualityChecker()
        cls.extractor = FaceLandmarkExtractor()
        cls.sample_image_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "sample_images",
            "indian_male.jpg",
        )
        cls.sample_bgr = cv2.imread(cls.sample_image_path)

    def test_sample_image_passes_quality_check(self):
        """The sample test photo should pass the standard quality pre-check."""
        result = self.checker.assess(self.sample_bgr, extractor=self.extractor)
        self.assertTrue(result.passed, f"Expected pass, got primary error: {result.primary_error}")
        self.assertIsNone(result.primary_error)
        self.assertIsNotNone(result.pose)
        self.assertLess(abs(result.pose.yaw), 20.0)

    def test_cv006_blur_detection(self):
        """Severely blurred images must fail the blur check with actionable error."""
        blurred = cv2.GaussianBlur(self.sample_bgr, (51, 51), 30)
        result = self.checker.assess(blurred, extractor=self.extractor)
        self.assertFalse(result.passed)
        blur_issues = [i for i in result.issues if i.code == QualityIssueCode.BLUR]
        self.assertGreaterEqual(len(blur_issues), 1)
        self.assertIn("blurry", blur_issues[0].message.lower())

    def test_cv007_too_dark_detection(self):
        """Very dark / underexposed images must fail with actionable error."""
        dark = np.full((400, 400, 3), 15, dtype=np.uint8)
        issues, metrics = self.checker.check_image_level(dark)
        dark_issues = [i for i in issues if i.code == QualityIssueCode.TOO_DARK]
        self.assertEqual(len(dark_issues), 1)
        self.assertIn("dark", dark_issues[0].message.lower())

    def test_cv007_too_bright_detection(self):
        """Very bright / washed-out images must fail with actionable error."""
        bright = np.full((400, 400, 3), 245, dtype=np.uint8)
        issues, metrics = self.checker.check_image_level(bright)
        bright_issues = [i for i in issues if i.code == QualityIssueCode.TOO_BRIGHT]
        self.assertEqual(len(bright_issues), 1)
        self.assertIn("bright", bright_issues[0].message.lower())

    def test_cv009_no_face_detection(self):
        """Empty face detection must fail with NO_FACE issue."""
        empty_detection = FaceDetectionResult(
            image_width=640,
            image_height=480,
            faces=(),
        )
        issues, metrics, pose = self.checker.check_face_detection(empty_detection)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].code, QualityIssueCode.NO_FACE)
        self.assertIn("no face detected", issues[0].message.lower())

    def test_cv009_multiple_faces_detection(self):
        """Multiple faces must fail with MULTIPLE_FACES issue."""
        dummy_face = FaceResult(
            bounding_box=BoundingBox(0.2, 0.2, 0.5, 0.5),
            landmarks=tuple(Landmark(0.3, 0.3, 0.0) for _ in range(478)),
            detection_confidence=0.9,
        )
        multi_detection = FaceDetectionResult(
            image_width=640,
            image_height=480,
            faces=(dummy_face, dummy_face),
        )
        issues, metrics, pose = self.checker.check_face_detection(multi_detection)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].code, QualityIssueCode.MULTIPLE_FACES)
        self.assertIn("multiple faces", issues[0].message.lower())

    def test_cv009_face_cut_off_detection(self):
        """Faces touching the image border must fail with FACE_CUT_OFF issue."""
        clipped_face = FaceResult(
            bounding_box=BoundingBox(0.005, 0.2, 0.6, 0.8),  # x_min < margin_threshold
            landmarks=tuple(Landmark(0.3, 0.3, 0.0) for _ in range(478)),
            detection_confidence=0.9,
        )
        detection = FaceDetectionResult(
            image_width=640,
            image_height=480,
            faces=(clipped_face,),
        )
        issues, metrics, pose = self.checker.check_face_detection(detection)
        cut_issues = [i for i in issues if i.code == QualityIssueCode.FACE_CUT_OFF]
        self.assertEqual(len(cut_issues), 1)
        self.assertIn("cut off", cut_issues[0].message.lower())

    def test_cv010_wire_precheck_pipeline(self):
        """Wired pre-check runs smoothly end-to-end on image."""
        result = self.checker.assess(self.sample_bgr, extractor=self.extractor)
        self.assertIsInstance(result.metrics, dict)
        self.assertIn("blur_score", result.metrics)
        self.assertIn("mean_brightness", result.metrics)
        self.assertIn("face_count", result.metrics)
        self.assertIn("yaw_deg", result.metrics)


if __name__ == "__main__":
    unittest.main()
