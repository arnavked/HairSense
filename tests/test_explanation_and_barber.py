"""
Unit tests for Explanation Engine (EX-001 to EX-004) and Barber Sheet (BS-001, BS-002).
"""

import unittest

from barber.generator import BarberInstructionCard, BarberSheetGenerator
from explanation.engine import (
    ExplanationInput,
    ExplanationResult,
    LLMPolishedExplanationEngine,
    TemplateExplanationEngine,
)
from recommendation.engine import load_catalog


class TestExplanationAndBarber(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()
        cls.french_crop = next(s for s in cls.catalog if s.id == "french-crop")

    def test_ex001_explanation_generation(self):
        """Explanation generator produces clear, tailored explanation text."""
        engine = TemplateExplanationEngine()
        inp = ExplanationInput(
            style_name=self.french_crop.name,
            style_description=self.french_crop.description,
            face_shape="oval",
            hair_texture="wavy",
            maintenance_preference="low",
            compatibility_percentage=96,
        )
        res = engine.generate(inp)

        self.assertIsInstance(res, ExplanationResult)
        self.assertIn("French Crop", res.headline)
        self.assertIn("96%", res.headline)
        self.assertIn("oval", res.why_it_works.lower())
        self.assertIn("wavy", res.why_it_works.lower())
        self.assertTrue(res.styling_tip)
        self.assertIn("Styling Tip", res.full_text)

    def test_ex002_llm_polished_engine_fallback(self):
        """LLM polished engine falls back cleanly without crashing."""
        engine = LLMPolishedExplanationEngine()
        inp = ExplanationInput(
            style_name="Textured Quiff",
            style_description="Voluminous quiff",
            face_shape="round",
            hair_texture="straight",
            maintenance_preference="medium",
            compatibility_percentage=91,
        )
        res = engine.generate(inp)
        self.assertIn("round", res.why_it_works.lower())

    def test_bs001_barber_sheet_generation(self):
        """Barber sheet generator produces structured instruction card."""
        card = BarberSheetGenerator.generate(self.french_crop)

        self.assertIsInstance(card, BarberInstructionCard)
        self.assertEqual(card.style_id, "french-crop")
        self.assertEqual(card.style_name, "French Crop")
        self.assertEqual(card.sides_and_back, "#1 to #2 mid-skin fade")
        self.assertEqual(card.top_and_crown, "1.5 - 2 inches")
        self.assertEqual(card.maintenance_interval_weeks, 3)
        self.assertIn("BARBER INSTRUCTION SHEET", card.summary_text)
        self.assertIn("#1 to #2", card.summary_text)


if __name__ == "__main__":
    unittest.main()
