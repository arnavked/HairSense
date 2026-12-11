"""
Barber Sheet Generator (BS-001, BS-002).

Produces a structured, scannable cut instruction card designed to be shown
directly to a barber, per PRD FR-14 and Frontend Spec Section 3.7.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from recommendation.schemas import BarberSheet, HairstyleEntry


@dataclass(frozen=True)
class BarberInstructionCard:
    """BS-001: Structured barber card fields."""
    style_id: str
    style_name: str
    sides_and_back: str
    top_and_crown: str
    texture_and_technique: str
    styling_and_finish: str
    maintenance_interval_weeks: int
    summary_text: str


class BarberSheetGenerator:
    """BS-002: Populates structured barber card from catalog entry."""

    @staticmethod
    def generate(style: HairstyleEntry) -> BarberInstructionCard:
        sheet = style.barber_sheet

        summary = (
            f"=== BARBER INSTRUCTION SHEET: {style.name.upper()} ===\n"
            f"• Sides & Back: {sheet.sides_guard}\n"
            f"• Top Length:   {sheet.top_length}\n"
            f"• Technique:    {sheet.texture_technique}\n"
            f"• Finish:       {sheet.finish_product}\n"
            f"• Touch-up:     Every {sheet.maintenance_interval_weeks} weeks\n"
        )

        return BarberInstructionCard(
            style_id=style.id,
            style_name=style.name,
            sides_and_back=sheet.sides_guard,
            top_and_crown=sheet.top_length,
            texture_and_technique=sheet.texture_technique,
            styling_and_finish=sheet.finish_product,
            maintenance_interval_weeks=sheet.maintenance_interval_weeks,
            summary_text=summary,
        )
