"""
Recommendation Engine (RE-003, RE-004, RE-005).

Splits recommendation logic into clean, testable stages per PRD (FR-10, FR-11, FR-12)
and Technical Architecture Section 3.4:
1. Catalog Loader: Loads structured hairstyles from JSON.
2. Feature Extraction (RE-003): Combines classifier output + user inputs into RecommendationInput.
3. Compatibility Scoring (RE-004): Weighted scoring function against catalog entries.
4. Ranking (RE-005): Sorts and returns top-N scored entries.
"""

from __future__ import annotations

import json
import os
from typing import Optional, Sequence

from recommendation.schemas import (
    BarberSheet,
    HairstyleEntry,
    RecommendationInput,
    RecommendationItem,
    ScoreBreakdown,
    UserPreferences,
)

DEFAULT_CATALOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "hairstyles.json",
)

# Adjacency for partial texture compatibility
TEXTURE_ORDER = ["straight", "wavy", "curly", "coily"]
MAINTENANCE_ORDER = ["low", "medium", "high"]

# Fallback ranges used when a scorer is constructed without a catalog.
DEFAULT_SHAPE_COUNT_RANGE = (3, 5)
DEFAULT_INTERVAL_RANGE = (2, 8)


def load_catalog(json_path: str = DEFAULT_CATALOG_PATH) -> tuple[HairstyleEntry, ...]:
    """Load and parse the structured hairstyle catalog from JSON."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Hairstyle catalog not found at {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    entries = []
    for item in data:
        sheet_data = item["barber_sheet"]
        sheet = BarberSheet(
            sides_guard=sheet_data["sides_guard"],
            top_length=sheet_data["top_length"],
            texture_technique=sheet_data["texture_technique"],
            finish_product=sheet_data["finish_product"],
            maintenance_interval_weeks=sheet_data["maintenance_interval_weeks"],
        )
        entry = HairstyleEntry(
            id=item["id"],
            name=item["name"],
            description=item["description"],
            compatible_face_shapes=tuple(item["compatible_face_shapes"]),
            compatible_hair_textures=tuple(item["compatible_hair_textures"]),
            maintenance_level=item["maintenance_level"],
            hair_length=item["hair_length"],
            barber_sheet=sheet,
        )
        entries.append(entry)

    return tuple(entries)


# RE-003: Feature Extraction Stage
def extract_recommendation_features(
    face_shape: str,
    confidence: float,
    probabilities: dict[str, float],
    hair_texture: str,
    maintenance_preference: str,
) -> RecommendationInput:
    """
    Combines classifier predictions with user-reported preferences.
    """
    return RecommendationInput(
        face_shape=face_shape.lower(),
        face_shape_confidence=max(0.0, min(1.0, float(confidence))),
        face_shape_probabilities={
            k.lower(): float(v) for k, v in probabilities.items()
        },
        preferences=UserPreferences(
            hair_texture=hair_texture.lower(),
            maintenance_preference=maintenance_preference.lower(),
        ),
    )


# RE-004: Compatibility Scoring Stage
class CompatibilityScorer:
    """
    Computes weighted compatibility score per hairstyle.
    Default weights:
    - Face shape: 50%
    - Texture: 25%
    - Maintenance level: 15%
    - Shape specificity: 5%
    - Maintenance-interval fit: 5%

    The specificity and interval-fit terms are secondary signals. They break
    ties between styles that all match the same face shape/texture/maintenance
    combination, so the ranking no longer collapses into catalog order.
    """

    def __init__(
        self,
        weight_face_shape: float = 0.50,
        weight_texture: float = 0.25,
        weight_maintenance: float = 0.15,
        weight_specificity: float = 0.05,
        weight_maintenance_fit: float = 0.05,
        catalog: Optional[Sequence[HairstyleEntry]] = None,
    ):
        total = (
            weight_face_shape
            + weight_texture
            + weight_maintenance
            + weight_specificity
            + weight_maintenance_fit
        )
        self.w_face = weight_face_shape / total
        self.w_texture = weight_texture / total
        self.w_maint = weight_maintenance / total
        self.w_specificity = weight_specificity / total
        self.w_maint_fit = weight_maintenance_fit / total

        if catalog:
            shape_counts = [len(s.compatible_face_shapes) for s in catalog]
            intervals = [s.barber_sheet.maintenance_interval_weeks for s in catalog]
            self._shape_count_range = (min(shape_counts), max(shape_counts))
            self._interval_range = (min(intervals), max(intervals))
        else:
            self._shape_count_range = DEFAULT_SHAPE_COUNT_RANGE
            self._interval_range = DEFAULT_INTERVAL_RANGE

    def score_face_shape(
        self, style: HairstyleEntry, rec_input: RecommendationInput
    ) -> float:
        compat_shapes = set(s.lower() for s in style.compatible_face_shapes)
        user_shape = rec_input.face_shape

        if user_shape in compat_shapes:
            # Primary match: scale with classifier confidence
            # Even lower confidence still gets base credit for top predicted shape
            prob = rec_input.face_shape_probabilities.get(user_shape, rec_input.face_shape_confidence)
            return 0.70 + 0.30 * prob
        else:
            # Partial credit if another class with high probability matches
            sum_prob = sum(
                rec_input.face_shape_probabilities.get(s, 0.0)
                for s in compat_shapes
            )
            return min(0.60, sum_prob * 1.5)

    def score_texture(
        self, style: HairstyleEntry, rec_input: RecommendationInput
    ) -> float:
        compat_textures = set(t.lower() for t in style.compatible_hair_textures)
        user_texture = rec_input.preferences.hair_texture

        if user_texture in compat_textures:
            return 1.0

        # Check adjacent textures for partial score
        if user_texture in TEXTURE_ORDER:
            user_idx = TEXTURE_ORDER.index(user_texture)
            min_dist = min(
                (
                    abs(user_idx - TEXTURE_ORDER.index(t))
                    for t in compat_textures
                    if t in TEXTURE_ORDER
                ),
                default=3,
            )
            if min_dist == 1:
                return 0.55  # adjacent texture (e.g. straight <-> wavy)
            elif min_dist == 2:
                return 0.25

        return 0.10

    def score_maintenance(
        self, style: HairstyleEntry, rec_input: RecommendationInput
    ) -> float:
        user_maint = rec_input.preferences.maintenance_preference
        style_maint = style.maintenance_level.lower()

        if user_maint == style_maint:
            return 1.0

        if user_maint in MAINTENANCE_ORDER and style_maint in MAINTENANCE_ORDER:
            dist = abs(
                MAINTENANCE_ORDER.index(user_maint)
                - MAINTENANCE_ORDER.index(style_maint)
            )
            if dist == 1:
                return 0.60
            else:
                return 0.20

        return 0.40

    def score_specificity(self, style: HairstyleEntry) -> float:
        """
        Reward styles that target fewer face shapes.

        A style offered for three face shapes is a more focused match for one of
        them than a style that claims to suit five shapes. This is a tie-breaker,
        not a claim that narrower styles are universally better.
        """
        count = len(style.compatible_face_shapes)
        low, high = self._shape_count_range
        if high <= low:
            return 1.0
        return max(0.0, min(1.0, (high - count) / (high - low)))

    def score_maintenance_fit(
        self, style: HairstyleEntry, rec_input: RecommendationInput
    ) -> float:
        """
        Match the style's touch-up interval to the user's maintenance preference.

        A low-maintenance user gets credit for longer intervals; a high-maintenance
        user gets credit for shorter intervals; medium prefers the middle.
        """
        interval = style.barber_sheet.maintenance_interval_weeks
        low, high = self._interval_range
        if high <= low:
            normalized = 0.5
        else:
            normalized = max(0.0, min(1.0, (interval - low) / (high - low)))

        preference = rec_input.preferences.maintenance_preference
        if preference == "low":
            return normalized
        if preference == "high":
            return 1.0 - normalized
        return 1.0 - abs(normalized - 0.5) * 2.0

    def score_style(
        self, style: HairstyleEntry, rec_input: RecommendationInput
    ) -> ScoreBreakdown:
        s_face = self.score_face_shape(style, rec_input)
        s_texture = self.score_texture(style, rec_input)
        s_maint = self.score_maintenance(style, rec_input)
        s_specificity = self.score_specificity(style)
        s_maint_fit = self.score_maintenance_fit(style, rec_input)

        total = (
            self.w_face * s_face
            + self.w_texture * s_texture
            + self.w_maint * s_maint
            + self.w_specificity * s_specificity
            + self.w_maint_fit * s_maint_fit
        )
        total_clamped = max(0.0, min(1.0, float(total)))

        return ScoreBreakdown(
            face_shape_score=s_face,
            texture_score=s_texture,
            maintenance_score=s_maint,
            total_score=total_clamped,
            specificity_score=s_specificity,
            maintenance_fit_score=s_maint_fit,
        )


# RE-005: Ranking Stage
class RecommendationRanker:
    """
    Ranks catalog styles for given inputs and returns top-N recommendations.
    """

    def __init__(
        self,
        catalog: Optional[Sequence[HairstyleEntry]] = None,
        scorer: Optional[CompatibilityScorer] = None,
    ):
        self.catalog = catalog if catalog is not None else load_catalog()
        self.scorer = (
            scorer
            if scorer is not None
            else CompatibilityScorer(catalog=self.catalog)
        )

    def recommend(
        self,
        rec_input: RecommendationInput,
        top_n: Optional[int] = None,
    ) -> list[RecommendationItem]:
        scored_items = []

        for style in self.catalog:
            breakdown = self.scorer.score_style(style, rec_input)
            scored_items.append((style, breakdown))

        # Sort by total score, then by deterministic secondary signals so styles
        # that tie on the headline score still have a stable, explainable order.
        scored_items.sort(
            key=lambda item: (
                -item[1].total_score,
                -item[1].face_shape_score,
                -item[1].texture_score,
                -item[1].maintenance_score,
                -item[1].specificity_score,
                -item[1].maintenance_fit_score,
                item[0].name.lower(),
            )
        )

        if top_n is not None:
            top_n = max(1, min(len(self.catalog), int(top_n)))
            scored_items = scored_items[:top_n]

        results = []
        for rank, (style, breakdown) in enumerate(scored_items, start=1):
            pct = int(round(breakdown.total_score * 100))
            results.append(
                RecommendationItem(
                    rank=rank,
                    style=style,
                    compatibility_score=breakdown.total_score,
                    score_breakdown=breakdown,
                    compatibility_percentage=pct,
                )
            )

        return results
