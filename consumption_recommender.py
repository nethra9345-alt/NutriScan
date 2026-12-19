"""Personalized food consumption and portion recommendation engine for NutriScan.

Answers two consumer questions using verified label data, rule-based assessment
findings, and the signed-in user's profile:
1. Can I consume this food product?
2. If consumption is appropriate, what quantity is reasonable?

This module never modifies DistilBERT model logic, never invents daily nutrient
requirements, never claims universal food healthiness, and never provides medical advice.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from assessment import (
    ALLERGY_CONFLICT,
    ALLERGY_UNABLE,
    DIET_CONFLICT,
    DIET_UNABLE,
    DIET_VERIFY,
    EVIDENCE_CONTAINS,
    EVIDENCE_INGREDIENT,
    EVIDENCE_MAY_CONTAIN,
    EVIDENCE_UNAVAILABLE,
    GOAL_NOT_CONFIGURED,
    NutritionFacts,
    PersonalizedAssessmentResult,
    SUITABILITY_INSUFFICIENT,
)
from database import UserProfileRecord

DECISION_SUITABLE = "Suitable for Consumption"
DECISION_PORTION_CAUTION = "Suitable with Portion Caution"
DECISION_AVOID_CONFLICT = "Potential Conflict — Avoid Until Verified"
DECISION_INSUFFICIENT = "Insufficient Information"

QUANTITY_TYPE_GENERAL = (
    "General Label-Based Portion Suggestion (not an individualized daily safe limit; "
    "personalized daily nutrient requirements are not configured)"
)
QUANTITY_TYPE_DAILY_CONTEXT = "Portion Suggestion Informed by Supplied Daily Dietary Targets"
QUANTITY_TYPE_NONE = "No Quantity Recommended"

MEDICAL_DISCLAIMER = (
    "Informational guidance only — not medical or clinical nutrition advice. "
    "NutriScan does not determine whether a food is universally healthy or unhealthy."
)

_COUNT_UNIT_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)\s*([a-zA-Z]+(?:\s+[a-zA-Z]+)?)",
)
_WEIGHT_PAREN_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(g|mg|ml|l)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DailyDietaryContext:
    """Optional user-supplied daily dietary targets (never invented by default)."""

    daily_calories_target: float | None = None
    daily_added_sugar_limit_g: float | None = None
    daily_sodium_limit_mg: float | None = None
    daily_saturated_fat_limit_g: float | None = None
    daily_protein_target_g: float | None = None

    def has_any_targets(self) -> bool:
        return any(
            val is not None
            for val in (
                self.daily_calories_target,
                self.daily_added_sugar_limit_g,
                self.daily_sodium_limit_mg,
                self.daily_saturated_fat_limit_g,
                self.daily_protein_target_g,
            )
        )


@dataclass(frozen=True)
class ParsedServingSize:
    """Structured components parsed from a label serving-size string."""

    raw_text: str
    count: float | None = None
    count_unit: str = ""
    grams: float | None = None
    milliliters: float | None = None


@dataclass(frozen=True)
class ConsumptionRecommendation:
    """Explainable answer to whether and how much of a product to consume."""

    decision: str
    can_consume: str
    suggested_quantity: str | None
    quantity_guidance_type: str
    portion_multiplier: float | None
    calories_for_suggested_quantity: float | None
    suggested_nutrients: dict[str, float | None]
    nutritional_considerations: tuple[str, ...]
    allergy_and_dietary_warnings: tuple[str, ...]
    verification_concerns: tuple[str, ...]
    goal_and_preference_impact: tuple[str, ...]
    reasoning: tuple[str, ...]
    confirmed_nutrition_summary: dict[str, Any] | None = None
    disclaimer: str = MEDICAL_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation for history persistence."""
        return {
            "decision": self.decision,
            "can_consume": self.can_consume,
            "suggested_quantity": self.suggested_quantity,
            "quantity_guidance_type": self.quantity_guidance_type,
            "portion_multiplier": self.portion_multiplier,
            "calories_for_suggested_quantity": self.calories_for_suggested_quantity,
            "suggested_nutrients": dict(self.suggested_nutrients),
            "confirmed_nutrition_summary": (
                dict(self.confirmed_nutrition_summary)
                if self.confirmed_nutrition_summary is not None
                else None
            ),
            "nutritional_considerations": list(self.nutritional_considerations),
            "allergy_and_dietary_warnings": list(self.allergy_and_dietary_warnings),
            "verification_concerns": list(self.verification_concerns),
            "goal_and_preference_impact": list(self.goal_and_preference_impact),
            "reasoning": list(self.reasoning),
            "disclaimer": self.disclaimer,
        }


def _parse_fraction_or_float(token: str) -> float | None:
    token = token.strip()
    if "/" in token:
        parts = token.split("/", maxsplit=1)
        try:
            denom = float(parts[1])
            return float(parts[0]) / denom if denom != 0 else None
        except ValueError:
            return None
    try:
        return float(token)
    except ValueError:
        return None


def parse_serving_size(serving_size: str | None) -> ParsedServingSize | None:
    """Parse count, unit, grams, or milliliters from a food-label serving size."""
    if not serving_size or not serving_size.strip():
        return None

    raw = serving_size.strip()
    grams: float | None = None
    ml: float | None = None

    for match in _WEIGHT_PAREN_RE.finditer(raw):
        val = float(match.group(1))
        unit = match.group(2).lower()
        if unit == "g" and grams is None:
            grams = val
        elif unit == "mg" and grams is None:
            grams = val / 1000.0
        elif unit == "ml" and ml is None:
            ml = val
        elif unit == "l" and ml is None:
            ml = val * 1000.0

    count: float | None = None
    count_unit = ""
    count_match = _COUNT_UNIT_RE.match(raw)
    if count_match:
        unit_cand = count_match.group(2).strip().lower()
        if unit_cand not in {"g", "mg", "ml", "l"}:
            count = _parse_fraction_or_float(count_match.group(1))
            count_unit = count_match.group(2).strip()

    return ParsedServingSize(
        raw_text=raw,
        count=count,
        count_unit=count_unit,
        grams=grams,
        milliliters=ml,
    )


def _scale_value(value: float | None, factor: float) -> float | None:
    if value is None:
        return None
    return round(value * factor, 2)


def _scale_nutrients(
    facts: NutritionFacts,
    factor: float,
) -> dict[str, float | None]:
    return {
        "calories": _scale_value(facts.calories, factor),
        "total_fat_g": _scale_value(facts.total_fat_g, factor),
        "saturated_fat_g": _scale_value(facts.saturated_fat_g, factor),
        "trans_fat_g": _scale_value(facts.trans_fat_g, factor),
        "cholesterol_mg": _scale_value(facts.cholesterol_mg, factor),
        "sodium_mg": _scale_value(facts.sodium_mg, factor),
        "total_carbohydrates_g": _scale_value(facts.total_carbohydrates_g, factor),
        "fiber_g": _scale_value(facts.fiber_g, factor),
        "total_sugar_g": _scale_value(facts.total_sugar_g, factor),
        "added_sugar_g": _scale_value(facts.added_sugar_g, factor),
        "protein_g": _scale_value(facts.protein_g, factor),
    }


def _empty_scaled_nutrients() -> dict[str, float | None]:
    return {
        "calories": None,
        "total_fat_g": None,
        "saturated_fat_g": None,
        "trans_fat_g": None,
        "cholesterol_mg": None,
        "sodium_mg": None,
        "total_carbohydrates_g": None,
        "fiber_g": None,
        "total_sugar_g": None,
        "added_sugar_g": None,
        "protein_g": None,
    }


def _build_nutrition_summary_dict(facts: NutritionFacts | None) -> dict[str, Any] | None:
    """Snapshot available Nutrition Facts without substituting None with zero."""
    if facts is None or (not facts.has_any_values() and not facts.serving_size):
        return None
    return facts.to_dict()


def _build_available_nutrition_note(facts: NutritionFacts | None) -> str | None:
    """Format available numeric label values for display even when quantity is withheld."""
    if facts is None or not facts.has_any_values():
        return None
    basis_lbl = (facts.value_basis or "unknown").replace("_", " ")
    items: list[str] = []
    checks = (
        ("Calories", facts.calories, "kcal", 0),
        ("Total fat", facts.total_fat_g, "g", 1),
        ("Saturated fat", facts.saturated_fat_g, "g", 1),
        ("Trans fat", facts.trans_fat_g, "g", 2),
        ("Sodium", facts.sodium_mg, "mg", 0),
        ("Carbohydrates", facts.total_carbohydrates_g, "g", 1),
        ("Total sugars", facts.total_sugar_g, "g", 1),
        ("Added sugars", facts.added_sugar_g, "g", 1),
        ("Protein", facts.protein_g, "g", 1),
    )
    for label, val, unit, dec in checks:
        if val is not None:
            num_str = str(int(val)) if float(val).is_integer() else f"{val:.{dec}f}".rstrip("0").rstrip(".")
            items.append(f"{label}: {num_str} {unit}")
    if not items:
        return None
    ss_note = f" (serving size: {facts.serving_size})" if facts.serving_size else ""
    return f"Confirmed label nutrition ({basis_lbl}{ss_note}): " + "; ".join(items) + "."


def _compute_base_serving_scale(
    facts: NutritionFacts,
    parsed_ss: ParsedServingSize | None,
) -> tuple[float | None, str]:
    """Compute factor converting stored ``facts`` to one label serving or reference portion.

    Returns:
        Tuple of ``(factor_to_one_unit, unit_description)``.
    """
    basis = facts.value_basis or "unknown"
    if basis == "per_serving":
        desc = parsed_ss.raw_text if parsed_ss else "1 label serving"
        return (1.0, desc)

    if basis == "per_100g":
        if parsed_ss and parsed_ss.grams is not None and parsed_ss.grams > 0:
            return (parsed_ss.grams / 100.0, parsed_ss.raw_text)
        # No serving size supplied on a per-100g label: use an explicit 30 g reference portion.
        return (0.30, "30 g general reference portion (derived from per-100g values)")

    if basis == "per_100ml":
        if parsed_ss and parsed_ss.milliliters is not None and parsed_ss.milliliters > 0:
            return (parsed_ss.milliliters / 100.0, parsed_ss.raw_text)
        return (1.0, "100 ml reference portion (derived from per-100ml values)")

    return (None, "")


def _format_suggested_quantity(
    portion_multiplier: float,
    facts: NutritionFacts,
    parsed_ss: ParsedServingSize | None,
    base_desc: str,
) -> str:
    """Format a clear human-readable portion description."""
    basis = facts.value_basis or "unknown"
    if basis in ("per_100g", "per_100ml") and (
        parsed_ss is None
        or (basis == "per_100g" and parsed_ss.grams is None)
        or (basis == "per_100ml" and parsed_ss.milliliters is None)
    ):
        base_amount = 30.0 if basis == "per_100g" else 100.0
        unit_str = "g" if basis == "per_100g" else "ml"
        qty = round(base_amount * portion_multiplier, 1)
        qty_str = str(int(qty)) if qty.is_integer() else f"{qty:.1f}"
        return f"{qty_str} {unit_str} reference portion (based on {basis.replace('_', ' ')} data)"

    if parsed_ss is not None:
        details: list[str] = []
        if parsed_ss.count is not None:
            scaled_count = round(parsed_ss.count * portion_multiplier, 2)
            cnt_str = (
                str(int(scaled_count))
                if float(scaled_count).is_integer()
                else f"{scaled_count:.1f}"
            )
            details.append(f"{cnt_str} {parsed_ss.count_unit}")
        if parsed_ss.grams is not None:
            scaled_g = round(parsed_ss.grams * portion_multiplier, 1)
            g_str = str(int(scaled_g)) if float(scaled_g).is_integer() else f"{scaled_g:.1f}"
            details.append(f"{g_str} g")
        elif parsed_ss.milliliters is not None:
            scaled_ml = round(parsed_ss.milliliters * portion_multiplier, 1)
            ml_str = (
                str(int(scaled_ml)) if float(scaled_ml).is_integer() else f"{scaled_ml:.1f}"
            )
            details.append(f"{ml_str} ml")

        mult_str = (
            str(int(portion_multiplier))
            if float(portion_multiplier).is_integer()
            else f"{portion_multiplier:.2g}"
        )
        serving_word = "serving" if portion_multiplier == 1.0 else "servings"
        if details:
            return f"{mult_str} {serving_word} ({', '.join(details)})"
        return f"{mult_str} {serving_word} ({parsed_ss.raw_text})"

    mult_str = (
        str(int(portion_multiplier))
        if float(portion_multiplier).is_integer()
        else f"{portion_multiplier:.2g}"
    )
    serving_word = "serving" if portion_multiplier == 1.0 else "servings"
    return f"{mult_str} {serving_word} ({base_desc})"


def recommend_consumption(
    assessment: PersonalizedAssessmentResult,
    nutrition_facts: NutritionFacts | None,
    profile: UserProfileRecord | None,
    daily_context: DailyDietaryContext | None = None,
) -> ConsumptionRecommendation:
    """Generate an explainable consumption decision and quantity suggestion."""
    allergy_warnings: list[str] = []
    verification_concerns: list[str] = list(assessment.uncertainties)
    nutritional_considerations: list[str] = []
    goal_impact: list[str] = []
    reasoning: list[str] = []

    has_allergy_conflict = any(
        f.status == ALLERGY_CONFLICT for f in assessment.allergy_findings
    )
    has_allergy_unable = any(
        f.status == ALLERGY_UNABLE for f in assessment.allergy_findings
    )

    all_dietary = list(assessment.restriction_findings)
    if assessment.preference_finding is not None:
        all_dietary.append(assessment.preference_finding)

    has_diet_conflict = any(f.status == DIET_CONFLICT for f in all_dietary)
    has_diet_unable = any(f.status == DIET_UNABLE for f in all_dietary)
    has_diet_verify = any(f.status == DIET_VERIFY for f in all_dietary)
    confirmed_summary = _build_nutrition_summary_dict(nutrition_facts)
    avail_nut_note = _build_available_nutrition_note(nutrition_facts)

    has_trace_only_allergy = False
    for af in assessment.allergy_findings:
        ev = getattr(af, "evidence_type", "")
        ev_tag = f" [{ev}]" if ev else ""
        if af.status == ALLERGY_CONFLICT:
            if ev == EVIDENCE_MAY_CONTAIN:
                has_trace_only_allergy = True
            allergy_warnings.append(
                f"Allergy conflict ({af.allergen_name}, {af.severity}){ev_tag}: {af.reason}"
            )
        elif af.status == ALLERGY_UNABLE:
            allergy_warnings.append(
                f"Unverified allergy ({af.allergen_name}, {af.severity}){ev_tag}: {af.reason}"
            )

    for df in all_dietary:
        ev = getattr(df, "evidence_type", "")
        ev_tag = f" [{ev}]" if ev else ""
        if df.status == DIET_CONFLICT:
            allergy_warnings.append(
                f"{df.source_type} conflict ({df.rule_name}){ev_tag}: {df.reason}"
            )
        elif df.status == DIET_UNABLE:
            allergy_warnings.append(
                f"Unverified {df.source_type.lower()} ({df.rule_name}){ev_tag}: {df.reason}"
            )
        elif df.status == DIET_VERIFY:
            verification_concerns.append(
                f"{df.source_type} ({df.rule_name}){ev_tag}: {df.reason}"
            )

    goal_name = (
        profile.nutritional_goal.strip()
        if profile is not None and profile.nutritional_goal
        else ""
    )
    pref_name = (
        profile.dietary_preference.strip()
        if profile is not None and profile.dietary_preference
        else ""
    )
    if pref_name and pref_name.lower() not in {"none", "none / general", "other"}:
        goal_impact.append(f"Dietary preference considered: {pref_name}.")
    if goal_name:
        goal_impact.append(f"Nutritional goal considered: {goal_name}.")
    else:
        goal_impact.append("No specific nutritional goal is set in your profile.")

    # 1. Hard safety stop: any allergen or dietary conflict -> Avoid Until Verified, no quantity.
    if has_allergy_conflict or has_diet_conflict:
        if has_trace_only_allergy and not has_diet_conflict and not any(
            getattr(f, "evidence_type", "") in (EVIDENCE_INGREDIENT, EVIDENCE_CONTAINS)
            for f in assessment.allergy_findings
            if f.status == ALLERGY_CONFLICT
        ):
            reasoning.append(
                "A precautionary cross-contact trace warning (MAY CONTAIN) matched your registered allergy. "
                "Consumption is not recommended until physical packaging confirms safety; nutrition metrics "
                "cannot override an allergen trace warning."
            )
        else:
            reasoning.append(
                "A registered allergy or dietary conflict was detected (see assessment findings). "
                "Nutrition metrics cannot override an allergen or dietary conflict."
            )
            if has_allergy_conflict:
                reasoning.append(
                    "Consumption is withheld while a potential allergen conflict exists."
                )
        conflict_nut_notes = [
            "Portion sizing is withheld because a potential allergen or dietary conflict was detected."
        ]
        if avail_nut_note:
            conflict_nut_notes.append(avail_nut_note)
        return ConsumptionRecommendation(
            decision=DECISION_AVOID_CONFLICT,
            can_consume="No — Avoid Until Verified",
            suggested_quantity=None,
            quantity_guidance_type=QUANTITY_TYPE_NONE,
            portion_multiplier=None,
            calories_for_suggested_quantity=None,
            suggested_nutrients=_empty_scaled_nutrients(),
            nutritional_considerations=tuple(conflict_nut_notes),
            allergy_and_dietary_warnings=tuple(allergy_warnings),
            verification_concerns=tuple(dict.fromkeys(verification_concerns)),
            goal_and_preference_impact=tuple(goal_impact),
            reasoning=tuple(reasoning),
            confirmed_nutrition_summary=confirmed_summary,
        )

    # 2. Insufficient information check: incomplete OCR / unable allergy / missing nutrition data.
    has_nutrition_values = (
        nutrition_facts is not None and nutrition_facts.has_any_values()
    )
    parsed_ss = (
        parse_serving_size(nutrition_facts.serving_size)
        if nutrition_facts is not None
        else None
    )
    base_scale, base_desc = (
        _compute_base_serving_scale(nutrition_facts, parsed_ss)
        if nutrition_facts is not None
        else (None, "")
    )

    if (
        has_allergy_unable
        or has_diet_unable
        or assessment.text_incomplete
        or not has_nutrition_values
        or base_scale is None
    ):
        if has_allergy_unable:
            reasoning.append(
                "Allergen safety could not be verified reliably because allergen declarations "
                "or ingredient extraction details are missing, incomplete, or unconfirmed."
            )
        if has_diet_unable:
            reasoning.append(
                "One or more dietary restrictions could not be reliably verified because ingredient "
                "information is missing, incomplete, or unverified."
            )
        if assessment.text_incomplete:
            reasoning.append(
                "Ingredient extraction appears incomplete or low-quality, so consumption "
                "safety and portion guidance cannot be determined reliably."
            )
        if not has_nutrition_values:
            reasoning.append(
                "No quantitative Nutrition Facts values are available, so a safe or "
                "reasonable portion calculation cannot be performed."
            )
        elif base_scale is None:
            reasoning.append(
                "The nutritional value basis (per serving vs. per 100g) could not be "
                "confirmed, so portion calculations are withheld."
            )

        insuff_nut_notes = [
            "Confirm missing Nutrition Facts values and verify label completeness before "
            "relying on a quantity suggestion."
        ]
        if avail_nut_note:
            insuff_nut_notes.append(avail_nut_note)

        return ConsumptionRecommendation(
            decision=DECISION_INSUFFICIENT,
            can_consume="Cannot Determine — Insufficient Information",
            suggested_quantity=None,
            quantity_guidance_type=QUANTITY_TYPE_NONE,
            portion_multiplier=None,
            calories_for_suggested_quantity=None,
            suggested_nutrients=_empty_scaled_nutrients(),
            nutritional_considerations=tuple(insuff_nut_notes),
            allergy_and_dietary_warnings=tuple(allergy_warnings),
            verification_concerns=tuple(dict.fromkeys(verification_concerns)),
            goal_and_preference_impact=tuple(goal_impact),
            reasoning=tuple(reasoning),
            confirmed_nutrition_summary=confirmed_summary,
        )

    assert nutrition_facts is not None  # narrowed by has_nutrition_values
    one_portion_nutrients = _scale_nutrients(nutrition_facts, base_scale)

    # Evaluate nutrient profile of one base serving/reference portion.
    cal = one_portion_nutrients["calories"]
    tot_fat = one_portion_nutrients["total_fat_g"]
    sat_fat = one_portion_nutrients["saturated_fat_g"]
    trans_fat = one_portion_nutrients["trans_fat_g"]
    sodium = one_portion_nutrients["sodium_mg"]
    tot_sugar = one_portion_nutrients["total_sugar_g"]
    added_sugar = one_portion_nutrients["added_sugar_g"]
    protein = one_portion_nutrients["protein_g"]

    caution_reasons: list[str] = []
    reduce_portion_factors: list[float] = []

    if has_diet_verify:
        caution_reasons.append(
            "One or more ingredients require origin/cross-contact verification for your dietary rules."
        )

    if assessment.allergy_findings and not any(
        "Allergen Declaration" in s
        for f in assessment.allergy_findings
        for s in f.match_sources
    ):
        verification_concerns.append(
            "Check physical packaging for precautionary 'May contain' statements."
        )

    # Check missing/ambiguous key nutrients (never treat missing as 0).
    if tot_fat is not None and tot_fat > 0 and sat_fat is None:
        msg = (
            f"Total fat is {tot_fat:.1f} g, but saturated fat is unavailable/ambiguous "
            "and cannot be assumed to be 0 g."
        )
        nutritional_considerations.append(msg)
        verification_concerns.append(msg)
        caution_reasons.append("Saturated fat content is missing or ambiguous.")

    if tot_sugar is not None and tot_sugar > 0 and added_sugar is None:
        msg = (
            f"Total sugars are {tot_sugar:.1f} g, while added sugars are unavailable "
            "and cannot be separated without label confirmation."
        )
        nutritional_considerations.append(msg)
        verification_concerns.append(msg)

    if trans_fat is not None and trans_fat > 0:
        caution_reasons.append(f"Contains {trans_fat:.1f} g trans fat per {base_desc}.")
        nutritional_considerations.append(f"Trans fat: {trans_fat:.1f} g per {base_desc}.")
        reduce_portion_factors.append(0.5)

    if sat_fat is not None and sat_fat >= 4.0:
        caution_reasons.append(
            f"Notable saturated fat ({sat_fat:.1f} g per {base_desc})."
        )
        nutritional_considerations.append(
            f"Saturated fat is {sat_fat:.1f} g per {base_desc}."
        )
        reduce_portion_factors.append(0.5)

    # Apply optional user-supplied daily targets if provided; otherwise never invent limits.
    has_daily_targets = daily_context is not None and daily_context.has_any_targets()
    guidance_type = (
        QUANTITY_TYPE_DAILY_CONTEXT if has_daily_targets else QUANTITY_TYPE_GENERAL
    )

    goal_lower = goal_name.lower()

    if added_sugar is not None and added_sugar > 5.0:
        nutritional_considerations.append(
            f"Added sugars: {added_sugar:.1f} g per {base_desc}."
        )
        if "sugar" in goal_lower or added_sugar >= 10.0:
            caution_reasons.append(
                f"Elevated added sugars ({added_sugar:.1f} g per {base_desc})"
                + (f" relative to your '{goal_name}' goal." if "sugar" in goal_lower else ".")
            )
            reduce_portion_factors.append(0.5)

    if tot_sugar is not None and tot_sugar > 12.0:
        nutritional_considerations.append(
            f"Total sugars: {tot_sugar:.1f} g per {base_desc}."
        )
        if "sugar" in goal_lower or tot_sugar >= 18.0:
            caution_reasons.append(
                f"Elevated total sugars ({tot_sugar:.1f} g per {base_desc})"
                + (f" relative to your '{goal_name}' goal." if "sugar" in goal_lower else ".")
            )
            reduce_portion_factors.append(0.5)

    if sodium is not None and sodium > 140.0:
        nutritional_considerations.append(f"Sodium: {sodium:.0f} mg per {base_desc}.")
        if ("sodium" in goal_lower or "salt" in goal_lower) and sodium > 140.0:
            caution_reasons.append(
                f"Sodium ({sodium:.0f} mg per {base_desc}) exceeds the <=140 mg low-sodium "
                "reference benchmark."
            )
            if sodium >= 300.0:
                reduce_portion_factors.append(0.5)
        elif sodium >= 400.0:
            caution_reasons.append(f"Elevated sodium ({sodium:.0f} mg per {base_desc}).")
            reduce_portion_factors.append(0.5)

    if cal is not None:
        nutritional_considerations.append(f"Calories: {cal:.0f} kcal per {base_desc}.")
        if ("weight" in goal_lower or "calorie" in goal_lower) and cal > 250.0:
            caution_reasons.append(
                f"Calorie density ({cal:.0f} kcal per {base_desc}) warrants smaller portioning "
                f"for your '{goal_name}' goal."
            )
            reduce_portion_factors.append(0.5)
        elif cal >= 400.0:
            caution_reasons.append(f"High energy per {base_desc} ({cal:.0f} kcal).")
            reduce_portion_factors.append(0.5)

    if protein is not None:
        nutritional_considerations.append(f"Protein: {protein:.1f} g per {base_desc}.")
        if ("muscle" in goal_lower or "protein" in goal_lower) and protein < 10.0:
            caution_reasons.append(
                f"Low protein contribution ({protein:.1f} g per {base_desc}) relative to your "
                f"'{goal_name}' goal."
            )

    # Check explicit daily dietary context targets if supplied.
    if daily_context is not None:
        if (
            daily_context.daily_calories_target is not None
            and cal is not None
            and cal > 0.25 * daily_context.daily_calories_target
        ):
            caution_reasons.append(
                f"One {base_desc} ({cal:.0f} kcal) exceeds 25% of your supplied daily calorie "
                f"target ({daily_context.daily_calories_target:.0f} kcal)."
            )
            reduce_portion_factors.append(0.5)
        if (
            daily_context.daily_added_sugar_limit_g is not None
            and added_sugar is not None
            and added_sugar > 0.30 * daily_context.daily_added_sugar_limit_g
        ):
            caution_reasons.append(
                f"Added sugars ({added_sugar:.1f} g) represent a large share of your supplied "
                f"daily limit ({daily_context.daily_added_sugar_limit_g:.1f} g)."
            )
            reduce_portion_factors.append(0.5)
        if (
            daily_context.daily_sodium_limit_mg is not None
            and sodium is not None
            and sodium > 0.25 * daily_context.daily_sodium_limit_mg
        ):
            caution_reasons.append(
                f"Sodium ({sodium:.0f} mg) represents >25% of your supplied daily limit "
                f"({daily_context.daily_sodium_limit_mg:.0f} mg)."
            )
            reduce_portion_factors.append(0.5)
        if (
            daily_context.daily_saturated_fat_limit_g is not None
            and sat_fat is not None
            and sat_fat > 0.25 * daily_context.daily_saturated_fat_limit_g
        ):
            caution_reasons.append(
                f"Saturated fat ({sat_fat:.1f} g) represents >25% of your supplied daily limit "
                f"({daily_context.daily_saturated_fat_limit_g:.1f} g)."
            )
            reduce_portion_factors.append(0.5)

    # Also check missing goal-required nutrients (cannot claim full suitability if goal couldn't be evaluated).
    if assessment.nutritional_goal_finding.status != "Evaluated" and goal_name:
        caution_reasons.append(
            f"Could not fully evaluate your '{goal_name}' goal because specific nutrition fields were missing."
        )

    if nutrition_facts.value_basis in ("per_100g", "per_100ml") and (
        parsed_ss is None
        or (nutrition_facts.value_basis == "per_100g" and parsed_ss.grams is None)
        or (nutrition_facts.value_basis == "per_100ml" and parsed_ss.milliliters is None)
    ):
        caution_reasons.append(
            f"Label reports values {nutrition_facts.value_basis.replace('_', ' ')} without a package "
            "serving weight; using a general reference portion."
        )

    if not nutrition_facts.is_confirmed:
        source_code = getattr(assessment, "data_source", "image_ocr")
        if source_code == "product_dataset":
            verification_concerns.append(
                "Nutrition values are from the Open Food Facts dataset and have not yet been manually verified against the physical label."
            )
        elif source_code == "manual_text":
            verification_concerns.append(
                "Nutrition values were manually entered and have not yet been confirmed."
            )
        else:
            verification_concerns.append(
                "Nutrition values are from OCR extraction and have not yet been manually confirmed."
            )

    portion_multiplier = min(reduce_portion_factors) if reduce_portion_factors else 1.0
    total_factor = base_scale * portion_multiplier
    suggested_nutrients = _scale_nutrients(nutrition_facts, total_factor)
    suggested_qty_text = _format_suggested_quantity(
        portion_multiplier=portion_multiplier,
        facts=nutrition_facts,
        parsed_ss=parsed_ss,
        base_desc=base_desc,
    )

    if caution_reasons or assessment.nutritional_goal_finding.requires_caution:
        decision = DECISION_PORTION_CAUTION
        can_consume = "Yes, with Portion Caution"
        reasoning.extend(caution_reasons)
    else:
        decision = DECISION_SUITABLE
        can_consume = "Yes (General Portion Guidance)"
        reasoning.append(
            "No registered allergy or dietary conflicts were detected, and available "
            "nutrient levels for the suggested portion align with your profile."
        )

    if portion_multiplier < 1.0:
        reasoning.append(
            f"Suggested moderating the label serving to {suggested_qty_text} to reduce "
            "intake of elevated sugar, sodium, saturated/trans fat, or calories."
        )
    else:
        reasoning.append(
            f"Suggested portion: {suggested_qty_text} based on the label's "
            f"{nutrition_facts.value_basis.replace('_', ' ')} nutrition data."
        )

    if not has_daily_targets:
        reasoning.append(
            "Daily calorie and nutrient requirements are not configured in your profile, "
            "so this portion is a general label-based suggestion rather than a personalized safe limit."
        )

    if not nutritional_considerations:
        nutritional_considerations.append(
            "Limited nutrient fields were provided; review the nutrition table for missing items."
        )

    return ConsumptionRecommendation(
        decision=decision,
        can_consume=can_consume,
        suggested_quantity=suggested_qty_text,
        quantity_guidance_type=guidance_type,
        portion_multiplier=portion_multiplier,
        calories_for_suggested_quantity=suggested_nutrients["calories"],
        suggested_nutrients=suggested_nutrients,
        nutritional_considerations=tuple(dict.fromkeys(nutritional_considerations)),
        allergy_and_dietary_warnings=tuple(allergy_warnings),
        verification_concerns=tuple(dict.fromkeys(verification_concerns)),
        goal_and_preference_impact=tuple(goal_impact),
        reasoning=tuple(dict.fromkeys(reasoning)),
        confirmed_nutrition_summary=confirmed_summary,
    )
