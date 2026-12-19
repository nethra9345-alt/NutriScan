"""Structured Nutrition Facts extraction from PaddleOCR results.

Reuses OCR bounding-box lines from ``ocr_processor`` (without re-running
PaddleOCR) to isolate the Nutrition Facts panel, separate per-serving vs
per-100g columns, distinguish Total vs Added Sugars and Total vs Saturated/Trans
Fat, and avoid fabricating missing values.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

from assessment import NutritionFacts
from ocr_processor import OCRLine, OCRResult

NUTRIENT_FIELD_ORDER: tuple[str, ...] = (
    "calories",
    "total_fat",
    "saturated_fat",
    "trans_fat",
    "cholesterol",
    "sodium",
    "total_carbohydrates",
    "dietary_fiber",
    "total_sugars",
    "added_sugars",
    "protein",
)

NUTRIENT_DISPLAY_LABELS: dict[str, str] = {
    "calories": "Calories",
    "total_fat": "Total Fat",
    "saturated_fat": "Saturated Fat",
    "trans_fat": "Trans Fat",
    "cholesterol": "Cholesterol",
    "sodium": "Sodium",
    "total_carbohydrates": "Total Carbohydrates",
    "dietary_fiber": "Dietary Fiber",
    "total_sugars": "Total Sugars",
    "added_sugars": "Added Sugars",
    "protein": "Protein",
}

DEFAULT_NUTRIENT_UNITS: dict[str, str] = {
    "calories": "kcal",
    "total_fat": "g",
    "saturated_fat": "g",
    "trans_fat": "g",
    "cholesterol": "mg",
    "sodium": "mg",
    "total_carbohydrates": "g",
    "dietary_fiber": "g",
    "total_sugars": "g",
    "added_sugars": "g",
    "protein": "g",
}

LOW_CONFIDENCE_THRESHOLD: float = 0.65

_NUTRITION_HEADING_ANCHOR_RE = re.compile(
    r"\b(?:nutrition(?:al)?\s*(?:facts|information|profile|values?)|typical\s+values|amount\s+per\s+serving)\b",
    re.IGNORECASE,
)
_NUTRITION_ANCHOR_RE = re.compile(
    r"\b(?:nutrition(?:al)?\s*(?:facts|information|profile|values?)|typical\s+values|amount\s+per\s+serving|(?:serving|serve)\s+size)\b",
    re.IGNORECASE,
)
_NUTRITION_STOP_RE = re.compile(
    r"^\s*(?:ingredients?|ingredient\s+list|contains\s*:|distributed\s+by|"
    r"manufactured\s+(?:by|for)|allergen\s+information)\b",
    re.IGNORECASE,
)
_SERVINGS_PER_CONTAINER_RE = re.compile(
    r"\b(\d+(?:\.\d+)?|about\s+\d+(?:\.\d+)?)\s*servings?\s+per\s+(?:container|pack|package)\b"
    r"|\bservings?\s+per\s+(?:container|pack|package)\s*[:\-]?\s*(about\s+\d+(?:\.\d+)?|\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_SERVING_SIZE_RE = re.compile(
    r"\b(?:serving|serve)\s+size\b\s*[:\-]?\s*(.*)$",
    re.IGNORECASE,
)
_PERCENT_RDA_HEADER_RE = re.compile(
    r"(?:%|percent)\s*(?:rda|dv|daily\s+value|guideline)(?:\s+per\s+(?:serve|serving|portion))?",
    re.IGNORECASE,
)
_HEADER_SERVE_WEIGHT_RE = re.compile(
    r"\b(?:per\s+(?:serve|serving)|(?:serve|serving)\s+size)\s*\(\s*(\d+(?:\.\d+)?\s*(?:g|mg|ml|l))\s*\)",
    re.IGNORECASE,
)
_PER_SERVING_HEADER_RE = re.compile(
    r"\b(?:per\s+serving|per\s+serve|amount\s+per\s+serving|per\s+portion)\b",
    re.IGNORECASE,
)
_PER_100G_HEADER_RE = re.compile(
    r"\bper\s+100\s*(g|ml)\b",
    re.IGNORECASE,
)
_PER_CONTAINER_HEADER_RE = re.compile(
    r"\bper\s+(?:container|pack|package)\b",
    re.IGNORECASE,
)

# Numeric token with optional unit, explicitly NOT followed by optional whitespace + '%'.
_VALUE_UNIT_RE = re.compile(
    r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*(kcal|cal|kj|mcg|µg|mg|g)?(?![a-z0-9%])",
    re.IGNORECASE,
)
_APPROX_LESS_THAN_RE = re.compile(
    r"(?:<\s*\d+(?:\.\d+)?|less\s+than\s+\d+(?:\.\d+)?)\s*(kcal|cal|kj|mg|g)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NutrientValue:
    """Single extracted nutrition metric with unit and OCR confidence metadata."""

    name: str
    label: str
    value: float | None
    unit: str
    raw_text: str = ""
    ocr_confidence: float | None = None
    uncertain: bool = False


@dataclass(frozen=True)
class NutritionExtractionResult:
    """Structured Nutrition Facts extracted from a food-label OCR pass."""

    nutrition_section_found: bool
    value_basis: str
    serving_size: str | None
    serving_size_confidence: float | None
    servings_per_container: str | None
    nutrients: dict[str, NutrientValue]
    raw_nutrition_text: str
    warnings: tuple[str, ...]

    def to_nutrition_facts(self, confirmed: bool = False) -> NutritionFacts:
        """Convert extracted values into ``assessment.NutritionFacts``."""
        units: dict[str, str] = {}
        for key, item in self.nutrients.items():
            if item.value is not None and item.unit:
                units[key] = item.unit

        calories_val = _convert_energy_to_kcal(self.nutrients["calories"])
        sodium_val = _convert_mass_to_mg(self.nutrients["sodium"])
        chol_val = _convert_mass_to_mg(self.nutrients["cholesterol"])

        return NutritionFacts(
            serving_size=self.serving_size,
            calories=calories_val,
            total_fat_g=_convert_mass_to_g(self.nutrients["total_fat"]),
            saturated_fat_g=_convert_mass_to_g(self.nutrients["saturated_fat"]),
            trans_fat_g=_convert_mass_to_g(self.nutrients["trans_fat"]),
            cholesterol_mg=chol_val,
            sodium_mg=sodium_val,
            total_carbohydrates_g=_convert_mass_to_g(
                self.nutrients["total_carbohydrates"]
            ),
            fiber_g=_convert_mass_to_g(self.nutrients["dietary_fiber"]),
            total_sugar_g=_convert_mass_to_g(self.nutrients["total_sugars"]),
            added_sugar_g=_convert_mass_to_g(self.nutrients["added_sugars"]),
            protein_g=_convert_mass_to_g(self.nutrients["protein"]),
            value_basis=self.value_basis,
            units=units,
            is_confirmed=confirmed,
            data_source="image_ocr",
        )


def _convert_energy_to_kcal(item: NutrientValue) -> float | None:
    if item.value is None:
        return None
    unit = item.unit.lower()
    if unit == "kj":
        return round(item.value / 4.184, 1)
    return item.value


def _convert_mass_to_g(item: NutrientValue) -> float | None:
    if item.value is None:
        return None
    unit = item.unit.lower()
    if unit == "mg":
        return round(item.value / 1000.0, 4)
    return item.value


def _convert_mass_to_mg(item: NutrientValue) -> float | None:
    if item.value is None:
        return None
    unit = item.unit.lower()
    if unit == "g":
        return round(item.value * 1000.0, 2)
    return item.value


def _empty_nutrients() -> dict[str, NutrientValue]:
    return {
        key: NutrientValue(
            name=key,
            label=NUTRIENT_DISPLAY_LABELS[key],
            value=None,
            unit=DEFAULT_NUTRIENT_UNITS[key],
            raw_text="",
            ocr_confidence=None,
            uncertain=False,
        )
        for key in NUTRIENT_FIELD_ORDER
    }


def _estimate_line_height(ocr_lines: Sequence[OCRLine]) -> float:
    heights = sorted(item.height for item in ocr_lines if item.height > 1.0)
    if not heights:
        return 20.0
    return float(heights[len(heights) // 2])


def _has_spatial_boxes(ocr_lines: Sequence[OCRLine]) -> bool:
    return any(item.x_max > item.x_min and item.y_max > item.y_min for item in ocr_lines)


def _group_rows(
    ocr_lines: Sequence[OCRLine],
    line_height: float,
) -> list[list[OCRLine]]:
    if not ocr_lines:
        return []
    row_tol = max(8.0, 0.65 * line_height)
    ordered = sorted(ocr_lines, key=lambda item: (item.y_center, item.x_min))

    rows: list[list[OCRLine]] = []
    current_row: list[OCRLine] = [ordered[0]]
    current_y = ordered[0].y_center

    for item in ordered[1:]:
        if abs(item.y_center - current_y) <= row_tol:
            current_row.append(item)
            current_y = sum(box.y_center for box in current_row) / len(current_row)
        else:
            current_row.sort(key=lambda box: box.x_min)
            rows.append(current_row)
            current_row = [item]
            current_y = item.y_center

    current_row.sort(key=lambda box: box.x_min)
    rows.append(current_row)
    return rows


def _select_nutrition_region_rows(ocr_lines: Sequence[OCRLine]) -> list[list[OCRLine]]:
    """Isolate horizontal rows belonging to the Nutrition Facts spatial region."""
    if not ocr_lines:
        return []

    if not _has_spatial_boxes(ocr_lines):
        # Fallback for plain-line inputs without bounding boxes.
        return [[item] for item in ocr_lines]

    line_h = _estimate_line_height(ocr_lines)
    rows = _group_rows(ocr_lines, line_h)

    anchor_row_idx: int | None = None
    anchor_box: OCRLine | None = None
    anchor_pos: int = 0
    for pattern in (_NUTRITION_HEADING_ANCHOR_RE, _NUTRITION_ANCHOR_RE):
        for r_idx, row in enumerate(rows):
            for c_idx, box in enumerate(row):
                if pattern.search(box.text):
                    anchor_row_idx = r_idx
                    anchor_box = box
                    anchor_pos = c_idx
                    break
            if anchor_row_idx is not None:
                break
        if anchor_row_idx is not None:
            break

    if anchor_row_idx is None or anchor_box is None:
        return []

    gutter_thresh = max(24.0, 1.4 * line_h)
    anchor_row = rows[anchor_row_idx]

    left_edges: list[float] = []
    right_edges: list[float] = []
    nut_left_edges: list[float] = [anchor_box.x_min]
    nut_right_edges: list[float] = [anchor_box.x_max]

    if anchor_pos > 0:
        prev_box = anchor_row[anchor_pos - 1]
        if anchor_box.x_min - prev_box.x_max > 0.5 * line_h:
            left_edges.append(prev_box.x_max)

    col_x_min = anchor_box.x_min
    col_x_max = anchor_box.x_max
    anchor_boxes: list[OCRLine] = [anchor_box]
    prev_x_max = anchor_box.x_max
    for box in anchor_row[anchor_pos + 1 :]:
        if box.x_min - prev_x_max > max(45.0, 2.2 * line_h):
            right_edges.append(box.x_min)
            break
        anchor_boxes.append(box)
        col_x_max = max(col_x_max, box.x_max)
        nut_right_edges.append(box.x_max)
        prev_x_max = box.x_max

    for row in rows[anchor_row_idx + 1 :]:
        if len(row) < 2:
            continue
        for left_box, right_box in zip(row, row[1:]):
            gap = right_box.x_min - left_box.x_max
            if gap <= gutter_thresh:
                continue
            if (
                left_box.x_max < anchor_box.x_min - 0.3 * line_h
                and right_box.x_max >= anchor_box.x_min
            ):
                left_edges.append(left_box.x_max)
                nut_left_edges.append(right_box.x_min)
            elif (
                left_box.x_min <= col_x_max + 1.5 * line_h
                and right_box.x_min > col_x_max - 0.3 * line_h
                and (
                    "ingredient" in right_box.text.lower()
                    or "contains:" in right_box.text.lower()
                    or "," in right_box.text
                )
            ):
                right_edges.append(right_box.x_min)
                nut_right_edges.append(left_box.x_max)

    left_barrier = (
        (max(left_edges) + min(nut_left_edges)) / 2.0
        if left_edges and max(left_edges) < min(nut_left_edges)
        else (max(left_edges) + anchor_box.x_min) / 2.0
        if left_edges
        else None
    )
    right_barrier = (
        (max(nut_right_edges) + min(right_edges)) / 2.0
        if right_edges and max(nut_right_edges) < min(right_edges)
        else (col_x_max + min(right_edges)) / 2.0
        if right_edges
        else None
    )

    selected_rows: list[list[OCRLine]] = [anchor_boxes]
    last_y_max = max(b.y_max for b in anchor_boxes)

    for row in rows[anchor_row_idx + 1 :]:
        candidates: list[OCRLine] = []
        for box in row:
            if left_barrier is not None and box.x_center < left_barrier:
                continue
            if right_barrier is not None and box.x_center > right_barrier:
                continue
            # Avoid clipping narrow/centered table headings when no opposing column barrier exists,
            # while still excluding obvious opposing Ingredients/Allergen column fragments.
            looks_like_opposing_ingredients = (
                box.x_min > col_x_max + max(45.0, 2.5 * line_h)
                and (
                    "ingredient" in box.text.lower()
                    or "contains:" in box.text.lower()
                    or ("," in box.text and not re.search(r"\d", box.text))
                )
            )
            if looks_like_opposing_ingredients:
                continue
            overlaps = (
                box.x_max >= col_x_min - max(180.0, 10.0 * line_h)
                and box.x_min <= col_x_max + max(320.0, 18.0 * line_h)
            )
            if left_barrier is not None or right_barrier is not None or overlaps:
                candidates.append(box)

        if not candidates:
            continue

        row_y_min = min(b.y_min for b in candidates)
        if row_y_min - last_y_max > max(90.0, 5.0 * line_h):
            break

        joined_row = " ".join(b.text for b in candidates)
        if _NUTRITION_STOP_RE.match(joined_row):
            break

        for box in candidates:
            if left_barrier is None or box.x_min >= left_barrier:
                col_x_min = min(col_x_min, box.x_min)
            if right_barrier is None or box.x_max <= right_barrier:
                col_x_max = max(col_x_max, box.x_max)

        last_y_max = max(last_y_max, max(b.y_max for b in candidates))
        selected_rows.append(candidates)

    return selected_rows


def _detect_dual_column_filter(
    rows: Sequence[Sequence[OCRLine]],
) -> tuple[str, float | None, float | None]:
    """Detect whether the table has dual ``per_serving`` vs ``per_100g`` columns."""
    basis, preferred_x, excluded_x, _ = _detect_dual_column_spec(rows)
    return (basis, preferred_x, excluded_x)


def _detect_dual_column_spec(
    rows: Sequence[Sequence[OCRLine]],
) -> tuple[str, float | None, float | None, int | None]:
    """Detect dual-column basis via spatial boxes OR shared header-row column order.

    Returns:
        Tuple of ``(value_basis, preferred_x, excluded_x, text_col_idx)``.
    """
    has_serving_column_marker = False
    has_serving_size_line = False
    per_100_basis: str | None = None

    for row in rows:
        row_text = " ".join(b.text for b in row)
        cleaned_row_text = _PERCENT_RDA_HEADER_RE.sub("", row_text)
        m_serv = _PER_SERVING_HEADER_RE.search(cleaned_row_text)
        if m_serv:
            has_serving_column_marker = True
        if _SERVING_SIZE_RE.search(row_text):
            has_serving_size_line = True
        m100 = _PER_100G_HEADER_RE.search(row_text)
        if m100:
            per_100_basis = "per_100ml" if m100.group(1).lower() == "ml" else "per_100g"
        m_cont = _PER_CONTAINER_HEADER_RE.search(cleaned_row_text)

        # Check for dual columns in separate OCR bounding boxes on the same header row.
        serving_x: float | None = None
        other_x: float | None = None
        for box in row:
            if _PERCENT_RDA_HEADER_RE.search(box.text):
                continue
            if _PER_SERVING_HEADER_RE.search(box.text):
                serving_x = box.x_center
            elif _PER_100G_HEADER_RE.search(box.text) or _PER_CONTAINER_HEADER_RE.search(
                box.text
            ):
                other_x = box.x_center
        if serving_x is not None and other_x is not None and abs(serving_x - other_x) > 20.0:
            return ("per_serving", serving_x, other_x, None)

        # Fallback: both column headers merged into one OCR box on the same row.
        other_match = m100 or m_cont
        if m_serv is not None and other_match is not None and not _SERVING_SIZE_RE.search(row_text):
            m100_clean = _PER_100G_HEADER_RE.search(cleaned_row_text)
            other_clean = m100_clean or m_cont
            if other_clean is not None:
                text_col_idx = 1 if other_clean.start() < m_serv.start() else 0
                return ("per_serving", None, None, text_col_idx)

    if per_100_basis and has_serving_column_marker:
        # Both column headers exist on separate rows without dual-column separation -> ambiguous.
        return ("unknown", None, None, None)
    if per_100_basis:
        # Serving Size metadata or % RDA columns alone must never override a Per 100g/100ml table.
        return (per_100_basis, None, None, None)
    if has_serving_column_marker or has_serving_size_line:
        return ("per_serving", None, None, None)
    return ("unknown", None, None, None)


def _select_text_column_in_row(row_text: str, col_idx: int | None) -> str:
    """When two column headers share a single line, keep the value for ``col_idx``."""
    if col_idx is None or _SERVING_SIZE_RE.search(row_text) or _SERVINGS_PER_CONTAINER_RE.search(row_text):
        return row_text
    # Match candidate nutrient values (ignore '%' values even when separated by whitespace).
    matches = [
        m
        for m in _VALUE_UNIT_RE.finditer(row_text)
        if not re.match(r"\s*%", row_text[m.end() :])
    ]
    if len(matches) < 2:
        return row_text
    # Pick the last two value tokens (e.g., Per 100g & Per Serving) and preserve prefix + chosen token.
    pair = matches[-2:]
    chosen = pair[col_idx] if 0 <= col_idx < len(pair) else pair[0]
    prefix = row_text[: pair[0].start()].rstrip()
    return f"{prefix} {chosen.group(0)}".strip()


def _filter_row_boxes(
    row: Sequence[OCRLine],
    preferred_x: float | None,
    excluded_x: float | None,
) -> list[OCRLine]:
    """Keep boxes belonging to the target basis column when dual columns exist."""
    if preferred_x is None or excluded_x is None:
        return list(row)
    min_col_x = min(preferred_x, excluded_x)
    filtered: list[OCRLine] = []
    for box in row:
        # Keep left-aligned nutrient names; filter numeric column boxes closer to excluded_x.
        if box.x_center >= min_col_x - 15.0:
            if abs(box.x_center - excluded_x) < abs(box.x_center - preferred_x):
                continue
        filtered.append(box)
    return filtered


def _extract_numeric_after_label(
    text: str,
    allowed_units: tuple[str, ...],
    default_unit: str,
) -> tuple[float | None, str, str, bool]:
    """Extract numeric value and unit from a fragment, flagging ambiguous dual values."""
    # Check for non-numeric approximations like '<1g' or 'less than 1g' first.
    approx_match = _APPROX_LESS_THAN_RE.search(text)
    if approx_match:
        unit = (approx_match.group(1) or default_unit).lower()
        if unit == "cal":
            unit = "kcal"
        return (None, unit, approx_match.group(0).strip(), True)

    candidates: list[tuple[float, str, str]] = []
    for match in _VALUE_UNIT_RE.finditer(text):
        if re.match(r"\s*%", text[match.end() :]):
            continue
        val_str = match.group(1)
        raw_unit = (match.group(2) or "").lower()
        if raw_unit == "cal":
            raw_unit = "kcal"
        if raw_unit and raw_unit not in allowed_units:
            continue
        chosen_unit = raw_unit if raw_unit else default_unit
        candidates.append((float(val_str), chosen_unit, match.group(0).strip()))

    if not candidates:
        return (None, default_unit, "", False)

    # Reject silently picking one value when a single-column row displays conflicting numbers
    # (e.g., "14.9g OR 7.6g" or "14.9g / 7.6g").
    same_unit_vals = {val for val, u, _ in candidates if u == candidates[0][1]}
    if len(candidates) >= 2 and len(same_unit_vals) >= 2:
        return (
            None,
            candidates[0][1],
            f"{candidates[0][2]} vs {candidates[1][2]}",
            True,
        )

    val, unit, raw_snip = candidates[0]
    return (val, unit, raw_snip, False)


def _row_confidence(row: Sequence[OCRLine]) -> float | None:
    confs = [b.confidence for b in row if b.confidence is not None]
    if not confs:
        return None
    return float(min(confs))


def extract_nutrition_from_lines(
    ocr_lines: Sequence[OCRLine | str],
) -> NutritionExtractionResult:
    """Extract structured Nutrition Facts from existing OCR lines or plain text lines."""
    normalized_lines = [
        item if isinstance(item, OCRLine) else OCRLine(text=str(item), confidence=1.0)
        for item in ocr_lines
        if (item.text if isinstance(item, OCRLine) else str(item)).strip()
    ]

    nutrients = _empty_nutrients()
    if not normalized_lines:
        return NutritionExtractionResult(
            nutrition_section_found=False,
            value_basis="unknown",
            serving_size=None,
            serving_size_confidence=None,
            servings_per_container=None,
            nutrients=nutrients,
            raw_nutrition_text="",
            warnings=("No OCR text lines available for Nutrition Facts extraction.",),
        )

    rows = _select_nutrition_region_rows(normalized_lines)
    if not rows:
        # Check if plain lines contain nutrition keywords without an explicit header.
        has_any_nutrition = any(
            re.search(r"\b(?:calories|total\s+fat|sodium|protein|total\s+sugars?)\b", x.text, re.I)
            for x in normalized_lines
        )
        if not has_any_nutrition:
            return NutritionExtractionResult(
                nutrition_section_found=False,
                value_basis="unknown",
                serving_size=None,
                serving_size_confidence=None,
                servings_per_container=None,
                nutrients=nutrients,
                raw_nutrition_text="",
                warnings=(
                    "No Nutrition Facts panel was detected in the uploaded image. "
                    "You can enter Nutrition Facts manually below if needed.",
                ),
            )
        rows = [[item] for item in normalized_lines]

    value_basis, preferred_x, excluded_x, text_col_idx = _detect_dual_column_spec(rows)

    filtered_rows = [_filter_row_boxes(r, preferred_x, excluded_x) for r in rows]
    row_texts = [
        _select_text_column_in_row(" ".join(b.text for b in r if b.text.strip()).strip(), text_col_idx)
        for r in filtered_rows
    ]
    raw_nutrition_text = "\n".join(t for t in row_texts if t)

    serving_size: str | None = None
    serving_size_conf: float | None = None
    servings_per_container: str | None = None
    warnings: list[str] = []

    for idx, (row_boxes, row_text) in enumerate(zip(filtered_rows, row_texts)):
        if not row_text:
            continue
        conf = _row_confidence(row_boxes)
        low_conf = conf is not None and conf < LOW_CONFIDENCE_THRESHOLD

        # 1. Servings per container (never treat as serving_size)
        spc_match = _SERVINGS_PER_CONTAINER_RE.search(row_text)
        if spc_match and servings_per_container is None:
            servings_per_container = (spc_match.group(1) or spc_match.group(2) or "").strip()
            continue

        # 2. Serving size (including header forms like "Per serve (20g)" / "% RDA per serve (20 g)")
        ss_match = _SERVING_SIZE_RE.search(row_text)
        if ss_match and serving_size is None:
            candidate_ss = ss_match.group(1).strip()
            if not candidate_ss and idx + 1 < len(row_texts):
                next_line = row_texts[idx + 1]
                if not re.search(r"\b(?:amount\s+per\s+serving|calories)\b", next_line, re.I):
                    candidate_ss = next_line.strip()
            if candidate_ss and not _SERVINGS_PER_CONTAINER_RE.search(candidate_ss):
                serving_size = candidate_ss
                serving_size_conf = conf
                if low_conf:
                    warnings.append("Serving size had low OCR confidence; please verify.")
            continue
        if serving_size is None:
            hdr_ss_match = _HEADER_SERVE_WEIGHT_RE.search(row_text)
            if hdr_ss_match:
                serving_size = hdr_ss_match.group(1).strip()
                serving_size_conf = conf

        # 3. Calories / Energy (ignore 'Calories from fat')
        if (
            nutrients["calories"].value is None
            and re.search(r"\b(?:calories|energy)\b", row_text, re.I)
            and not re.search(r"\bcalories\s+from\s+fat\b", row_text, re.I)
        ):
            # Prefer kcal if both kJ and kcal appear on the same line.
            kcal_match = re.search(r"(\d+(?:\.\d+)?)\s*(kcal|cal)\b", row_text, re.I)
            if kcal_match:
                val, unit, raw_snip, uncertain = (
                    float(kcal_match.group(1)),
                    "kcal",
                    kcal_match.group(0).strip(),
                    False,
                )
            else:
                after_label = re.sub(
                    r"^.*?\b(?:calories|energy)\b\s*[:\-]?\s*", "", row_text, flags=re.I
                )
                val, unit, raw_snip, uncertain = _extract_numeric_after_label(
                    after_label, ("kcal", "kj"), "kcal"
                )
                if val is None and not raw_snip and idx + 1 < len(row_texts):
                    if re.fullmatch(r"\d+(?:\.\d+)?\s*(?:kcal|cal|kj)?", row_texts[idx + 1], re.I):
                        val, unit, raw_snip, uncertain = _extract_numeric_after_label(
                            row_texts[idx + 1], ("kcal", "kj"), "kcal"
                        )
            if val is not None or raw_snip:
                nutrients["calories"] = NutrientValue(
                    name="calories",
                    label=NUTRIENT_DISPLAY_LABELS["calories"],
                    value=val,
                    unit=unit,
                    raw_text=raw_snip,
                    ocr_confidence=conf,
                    uncertain=uncertain or low_conf,
                )

        # 4. Added Sugars (MUST run before Total Sugars so 'Includes Xg Added Sugars' stays separate)
        if nutrients["added_sugars"].value is None and re.search(
            r"\badded\s+sugars?\b", row_text, re.I
        ):
            incl_match = re.search(
                r"\b(?:includes?|incl\.?)\s+(<\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(mg|g)?\s+added\s+sugars?\b",
                row_text,
                re.I,
            )
            if incl_match:
                fragment = f"{incl_match.group(1)}{incl_match.group(2) or ''}"
                val, unit, raw_snip, uncertain = _extract_numeric_after_label(
                    fragment, ("g", "mg"), "g"
                )
            else:
                after = re.sub(r"^.*?\badded\s+sugars?\b\s*[:\-]?\s*", "", row_text, flags=re.I)
                val, unit, raw_snip, uncertain = _extract_numeric_after_label(
                    after, ("g", "mg"), "g"
                )
            if val is not None or raw_snip:
                nutrients["added_sugars"] = NutrientValue(
                    name="added_sugars",
                    label=NUTRIENT_DISPLAY_LABELS["added_sugars"],
                    value=val,
                    unit=unit,
                    raw_text=raw_snip,
                    ocr_confidence=conf,
                    uncertain=uncertain or low_conf,
                )

        # 5. Total Sugars (strip any 'added sugars' tail first so numbers never cross-contaminate)
        sugar_line = re.sub(
            r"\b(?:includes?|incl\.?)?\s*(?:<\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?)?\s*(?:mg|g)?\s*added\s+sugars?.*$",
            "",
            row_text,
            flags=re.I,
        ).strip()
        if nutrients["total_sugars"].value is None and re.search(
            r"(?:\btotal\s+sugars?\b|\bof\s+which\s+sugars?\b|^\s*sugars?\b)",
            sugar_line,
            re.I,
        ):
            after = re.sub(
                r"^.*?\b(?:total\s+sugars?|of\s+which\s+sugars?|sugars?)\b\s*[:\-]?\s*",
                "",
                sugar_line,
                flags=re.I,
            )
            val, unit, raw_snip, uncertain = _extract_numeric_after_label(
                after, ("g", "mg"), "g"
            )
            if val is not None or raw_snip:
                nutrients["total_sugars"] = NutrientValue(
                    name="total_sugars",
                    label=NUTRIENT_DISPLAY_LABELS["total_sugars"],
                    value=val,
                    unit=unit,
                    raw_text=raw_snip,
                    ocr_confidence=conf,
                    uncertain=uncertain or low_conf,
                )

        # 6. Saturated Fat, Trans Fat, and Total Fat (never confuse saturated/trans with total)
        if nutrients["saturated_fat"].value is None and re.search(
            r"\b(?:saturated\s+fat|sat\.?\s*fat|saturates)\b", row_text, re.I
        ):
            after = re.sub(
                r"^.*?\b(?:saturated\s+fat|sat\.?\s*fat|saturates)\b\s*[:\-]?\s*",
                "",
                row_text,
                flags=re.I,
            )
            val, unit, raw_snip, uncertain = _extract_numeric_after_label(
                after, ("g", "mg"), "g"
            )
            if val is not None or raw_snip:
                nutrients["saturated_fat"] = NutrientValue(
                    name="saturated_fat",
                    label=NUTRIENT_DISPLAY_LABELS["saturated_fat"],
                    value=val,
                    unit=unit,
                    raw_text=raw_snip,
                    ocr_confidence=conf,
                    uncertain=uncertain or low_conf,
                )

        if nutrients["trans_fat"].value is None and re.search(
            r"\btrans\s+fat\b", row_text, re.I
        ):
            after = re.sub(r"^.*?\btrans\s+fat\b\s*[:\-]?\s*", "", row_text, flags=re.I)
            val, unit, raw_snip, uncertain = _extract_numeric_after_label(
                after, ("g", "mg"), "g"
            )
            if val is not None or raw_snip:
                nutrients["trans_fat"] = NutrientValue(
                    name="trans_fat",
                    label=NUTRIENT_DISPLAY_LABELS["trans_fat"],
                    value=val,
                    unit=unit,
                    raw_text=raw_snip,
                    ocr_confidence=conf,
                    uncertain=uncertain or low_conf,
                )

        if nutrients["total_fat"].value is None:
            # Strip saturated/trans/poly/mono sub-clauses before checking for Total Fat / Fat.
            total_fat_line = re.sub(
                r"\b(?:saturated\s+fat|sat\.?\s*fat|saturates|trans\s+fat|"
                r"polyunsaturated\s+fat|monounsaturated\s+fat|of\s+which\s+saturates).*$",
                "",
                row_text,
                flags=re.I,
            ).strip()
            if re.search(r"(?:\btotal\s+fat\b|^\s*fat\b)", total_fat_line, re.I) and not re.search(
                r"\bcalories\s+from\b", total_fat_line, re.I
            ):
                after = re.sub(
                    r"^.*?\b(?:total\s+fat|fat)\b\s*[:\-]?\s*", "", total_fat_line, flags=re.I
                )
                val, unit, raw_snip, uncertain = _extract_numeric_after_label(
                    after, ("g", "mg"), "g"
                )
                if val is not None or raw_snip:
                    nutrients["total_fat"] = NutrientValue(
                        name="total_fat",
                        label=NUTRIENT_DISPLAY_LABELS["total_fat"],
                        value=val,
                        unit=unit,
                        raw_text=raw_snip,
                        ocr_confidence=conf,
                        uncertain=uncertain or low_conf,
                    )

        # 7. Cholesterol, Sodium, Total Carbohydrates, Dietary Fiber, Protein
        simple_patterns: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
            ("cholesterol", r"\bcholesterol\b", ("mg", "g"), "mg"),
            ("sodium", r"\bsodium\b", ("mg", "g"), "mg"),
            (
                "total_carbohydrates",
                r"(?:\btotal\s+carb(?:ohydrate)?s?\b|^\s*carb(?:ohydrate)?s?\b)",
                ("g", "mg"),
                "g",
            ),
            ("dietary_fiber", r"\b(?:dietary\s+fi[bp](?:er|re)|fi[bp](?:er|re))\b", ("g", "mg"), "g"),
            ("protein", r"\bprotein\b", ("g", "mg"), "g"),
        )
        for field_key, pat, allowed_units, default_unit in simple_patterns:
            if nutrients[field_key].value is not None:
                continue
            if re.search(pat, row_text, re.I):
                after = re.sub(rf"^.*?{pat}\s*[:\-]?\s*", "", row_text, flags=re.I)
                val, unit, raw_snip, uncertain = _extract_numeric_after_label(
                    after, allowed_units, default_unit
                )
                if val is not None or raw_snip:
                    nutrients[field_key] = NutrientValue(
                        name=field_key,
                        label=NUTRIENT_DISPLAY_LABELS[field_key],
                        value=val,
                        unit=unit,
                        raw_text=raw_snip,
                        ocr_confidence=conf,
                        uncertain=uncertain or low_conf,
                    )

    uncertain_fields = [
        item.label for item in nutrients.values() if item.uncertain
    ]
    if uncertain_fields:
        warnings.append(
            "Uncertain or approximate OCR values detected for: "
            + ", ".join(uncertain_fields)
            + ". Please review and confirm before assessment."
        )

    if value_basis in ("per_100g", "per_100ml"):
        warnings.append(
            f"Nutrition values appear to be reported {value_basis.replace('_', ' ')} rather than per serving."
        )
    elif value_basis == "unknown":
        warnings.append(
            "Could not confirm whether nutrition values are per serving or per 100g; please verify."
        )

    return NutritionExtractionResult(
        nutrition_section_found=True,
        value_basis=value_basis,
        serving_size=serving_size,
        serving_size_confidence=serving_size_conf,
        servings_per_container=servings_per_container,
        nutrients=nutrients,
        raw_nutrition_text=raw_nutrition_text,
        warnings=tuple(warnings),
    )


def extract_nutrition_from_ocr(ocr_result: OCRResult) -> NutritionExtractionResult:
    """Extract structured Nutrition Facts by reusing an existing ``OCRResult``."""
    if ocr_result.ocr_lines:
        return extract_nutrition_from_lines(ocr_result.ocr_lines)
    if ocr_result.raw_text.strip():
        return extract_nutrition_from_lines(ocr_result.raw_text.splitlines())
    return extract_nutrition_from_lines(())
