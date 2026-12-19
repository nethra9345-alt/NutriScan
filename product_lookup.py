"""Product-name and brand-based lookup over the Open Food Facts India dataset.

Loads ``nutriscan_india_products_complete.csv`` read-only without modifying
dataset records or inventing missing fields. Applies case-insensitive,
whitespace/punctuation-normalized lookup in three explicit tiers:
1. Exact product / brand / barcode match.
2. Normalized substring and multi-token partial match.
3. Secondary fuzzy similarity match (never auto-selected without user confirmation).
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import html
import os
from pathlib import Path
import re
from typing import Any

import pandas as pd

from assessment import NutritionFacts

DEFAULT_DATASET_PATH: Path = (
    Path(__file__).resolve().parent / "data" / "nutriscan_india_products_complete.csv"
)

DATASET_SOURCE_NAME = "Dataset"
DATASET_SOURCE_LABEL = "Dataset (Open Food Facts India — nutriscan_india_products_complete.csv)"

_REQUIRED_COLUMNS: tuple[str, ...] = (
    "code",
    "product_name",
    "brands",
    "categories",
    "ingredients_text",
    "image_url",
    "quantity",
    "serving_size",
    "allergens",
    "allergens_en",
    "traces",
    "traces_en",
    "additives_n",
    "additives",
    "additives_tags",
    "additives_en",
    "energy-kj_100g",
    "energy-kcal_100g",
    "fat_100g",
    "saturated-fat_100g",
    "trans-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "added-sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "sodium_100g",
    "nutrition_available",
)

_NUTRIENT_PRESENCE_COLS: tuple[str, ...] = (
    "energy-kcal_100g",
    "energy-kj_100g",
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "added-sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "sodium_100g",
)


class DatasetLoadError(RuntimeError):
    """Raised when the Open Food Facts India product dataset cannot be loaded."""


def normalize_lookup_text(text: Any) -> str:
    """Normalize text for lookup: lowercase, strip punctuation, collapse whitespace."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    raw = str(text).strip().lower()
    if raw in {"nan", "none"}:
        return ""
    raw = re.sub(r"['’`]", "", raw)
    cleaned = re.sub(r"[^\w\s]", " ", raw)
    return re.sub(r"\s+", " ", cleaned).strip()


_PLACEHOLDER_ING_VALUES: frozenset[str] = frozenset(
    {"", "na", "n/a", "none", "null", "unknown", "unavailable", "nil", "-", "--", "not available"}
)

_PROMO_URL_CONTACT_RE = re.compile(
    r"(?:https?://|www\.|[a-z0-9\-]+\.(?:com|in|org|net|co\.in)\b|"
    r"\b(?:facebook|instagram|twitter|youtube|linkedin|whatsapp|find\s+us\s+on|"
    r"follow\s+us|connect\s+with\s+us|visit\s+us|customer\s+care|consumer\s+care|"
    r"toll\s+free|helpline|mrp\s*:|qr\s+code|barcode\s+formats|all\s+rights\s+reserved|"
    r"email\s*:)\b|@)",
    re.IGNORECASE,
)

_MARKETING_SLOGAN_RE = re.compile(
    r"\b(?:100%\s+natural\s*(?:&|and)?\s*delicious|made\s+with\s+love|"
    r"crunchy\s+(?:and\s+)?tasty|verified\s+environment|best\s+before|"
    r"store\s+in\s+a\s+cool|keep\s+refrigerated|for\s+more\s+details|learn\s+more|"
    r"manufactured\s+(?:by|for)\s+[a-z\s]+private\s+limited$)\b",
    re.IGNORECASE,
)

_FOOD_HINT_RE = re.compile(
    r"\b(?:water|sugar|salt|iodised\s+salt|flour|wheat|maida|rice|corn|maize|starch|"
    r"potato|potatoes|milk|dairy|butter|ghee|cream|whey|casein|oil|palmolein|"
    r"sunflower|palm|soy|soya|lecithin|cocoa|chocolate|oats|barley|malt|honey|"
    r"glucose|fructose|syrup|acid|citric|malic|acetic|vinegar|spice|spices|"
    r"condiments|onion|garlic|tomato|chilli|pepper|turmeric|yeast|baking|"
    r"bicarbonate|preservative|stabilizer|emulsifier|thickener|sweetener|sucralose|"
    r"aspartame|benzoate|sorbate|xanthan|guar|pectin|gelatin|egg|peanut|peanuts|"
    r"almond|almonds|cashew|walnut|sesame|mustard|flavour|flavor|seasoning|fruit|juice)\b",
    re.IGNORECASE,
)

_ADDITIVE_ONLY_NOISE_TOKENS: frozenset[str] = frozenset(
    {
        "additive",
        "additives",
        "ins",
        "contains",
        "and",
        "or",
        "number",
        "numbers",
        "code",
        "codes",
        "preservative",
        "preservatives",
        "emulsifier",
        "emulsifiers",
        "stabilizer",
        "stabilizers",
        "thickener",
        "thickeners",
        "acidity",
        "regulator",
        "regulators",
        "antioxidant",
        "antioxidants",
        "colour",
        "color",
        "colours",
        "colors",
        "sweetener",
        "sweeteners",
    }
)


def validate_ingredient_text(text: Any) -> tuple[bool, str]:
    """Strictly validate that text represents a plausible food ingredient list.

    Rejects promotional copy, URLs/social links, numeric barcodes, manufacturer
    contact strings, marketing slogans, and additive-code-only metadata while
    preserving genuine ingredient lists (with INS numbers, percentages, and
    nested parentheses).
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return (False, "Ingredient text is missing.")

    raw = re.sub(r"\s+", " ", str(text)).strip()
    if not raw or raw.lower() in _PLACEHOLDER_ING_VALUES:
        return (False, "Ingredient text is unavailable or empty.")

    # Reject barcode-only / numeric strings (e.g., "8 901491 101820").
    compact_num = re.sub(r"[\s\-_.]", "", raw)
    if re.fullmatch(r"\d+", compact_num):
        return (False, "Barcode or numeric-only text is not a valid ingredient list.")

    alpha_words = re.findall(r"[A-Za-z]{2,}", raw)
    if not alpha_words:
        return (False, "No readable ingredient words were found.")

    tokens = raw.split()
    digit_tokens = [t for t in tokens if re.fullmatch(r"\d+", re.sub(r"[^\w]", "", t))]
    if digit_tokens and len(digit_tokens) / max(1, len(tokens)) >= 0.40 and "," not in raw:
        return (False, "Barcode or numeric packaging codes are not a valid ingredient list.")

    # Isolate potential culinary prefix before trailing promotional/contact footers.
    promo_match = _PROMO_URL_CONTACT_RE.search(raw)
    if promo_match:
        prefix = raw[: promo_match.start()].strip(" :;,-.")
        prefix_alpha = re.findall(r"[A-Za-z]{2,}", prefix)
        prefix_segments = [s.strip() for s in re.split(r"[,;]", prefix) if len(re.findall(r"[A-Za-z]{2,}", s)) >= 1]
        has_structured_prefix = (
            len(prefix_segments) >= 2
            and len(prefix_alpha) >= 4
            and bool(_FOOD_HINT_RE.search(prefix))
        )
        if not has_structured_prefix:
            return (
                False,
                "Promotional text, URLs, social media links, or barcode details are not a valid ingredient list.",
            )

    if _MARKETING_SLOGAN_RE.search(raw):
        segments = [s.strip() for s in re.split(r"[,;]", raw) if len(re.findall(r"[A-Za-z]{2,}", s)) >= 1]
        if len(segments) < 2 and not re.search(r"^\s*ingredients?\s*[:\-]", raw, re.I):
            return (
                False,
                "Marketing slogan or packaging storage text is not a valid ingredient list.",
            )

    # Reject additive-code-only metadata like "E322i, E500ii" or "INS 330, INS 202".
    stripped_no_codes = re.sub(r"\b(?:ins\s*\d{3,4}[a-z]?|e\s*\d{3,4}[a-z]{0,2}|\d{3,4}[a-z]?)\b", " ", raw, flags=re.I)
    remaining_alpha = [
        w.lower()
        for w in re.findall(r"[A-Za-z]{2,}", stripped_no_codes)
        if w.lower() not in _ADDITIVE_ONLY_NOISE_TOKENS
    ]
    if not remaining_alpha:
        return (
            False,
            "Additive codes or metadata alone do not constitute a food ingredient list.",
        )

    # Reject OCR-noise-dominated text or severely truncated dangling fragments.
    noise_tokens = [
        t
        for t in tokens
        if re.search(r"[@#$^*~=_|<>]", t)
        or (len(re.sub(r"[^\w]", "", t)) == 1 and re.sub(r"[^\w]", "", t).isalpha() and t.lower() not in {"a", "i", "e"})
    ]
    if tokens and len(noise_tokens) / len(tokens) >= 0.35:
        return (
            False,
            "Ingredient text appears dominated by OCR noise or unreadable symbols.",
        )

    raw_comma_parts = [part.strip() for part in raw.split(",")]
    if len(raw_comma_parts) >= 2:
        last_chunk = raw_comma_parts[-1].rstrip(".").strip()
        if last_chunk and re.fullmatch(r"[A-Za-z]{1,2}", last_chunk) and last_chunk.lower() not in {"mg", "kg", "ml"}:
            return (
                False,
                "Ingredient text appears truncated at the end and requires manual verification.",
            )
    if re.search(r"\.\.\.\s*$|…\s*$", raw) and len(raw_comma_parts) < 3:
        return (
            False,
            "Ingredient text appears truncated and requires manual verification.",
        )

    # Reject non-ingredient generic packaging / single-word gibberish strings.
    segments = [s.strip() for s in re.split(r"[,;]", raw) if re.findall(r"[A-Za-z]{2,}", s)]
    has_structure = (
        len(segments) >= 2
        or bool(re.search(r"^\s*ingredients?\s*[:\-]", raw, re.I))
        or bool(re.search(r"\(\s*\d+(?:\.\d+)?\s*%?\s*\)", raw))
    )
    if not has_structure:
        if len(alpha_words) < 3 and not _FOOD_HINT_RE.search(raw):
            return (False, "Text does not resemble a structured food ingredient list.")
        if len(alpha_words) >= 3 and not _FOOD_HINT_RE.search(raw):
            return (False, "Text does not contain recognizable food ingredient terms.")
        if len(alpha_words) < 2:
            return (False, "Ingredient text is too incomplete for additive classification.")

    return (True, "")


def _split_normalized_brands(brands_text: Any) -> tuple[str, ...]:
    if brands_text is None or (isinstance(brands_text, float) and pd.isna(brands_text)):
        return ()
    parts = [normalize_lookup_text(p) for p in str(brands_text).split(",")]
    return tuple(p for p in parts if p)


@dataclass(frozen=True)
class ProductRecord:
    """Structured read-only view of an Open Food Facts India product row."""

    code: str
    product_name: str
    brands: str
    categories: str
    quantity: str
    serving_size: str | None
    image_url: str
    ingredients_text: str
    allergens: str
    traces: str
    additives: str
    additives_n: int | None
    nutrition_facts: NutritionFacts | None
    has_ingredients: bool
    has_nutrition: bool
    has_allergen_info: bool
    is_incomplete: bool
    completeness_warnings: tuple[str, ...]
    source: str = DATASET_SOURCE_LABEL
    raw_ingredients_text: str = ""
    ingredients_validation_error: str = ""

    def build_allergen_declaration(self) -> str:
        """Build a transparent allergen/traces string for ``assess_food_product``."""
        parts: list[str] = []
        if self.allergens:
            parts.append(f"CONTAINS (Open Food Facts allergens): {self.allergens}.")
        if self.traces:
            parts.append(f"MAY CONTAIN (Open Food Facts traces): {self.traces}.")
        return " ".join(parts)

    def display_title(self) -> str:
        """Format a readable title combining brand, product name, quantity, and barcode."""
        brand_part = f"{self.brands} — " if self.brands else ""
        qty_part = f" [{self.quantity}]" if self.quantity else ""
        code_part = f" (Barcode: {self.code})" if self.code else ""
        return f"{brand_part}{self.product_name}{qty_part}{code_part}"


@dataclass(frozen=True)
class ProductMatch:
    """Matched dataset product annotated with match tier and confidence metadata."""

    record: ProductRecord
    match_type: str  # "exact" | "approximate" | "partial" | "fuzzy"
    matched_on: str
    similarity_score: float
    is_fuzzy: bool
    variant_verified: bool = True
    variant_warning: str = ""
    matched_attributes: tuple[str, ...] = ()
    unavailable_attributes: tuple[str, ...] = ()
    match_label: str = ""
    barcode_mismatch: bool = False
    rejection_reason: str = ""


@dataclass(frozen=True)
class ProductLookupResult:
    """Structured result from dataset product lookup."""

    product_query: str
    brand_query: str
    matches: tuple[ProductMatch, ...]
    match_tier: str  # "exact" | "partial" | "fuzzy" | "none"
    has_exact_match: bool
    has_fuzzy_only: bool
    is_ambiguous: bool
    duplicate_count: int
    requires_user_confirmation: bool
    message: str
    flavour_query: str = ""
    quantity_query: str = ""
    barcode_query: str = ""


def resolve_dataset_path(dataset_path: str | Path | None = None) -> Path:
    """Locate the Open Food Facts India dataset without touching training CSVs."""
    if dataset_path is not None:
        return Path(dataset_path)

    env_path = os.getenv("NUTRISCAN_PRODUCT_DATASET_PATH", "").strip()
    if env_path:
        return Path(env_path)

    if DEFAULT_DATASET_PATH.exists():
        return DEFAULT_DATASET_PATH

    downloads_fallback = (
        Path.home()
        / "Downloads"
        / "nutriscan_rebuilt_datasets (4)"
        / "nutriscan_india_products_complete.csv"
    )
    if downloads_fallback.exists():
        return downloads_fallback

    return DEFAULT_DATASET_PATH


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    text = html.unescape(str(val))
    text = re.sub(r"\s+", " ", text).strip()
    return "" if text.lower() in {"nan", "none"} else text


def _clean_tag_list(primary: Any, fallback: Any = None) -> str:
    raw = _clean_str(primary) or _clean_str(fallback)
    if not raw:
        return ""
    tokens = [
        re.sub(r"^[a-z]{2}:", "", part.strip()).replace("-", " ")
        for part in raw.split(",")
        if part.strip()
    ]
    deduped: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        low = token.lower()
        if low and low not in seen:
            deduped.append(token)
            seen.add(low)
    return ", ".join(deduped)


def _to_float_or_none(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        num = float(val)
        return None if pd.isna(num) else num
    except (TypeError, ValueError):
        return None


def _to_int_or_none(val: Any) -> int | None:
    fval = _to_float_or_none(val)
    return int(round(fval)) if fval is not None else None


def _add_index_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Attach normalized lookup index columns to a dataset DataFrame."""
    indexed = df.copy()
    for col in ("code", "product_name", "brands", "quantity"):
        if col not in indexed.columns:
            indexed[col] = ""
        indexed[col] = indexed[col].fillna("").astype(str).str.strip()

    indexed["_norm_name"] = indexed["product_name"].map(normalize_lookup_text)
    indexed["_norm_brand"] = indexed["brands"].map(normalize_lookup_text)
    indexed["_norm_code"] = indexed["code"].map(normalize_lookup_text)
    indexed["_norm_qty"] = indexed["quantity"].map(normalize_lookup_text)
    indexed["_brand_parts"] = indexed["brands"].map(_split_normalized_brands)
    indexed["_has_ing"] = (
        indexed.get("ingredients_text", pd.Series("", index=indexed.index))
        .map(lambda x: validate_ingredient_text(x)[0])
    )
    has_nut = pd.Series(False, index=indexed.index)
    for ncol in _NUTRIENT_PRESENCE_COLS:
        if ncol in indexed.columns:
            has_nut = has_nut | indexed[ncol].notna()
    indexed["_has_nut"] = has_nut
    return indexed


def load_product_dataset(dataset_path: str | Path | None = None) -> pd.DataFrame:
    """Load and index the Open Food Facts India dataset read-only."""
    path = resolve_dataset_path(dataset_path)
    if not path.exists():
        raise DatasetLoadError(
            f"Product dataset file not found at '{path}'. Ensure "
            "`nutriscan_india_products_complete.csv` is available."
        )

    try:
        header_cols = set(pd.read_csv(path, nrows=0).columns)
        usecols = [col for col in _REQUIRED_COLUMNS if col in header_cols]
        df = pd.read_csv(
            path,
            usecols=usecols,
            dtype={"code": str},
            low_memory=False,
        )
    except Exception as exc:
        raise DatasetLoadError(f"Failed to load product dataset '{path}': {exc}") from exc

    return _add_index_columns(df)


def _row_to_product_record(row: pd.Series) -> ProductRecord:
    """Convert a dataset row into a structured ``ProductRecord`` without inventing data."""
    code = _clean_str(row.get("code"))
    product_name = _clean_str(row.get("product_name")) or "Unnamed Product"
    brands = _clean_str(row.get("brands"))
    categories = _clean_str(row.get("categories"))
    quantity = _clean_str(row.get("quantity"))
    serving_size = _clean_str(row.get("serving_size")) or None
    image_url = _clean_str(row.get("image_url"))
    raw_ingredients_text = _clean_str(row.get("ingredients_text"))
    ing_valid, ing_invalid_reason = (
        validate_ingredient_text(raw_ingredients_text)
        if raw_ingredients_text
        else (False, "Ingredient text is missing in this dataset record.")
    )
    ingredients_text = raw_ingredients_text if ing_valid else ""

    allergens = _clean_tag_list(row.get("allergens_en"), row.get("allergens"))
    traces = _clean_tag_list(row.get("traces_en"), row.get("traces"))
    additives = _clean_str(row.get("additives_en")) or _clean_tag_list(
        row.get("additives_tags"), row.get("additives")
    )
    additives_n = _to_int_or_none(row.get("additives_n"))

    calories = _to_float_or_none(row.get("energy-kcal_100g"))
    units: dict[str, str] = {}
    if calories is not None:
        units["calories"] = "kcal"
    else:
        kj_val = _to_float_or_none(row.get("energy-kj_100g"))
        if kj_val is not None:
            calories = round(kj_val / 4.184, 1)
            units["calories"] = "kj"

    total_fat = _to_float_or_none(row.get("fat_100g"))
    sat_fat = _to_float_or_none(row.get("saturated-fat_100g"))
    trans_fat = _to_float_or_none(row.get("trans-fat_100g"))
    carbs = _to_float_or_none(row.get("carbohydrates_100g"))
    fiber = _to_float_or_none(row.get("fiber_100g"))
    sugars = _to_float_or_none(row.get("sugars_100g"))
    added_sugars = _to_float_or_none(row.get("added-sugars_100g"))
    protein = _to_float_or_none(row.get("proteins_100g"))

    # In Open Food Facts, sodium_100g is stored in grams per 100g (convert g -> mg).
    sodium_g = _to_float_or_none(row.get("sodium_100g"))
    sodium_mg = round(sodium_g * 1000.0, 2) if sodium_g is not None else None

    for key, val, unit in (
        ("total_fat", total_fat, "g"),
        ("saturated_fat", sat_fat, "g"),
        ("trans_fat", trans_fat, "g"),
        ("total_carbohydrates", carbs, "g"),
        ("dietary_fiber", fiber, "g"),
        ("total_sugars", sugars, "g"),
        ("added_sugars", added_sugars, "g"),
        ("protein", protein, "g"),
        ("sodium", sodium_mg, "mg"),
    ):
        if val is not None:
            units[key] = unit

    raw_nf = NutritionFacts(
        serving_size=serving_size,
        calories=calories,
        total_fat_g=total_fat,
        saturated_fat_g=sat_fat,
        trans_fat_g=trans_fat,
        cholesterol_mg=None,
        sodium_mg=sodium_mg,
        total_carbohydrates_g=carbs,
        fiber_g=fiber,
        total_sugar_g=sugars,
        added_sugar_g=added_sugars,
        protein_g=protein,
        value_basis="per_100g",
        units=units,
        is_confirmed=False,
        data_source="product_dataset",
    )
    has_nutrition = raw_nf.has_any_values()
    nutrition_facts = raw_nf if (has_nutrition or serving_size) else None

    has_ingredients = bool(ing_valid and ingredients_text)
    has_allergen_info = bool(allergens or traces)

    warnings: list[str] = [
        f"Data Source: {DATASET_SOURCE_LABEL}. Product formulations vary by "
        "variant and batch — verify against the physical package."
    ]
    if not has_ingredients:
        if raw_ingredients_text and ing_invalid_reason:
            warnings.append(
                f"Ingredient information unavailable or invalid in the selected dataset record ({ing_invalid_reason}). "
                "Verify the physical label via Upload Food Label Image (OCR) or manual input."
            )
        else:
            warnings.append(
                "Ingredient information unavailable or invalid in the selected dataset record. Please "
                "verify the physical label via Upload Food Label Image (OCR) or manual input."
            )
    if not has_nutrition:
        warnings.append(
            "Quantitative Nutrition Facts are unavailable in the dataset for this product."
        )
    if not has_allergen_info:
        warnings.append(
            "No allergen or trace tags are recorded in the dataset for this entry; "
            "absence of dataset allergen tags is NOT proof of allergen safety."
        )

    return ProductRecord(
        code=code,
        product_name=product_name,
        brands=brands,
        categories=categories,
        quantity=quantity,
        serving_size=serving_size,
        image_url=image_url,
        ingredients_text=ingredients_text,
        allergens=allergens,
        traces=traces,
        additives=additives,
        additives_n=additives_n,
        nutrition_facts=nutrition_facts,
        has_ingredients=has_ingredients,
        has_nutrition=has_nutrition,
        has_allergen_info=has_allergen_info,
        is_incomplete=(not has_ingredients or not has_nutrition),
        completeness_warnings=tuple(warnings),
        raw_ingredients_text=raw_ingredients_text,
        ingredients_validation_error="" if ing_valid else ing_invalid_reason,
    )


def _token_similarity(a: str, b: str) -> float:
    """Compute a bounded [0, 1] normalized similarity blending sequence & token overlap."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    seq_ratio = SequenceMatcher(None, a, b).ratio()
    a_tokens = set(a.split())
    b_tokens = set(b.split())
    if not a_tokens or not b_tokens:
        return seq_ratio
    overlap = len(a_tokens & b_tokens)
    jaccard = overlap / len(a_tokens | b_tokens)
    containment = overlap / min(len(a_tokens), len(b_tokens))
    return max(seq_ratio, 0.55 * seq_ratio + 0.25 * jaccard + 0.20 * containment)


def _deduplicate_matches(matches: list[ProductMatch], limit: int) -> tuple[list[ProductMatch], int]:
    """Collapse exact-duplicate rows while preserving genuine variants (quantity/code/ingredients)."""
    unique: list[ProductMatch] = []
    seen_sigs: set[tuple[str, str, str, str, str]] = set()
    raw_count = len(matches)
    for m in matches:
        r = m.record
        sig = (
            normalize_lookup_text(r.product_name),
            normalize_lookup_text(r.brands),
            normalize_lookup_text(r.quantity),
            normalize_lookup_text(r.ingredients_text),
            normalize_lookup_text(r.code),
        )
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        unique.append(m)
        if len(unique) >= limit:
            break
    duplicate_count = max(0, raw_count - len(unique))
    return unique, duplicate_count


def _attribute_summary(
    record: ProductRecord,
    *,
    matched_barcode: bool = False,
    matched_name: bool = False,
    matched_brand: bool = False,
    matched_flavour: bool = False,
    matched_quantity: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Build explicit matched_attributes and unavailable_attributes tuples."""
    matched: list[str] = []
    if matched_barcode:
        matched.append(f"Barcode ({record.code})")
    if matched_brand and record.brands:
        matched.append(f"Brand ({record.brands})")
    if matched_name and record.product_name:
        matched.append(f"Product Name ({record.product_name})")
    if matched_flavour and record.product_name:
        matched.append("Flavour / Variant")
    if matched_quantity and record.quantity:
        matched.append(f"Pack Quantity ({record.quantity})")

    unavailable: list[str] = []
    if not record.has_ingredients:
        unavailable.append("Valid Ingredients")
    if not record.has_nutrition:
        unavailable.append("Nutrition Facts")
    if not record.has_allergen_info:
        unavailable.append("Allergen / Trace Tags")
    if not record.serving_size:
        unavailable.append("Serving Size")
    if not record.quantity:
        unavailable.append("Pack Quantity")
    if not record.image_url:
        unavailable.append("Product Image")

    return tuple(matched), tuple(unavailable)


def _row_is_generic_brand_only(
    r_name: str,
    r_brand: str,
    r_parts: tuple[str, ...],
    norm_prod: str,
    norm_brand: str,
    norm_flavour: str,
    known_brands_compact: set[str] | frozenset[str] = frozenset(),
) -> bool:
    """Return True if a match only identifies a generic brand rather than a distinct variant."""
    if not norm_prod and norm_brand and not norm_flavour:
        return True
    if norm_flavour:
        return False
    target = norm_prod or norm_brand
    if not target:
        return False
    target_compact = target.replace(" ", "")
    brand_compact = r_brand.replace(" ", "")
    name_compact = r_name.replace(" ", "")
    parts_compact = {p.replace(" ", "") for p in r_parts}
    # Catch unbranded single-token generic product rows (e.g., product_name="lays", brands="").
    if (
        len(r_name.split()) == 1
        and name_compact
        and name_compact in known_brands_compact
        and (not target_compact or target_compact == name_compact)
    ):
        return True
    if (
        target == r_brand
        or target in r_parts
        or (target_compact and (target_compact == brand_compact or target_compact in parts_compact))
    ):
        # Either the query is literally the brand name, or the row's product_name itself is just the brand.
        if (
            r_name == r_brand
            or r_name in r_parts
            or name_compact == brand_compact
            or name_compact in parts_compact
        ):
            return True
    return False


def _build_candidate_rejection_reason(
    rec: ProductRecord,
    barcode_mismatch: bool = False,
    requested_barcode: str = "",
) -> str:
    """Summarize explicit data-validity or barcode-mismatch reasons for a candidate."""
    reasons: list[str] = []
    if barcode_mismatch and requested_barcode:
        reasons.append(
            f"Requested barcode '{requested_barcode}' differs from candidate barcode '{rec.code or 'Unavailable'}'."
        )
    if not rec.has_ingredients:
        reasons.append(
            rec.ingredients_validation_error or "No valid ingredient declaration recorded in dataset."
        )
    return " ".join(reasons)


def lookup_products(
    df: pd.DataFrame,
    *,
    product_name: str = "",
    brand_name: str = "",
    flavour: str = "",
    quantity: str = "",
    barcode: str = "",
    query: str = "",
    limit: int = 25,
    fuzzy_threshold: float = 0.58,
) -> ProductLookupResult:
    """Look up food products with barcode priority, brand safeguards, and variant scoring."""
    norm_prod = normalize_lookup_text(product_name)
    norm_brand = normalize_lookup_text(brand_name)
    norm_flavour = normalize_lookup_text(flavour)
    norm_qty = normalize_lookup_text(quantity)
    norm_barcode = normalize_lookup_text(barcode)
    norm_query = normalize_lookup_text(query)

    # Detect numeric 8-14 digit barcode if entered into product_name or unified query.
    inferred_barcode = norm_barcode
    if not inferred_barcode:
        cand = norm_prod or norm_query
        cand_compact = cand.replace(" ", "")
        if re.fullmatch(r"\d{8,14}", cand_compact):
            inferred_barcode = cand_compact

    if not any((norm_prod, norm_brand, norm_flavour, norm_qty, inferred_barcode, norm_query)):
        return ProductLookupResult(
            product_query=product_name,
            brand_query=brand_name,
            matches=(),
            match_tier="none",
            has_exact_match=False,
            has_fuzzy_only=False,
            is_ambiguous=False,
            duplicate_count=0,
            requires_user_confirmation=False,
            message="Enter a product name, brand, flavour, barcode, or quantity to search the dataset.",
            flavour_query=flavour,
            quantity_query=quantity,
            barcode_query=barcode,
        )

    indexed = (
        df
        if {"_norm_name", "_norm_brand", "_norm_code", "_norm_qty", "_brand_parts", "_has_ing", "_has_nut"}.issubset(
            df.columns
        )
        else _add_index_columns(df)
    )

    n_name = indexed["_norm_name"]
    n_brand = indexed["_norm_brand"]
    n_code = indexed["_norm_code"]
    n_qty = indexed.get("_norm_qty", indexed["quantity"].fillna("").astype(str).map(normalize_lookup_text))
    brand_parts = indexed["_brand_parts"]
    known_brands_compact: set[str] = {
        p.replace(" ", "")
        for parts in brand_parts
        for p in parts
        if len(p.replace(" ", "")) >= 3
    }

    def _brand_exact_mask(target: str) -> pd.Series:
        return (n_brand == target) | brand_parts.map(lambda parts: target in parts)

    # ------------------------------------------------------------------
    # Tier 0: Exact Barcode Match (highest priority)
    # ------------------------------------------------------------------
    barcode_missed = False
    if inferred_barcode:
        barcode_df = indexed[n_code == inferred_barcode].copy()
        if not barcode_df.empty:
            barcode_matches: list[ProductMatch] = []
            for _, row in barcode_df.head(limit).iterrows():
                rec = _row_to_product_record(row)
                m_attrs, u_attrs = _attribute_summary(
                    rec,
                    matched_barcode=True,
                    matched_name=bool(norm_prod and norm_prod in str(row["_norm_name"])),
                    matched_brand=bool(norm_brand and norm_brand in str(row["_norm_brand"])),
                    matched_flavour=bool(norm_flavour and norm_flavour in str(row["_norm_name"])),
                    matched_quantity=bool(norm_qty and norm_qty in str(n_qty.loc[row.name])),
                )
                barcode_matches.append(
                    ProductMatch(
                        record=rec,
                        match_type="exact",
                        matched_on="barcode",
                        similarity_score=1.0,
                        is_fuzzy=False,
                        variant_verified=True,
                        variant_warning="",
                        matched_attributes=m_attrs,
                        unavailable_attributes=u_attrs,
                        match_label="Exact Barcode Match",
                        barcode_mismatch=False,
                        rejection_reason=_build_candidate_rejection_reason(rec),
                    )
                )
            return ProductLookupResult(
                product_query=product_name or query or barcode,
                brand_query=brand_name,
                matches=tuple(barcode_matches),
                match_tier="exact",
                has_exact_match=True,
                has_fuzzy_only=False,
                is_ambiguous=len(barcode_matches) > 1,
                duplicate_count=0,
                requires_user_confirmation=True,
                message="Exact barcode match found in Dataset. Review details and confirm before analysis.",
                flavour_query=flavour,
                quantity_query=quantity,
                barcode_query=inferred_barcode,
            )

        barcode_missed = True
        # If user searched ONLY by barcode and no row matched, never fall back to random rows.
        if not any((norm_prod, norm_brand, norm_flavour, norm_qty, norm_query)) or (
            norm_prod.replace(" ", "") == inferred_barcode
            or norm_query.replace(" ", "") == inferred_barcode
        ):
            return ProductLookupResult(
                product_query=product_name or query or barcode,
                brand_query=brand_name,
                matches=(),
                match_tier="none",
                has_exact_match=False,
                has_fuzzy_only=False,
                is_ambiguous=False,
                duplicate_count=0,
                requires_user_confirmation=False,
                message=f"Exact barcode '{inferred_barcode}' not found in the available dataset.",
                flavour_query=flavour,
                quantity_query=quantity,
                barcode_query=inferred_barcode,
            )

    # ------------------------------------------------------------------
    # Tier 1: Normalized Product-Name / Brand Match (never labelled exact barcode)
    # ------------------------------------------------------------------
    exact_df = pd.DataFrame()
    matched_on = "product_name"
    if norm_prod or norm_query:
        target_name = norm_prod or norm_query
        if norm_brand:
            exact_mask = (n_name == target_name) & _brand_exact_mask(norm_brand)
            matched_on = "product_name + brand"
        else:
            exact_mask = n_name == target_name
            matched_on = "product_name"

        cand_exact = indexed[exact_mask].copy()
        # Exclude generic brand-only hits (including unbranded single-token names like "lays").
        if not cand_exact.empty:
            non_generic_mask = cand_exact.apply(
                lambda r: not _row_is_generic_brand_only(
                    str(r["_norm_name"]),
                    str(r["_norm_brand"]),
                    r["_brand_parts"],
                    norm_prod or norm_query,
                    norm_brand,
                    norm_flavour,
                    known_brands_compact,
                ),
                axis=1,
            )
            exact_df = cand_exact[non_generic_mask].copy()

    if not exact_df.empty:
        # Check optional flavour and quantity agreement
        exact_df["_flav_hit"] = (
            exact_df["_norm_name"].map(lambda s: all(t in s for t in norm_flavour.split()))
            if norm_flavour
            else True
        )
        exact_df["_qty_hit"] = (
            n_qty.loc[exact_df.index].map(lambda s: norm_qty in s or s == norm_qty)
            if norm_qty
            else True
        )
        exact_df = exact_df.sort_values(
            by=["_flav_hit", "_qty_hit", "_has_ing", "_has_nut", "product_name"],
            ascending=[False, False, False, False, True],
        )
        raw_matches: list[ProductMatch] = []
        for _, row in exact_df.head(limit * 2).iterrows():
            rec = _row_to_product_record(row)
            flav_ok = bool(row["_flav_hit"]) if norm_flavour else True
            qty_ok = bool(row["_qty_hit"]) if norm_qty else True
            has_barcode_mismatch = bool(barcode_missed)
            v_verified = flav_ok and qty_ok and not has_barcode_mismatch and bool(norm_brand)
            if has_barcode_mismatch:
                v_warn = (
                    f"Barcode mismatch: requested '{inferred_barcode}' differs from dataset "
                    f"barcode '{rec.code or 'Unavailable'}'. Never treat as an exact barcode match."
                )
            elif not (flav_ok and qty_ok):
                v_warn = "Requested flavour or pack quantity could not be verified on this record."
            elif not norm_brand:
                v_warn = "Approximate product-name match only (brand and barcode not verified)."
            else:
                v_warn = ""
            m_attrs, u_attrs = _attribute_summary(
                rec,
                matched_name=True,
                matched_brand=bool(norm_brand),
                matched_flavour=bool(norm_flavour and flav_ok),
                matched_quantity=bool(norm_qty and qty_ok),
            )
            m_label = (
                "Approximate Product-Name Match (Barcode Differs)"
                if has_barcode_mismatch
                else "Approximate Product-Name + Brand Match"
                if norm_brand
                else "Approximate Product-Name Match"
            )
            raw_matches.append(
                ProductMatch(
                    record=rec,
                    match_type="approximate" if (not norm_brand or has_barcode_mismatch) else "partial",
                    matched_on=matched_on,
                    similarity_score=0.95 if (norm_brand and flav_ok and qty_ok and not has_barcode_mismatch) else 0.88,
                    is_fuzzy=False,
                    variant_verified=v_verified,
                    variant_warning=v_warn,
                    matched_attributes=m_attrs,
                    unavailable_attributes=u_attrs,
                    match_label=m_label,
                    barcode_mismatch=has_barcode_mismatch,
                    rejection_reason=_build_candidate_rejection_reason(
                        rec, has_barcode_mismatch, inferred_barcode
                    ),
                )
            )
        deduped, dup_count = _deduplicate_matches(raw_matches, limit)
        is_ambig = len(deduped) > 1 or any(not m.variant_verified for m in deduped)
        msg = (
            f"Exact barcode '{inferred_barcode}' not found; showing {len(deduped)} approximate "
            "product-name/brand candidate(s) with different barcodes."
            if barcode_missed
            else f"Found {len(deduped)} approximate product-name match(es) from Dataset (barcode not matched — verify variant)."
        )
        return ProductLookupResult(
            product_query=product_name or query,
            brand_query=brand_name,
            matches=tuple(deduped),
            match_tier="approximate",
            has_exact_match=False,
            has_fuzzy_only=False,
            is_ambiguous=is_ambig,
            duplicate_count=dup_count,
            requires_user_confirmation=True,
            message=msg,
            flavour_query=flavour,
            quantity_query=quantity,
            barcode_query=inferred_barcode,
        )

    # ------------------------------------------------------------------
    # Tier 2: Case-insensitive partial, brand, flavour & quantity matching
    # ------------------------------------------------------------------
    has_text_criteria = bool(norm_prod or norm_brand or norm_query or norm_flavour or norm_qty)
    partial_mask = pd.Series(has_text_criteria, index=indexed.index)
    if norm_prod:
        for tok in norm_prod.split():
            partial_mask = partial_mask & (
                n_name.str.contains(re.escape(tok), regex=True)
                | n_brand.str.contains(re.escape(tok), regex=True)
                | (n_code == norm_prod)
            )
    if norm_brand:
        for tok in norm_brand.split():
            partial_mask = partial_mask & n_brand.str.contains(re.escape(tok), regex=True)
    if norm_query and not norm_prod and not norm_brand:
        combined = n_name + " " + n_brand + " " + n_code
        for tok in norm_query.split():
            partial_mask = partial_mask & combined.str.contains(re.escape(tok), regex=True)
    if norm_flavour and not (norm_prod or norm_brand or norm_query):
        for tok in norm_flavour.split():
            partial_mask = partial_mask & n_name.str.contains(re.escape(tok), regex=True)
    if norm_qty and not (norm_prod or norm_brand or norm_query or norm_flavour):
        partial_mask = partial_mask & n_qty.str.contains(re.escape(norm_qty), regex=True)

    partial_df = indexed[partial_mask].copy()

    if not partial_df.empty:
        scored_rows: list[tuple[bool, bool, bool, bool, float, ProductMatch]] = []
        for idx_val, row in partial_df.iterrows():
            r_name = str(row["_norm_name"])
            r_brand = str(row["_norm_brand"])
            r_qty = str(n_qty.loc[idx_val])
            r_parts = row["_brand_parts"]

            is_generic_brand = _row_is_generic_brand_only(
                r_name,
                r_brand,
                r_parts,
                norm_prod or norm_query,
                norm_brand,
                norm_flavour,
                known_brands_compact,
            )
            flav_tokens = norm_flavour.split() if norm_flavour else []
            flav_match = bool(flav_tokens and all(t in r_name for t in flav_tokens))
            qty_match = bool(norm_qty and (norm_qty in r_qty or r_qty == norm_qty))

            prod_tokens = norm_prod.split() if norm_prod else []
            name_has_prod = bool(prod_tokens and all(t in r_name for t in prod_tokens))

            if norm_prod and norm_brand:
                sim = 0.7 * _token_similarity(norm_prod, r_name) + 0.3 * _token_similarity(
                    norm_brand, r_brand
                )
                hit_label = "product_name + brand (approximate)"
            elif norm_prod:
                sim = _token_similarity(norm_prod, r_name) if name_has_prod else 0.55 * _token_similarity(norm_prod, r_brand)
                if r_name.startswith(norm_prod) and not is_generic_brand:
                    sim = max(sim, 0.92)
                hit_label = "brand_generic" if is_generic_brand else "product_name (approximate)"
            elif norm_brand:
                sim = _token_similarity(norm_brand, r_brand)
                hit_label = "brand_generic"
            else:
                sim = max(
                    _token_similarity(norm_query, r_name),
                    _token_similarity(norm_query, r_brand),
                    _token_similarity(norm_query, f"{r_brand} {r_name}".strip()),
                )
                hit_label = "brand_generic" if is_generic_brand else "name / brand (approximate)"

            if flav_match:
                sim = min(0.98, sim + 0.12)
            if qty_match:
                sim = min(0.99, sim + 0.05)

            has_barcode_mismatch = bool(barcode_missed)
            if has_barcode_mismatch:
                v_verified = False
                v_warn = (
                    f"Barcode mismatch: requested '{inferred_barcode}' differs from candidate "
                    f"barcode '{row['code'] or 'Unavailable'}'."
                )
            elif is_generic_brand:
                v_verified = False
                v_warn = (
                    "Generic brand match only — specific flavour or pack variant could not "
                    "be verified. Select and confirm the exact variant."
                )
            elif norm_flavour and not flav_match:
                v_verified = False
                v_warn = (
                    f"Requested flavour/variant ('{flavour}') was not confirmed in this "
                    f"product record ('{row['product_name']}')."
                )
            elif norm_qty and not qty_match:
                v_verified = False
                v_warn = (
                    f"Requested pack quantity ('{quantity}') does not match or is unavailable "
                    f"in this record ('{row['quantity'] or 'Unavailable'}')."
                )
            elif len(prod_tokens) < 2 and not norm_flavour and not norm_qty:
                v_verified = False
                v_warn = (
                    "Broad single-term match — verify the exact flavour, pack quantity, and barcode "
                    "against your physical package."
                )
            else:
                v_verified = True
                v_warn = ""

            rec = _row_to_product_record(row)
            m_attrs, u_attrs = _attribute_summary(
                rec,
                matched_name=name_has_prod and not is_generic_brand,
                matched_brand=bool(norm_brand or (norm_prod and norm_prod in r_brand) or is_generic_brand),
                matched_flavour=flav_match,
                matched_quantity=qty_match,
            )
            m_label = (
                "Approximate Match (Barcode Differs)"
                if has_barcode_mismatch
                else "Brand Candidate (Variant Unverified)"
                if is_generic_brand
                else "Approximate Product-Name Match"
            )
            scored_rows.append(
                (
                    flav_match if norm_flavour else True,
                    qty_match if norm_qty else True,
                    bool(row["_has_ing"]),
                    bool(row["_has_nut"]),
                    round(min(0.99, sim), 4),
                    ProductMatch(
                        record=rec,
                        match_type="partial",
                        matched_on=hit_label,
                        similarity_score=round(min(0.99, sim), 4),
                        is_fuzzy=False,
                        variant_verified=v_verified,
                        variant_warning=v_warn,
                        matched_attributes=m_attrs,
                        unavailable_attributes=u_attrs,
                        match_label=m_label,
                        barcode_mismatch=has_barcode_mismatch,
                        rejection_reason=_build_candidate_rejection_reason(
                            rec, has_barcode_mismatch, inferred_barcode
                        ),
                    ),
                )
            )

        scored_rows.sort(
            key=lambda x: (x[0], x[1], x[2], x[4], x[3]),
            reverse=True,
        )
        deduped, dup_count = _deduplicate_matches(
            [item[5] for item in scored_rows[: limit * 2]], limit
        )
        is_ambig = len(deduped) > 1 or any(not m.variant_verified for m in deduped)
        if barcode_missed:
            msg = (
                f"Exact barcode '{inferred_barcode}' not found; showing {len(deduped)} approximate "
                "candidate(s) with different barcodes — verify variant and ingredients carefully."
            )
        elif any(m.matched_on == "brand_generic" for m in deduped) and not norm_flavour:
            msg = (
                f"Found {len(deduped)} brand/variant candidate(s) from Dataset (generic brand match "
                "is not an exact variant match — review ingredients and confirm)."
            )
        else:
            msg = (
                f"Found {len(deduped)} approximate product-name match(es) from Dataset. "
                "Select the exact product variant and confirm before analysis."
            )
        return ProductLookupResult(
            product_query=product_name or query,
            brand_query=brand_name,
            matches=tuple(deduped),
            match_tier="partial",
            has_exact_match=False,
            has_fuzzy_only=False,
            is_ambiguous=is_ambig,
            duplicate_count=dup_count,
            requires_user_confirmation=True,
            message=msg,
            flavour_query=flavour,
            quantity_query=quantity,
            barcode_query=inferred_barcode,
        )

    # ------------------------------------------------------------------
    # Tier 3: Secondary fuzzy similarity matching (never silent auto-use)
    # ------------------------------------------------------------------
    candidate_df = indexed
    if norm_brand:
        brand_tokens = [t for t in norm_brand.split() if len(t) >= 2]
        brand_sub = indexed[
            indexed["_norm_brand"].map(
                lambda b: any(t in b or _token_similarity(norm_brand, b) >= 0.55 for t in brand_tokens)
            )
        ]
        if not brand_sub.empty:
            candidate_df = brand_sub

    fuzzy_scored: list[tuple[bool, float, bool, int, str]] = []
    idx_list = candidate_df.index.tolist()
    name_list = candidate_df["_norm_name"].tolist()
    brand_list = candidate_df["_norm_brand"].tolist()
    parts_list = candidate_df["_brand_parts"].tolist()
    ing_list = candidate_df["_has_ing"].tolist()
    nut_list = candidate_df["_has_nut"].tolist()

    target_name_or_flav = f"{norm_prod} {norm_flavour}".strip() or norm_prod
    for row_idx, r_name, r_brand, r_parts, has_i, has_n in zip(
        idx_list, name_list, brand_list, parts_list, ing_list, nut_list
    ):
        if target_name_or_flav and norm_brand:
            name_sim = _token_similarity(target_name_or_flav, r_name)
            if name_sim < 0.40:
                continue
            brand_sim = max(
                [_token_similarity(norm_brand, bp) for bp in r_parts] or [0.0]
            )
            sim = 0.72 * name_sim + 0.28 * brand_sim
            hit_label = "product_name + brand (fuzzy)"
        elif target_name_or_flav:
            sim = _token_similarity(target_name_or_flav, r_name)
            hit_label = "product_name (fuzzy)"
        elif norm_brand:
            sim = max(
                [_token_similarity(norm_brand, bp) for bp in r_parts]
                or [_token_similarity(norm_brand, r_brand)]
            )
            hit_label = "brand (fuzzy)"
        else:
            sim = max(
                _token_similarity(norm_query, r_name),
                _token_similarity(norm_query, r_brand),
                _token_similarity(norm_query, f"{r_brand} {r_name}".strip()),
            )
            hit_label = "name / brand (fuzzy)"

        if sim >= fuzzy_threshold:
            fuzzy_scored.append((bool(has_i), round(sim, 4), bool(has_n), row_idx, hit_label))

    if fuzzy_scored:
        fuzzy_scored.sort(key=lambda x: (x[1], x[0], x[2]), reverse=True)
        raw_fuzzy: list[ProductMatch] = []
        for _, score, _, row_idx, hit_label in fuzzy_scored[: limit * 2]:
            rec = _row_to_product_record(candidate_df.loc[row_idx])
            m_attrs, u_attrs = _attribute_summary(
                rec,
                matched_brand=bool(norm_brand),
            )
            has_barcode_mismatch = bool(barcode_missed)
            raw_fuzzy.append(
                ProductMatch(
                    record=rec,
                    match_type="fuzzy",
                    matched_on=hit_label,
                    similarity_score=score,
                    is_fuzzy=True,
                    variant_verified=False,
                    variant_warning=(
                        f"Approximate fuzzy match ({'barcode differs from ' + inferred_barcode if has_barcode_mismatch else 'barcode unverified'}) "
                        "— verify name, flavour, and barcode against your physical package."
                    ),
                    matched_attributes=m_attrs,
                    unavailable_attributes=u_attrs,
                    match_label="Approximate Fuzzy Match (Barcode Differs)" if has_barcode_mismatch else "Approximate Fuzzy Match",
                    barcode_mismatch=has_barcode_mismatch,
                    rejection_reason=_build_candidate_rejection_reason(
                        rec, has_barcode_mismatch, inferred_barcode
                    ),
                )
            )
        deduped, dup_count = _deduplicate_matches(raw_fuzzy, min(limit, 15))
        return ProductLookupResult(
            product_query=product_name or query,
            brand_query=brand_name,
            matches=tuple(deduped),
            match_tier="fuzzy",
            has_exact_match=False,
            has_fuzzy_only=True,
            is_ambiguous=True,
            duplicate_count=dup_count,
            requires_user_confirmation=True,
            message=(
                f"No exact or direct match found. Found {len(deduped)} approximate fuzzy "
                "match(es) from Dataset — inspect closely and confirm before using."
            ),
            flavour_query=flavour,
            quantity_query=quantity,
            barcode_query=inferred_barcode,
        )

    return ProductLookupResult(
        product_query=product_name or query,
        brand_query=brand_name,
        matches=(),
        match_tier="none",
        has_exact_match=False,
        has_fuzzy_only=False,
        is_ambiguous=False,
        duplicate_count=0,
        requires_user_confirmation=False,
        message="Product not found in the available dataset.",
        flavour_query=flavour,
        quantity_query=quantity,
        barcode_query=inferred_barcode,
    )


def search_products(
    df: pd.DataFrame,
    query: str,
    limit: int = 25,
) -> list[ProductRecord]:
    """Compatibility helper returning matched ``ProductRecord`` items for a query."""
    result = lookup_products(df, query=query, limit=limit)
    return [match.record for match in result.matches]
