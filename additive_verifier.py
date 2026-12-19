"""Ingredient-level evidence verification for NutriScan's 14 additive categories.

Model probability scores reflect learned statistical associations from training
data and must not be treated as proof that an additive is present on a label.
This module verifies each predicted category against explicit ingredient names,
functional class headings, and INS/E-numbers present in the ingredient text,
and flags known dual-role training co-labels (such as baking bicarbonates
mapped to both ``raising_agent`` and ``acidity_regulator`` in Codex GSFA).
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from predictor import CategoryScore, PredictionResult

_CATEGORY_ORDER: tuple[str, ...] = (
    "acidity_regulator",
    "anti_caking_agent",
    "antioxidant",
    "colour",
    "emulsifier",
    "flavour_enhancer",
    "gelling_agent",
    "humectant",
    "preservative",
    "raising_agent",
    "stabilizer",
    "sweetener",
    "thickener",
    "firming_agent",
)

_CATEGORY_LABELS: dict[str, str] = {
    "acidity_regulator": "Acidity Regulator",
    "anti_caking_agent": "Anti-Caking Agent",
    "antioxidant": "Antioxidant",
    "colour": "Colour",
    "emulsifier": "Emulsifier",
    "flavour_enhancer": "Flavour Enhancer",
    "gelling_agent": "Gelling Agent",
    "humectant": "Humectant",
    "preservative": "Preservative",
    "raising_agent": "Raising Agent",
    "stabilizer": "Stabilizer",
    "sweetener": "Sweetener",
    "thickener": "Thickener",
    "firming_agent": "Firming Agent",
}


@dataclass(frozen=True)
class _CategoryPatternSpec:
    """Primary ingredient names, functional headings, and INS/E codes for one category."""

    names_and_headings: tuple[str, ...]
    codes: tuple[str, ...]


# Explicit numeric/E-number patterns per category across all 14 DistilBERT labels.
# Bare numeric codes (e.g. "330", "500(ii)") only match inside INS/E prefixes or
# additive code lists in parentheses/brackets — never weights like "500 g" or "330 ml".
_CATEGORY_SPECS: dict[str, _CategoryPatternSpec] = {
    "acidity_regulator": _CategoryPatternSpec(
        names_and_headings=(
            "acidity regulator",
            "acidity regulators",
            "acidifier",
            "acidifiers",
            "citric acid",
            "malic acid",
            "tartaric acid",
            "lactic acid",
            "acetic acid",
            "fumaric acid",
            "adipic acid",
            "succinic acid",
            "phosphoric acid",
            "glucono-delta-lactone",
            "glucono delta lactone",
            "sodium citrate",
            "trisodium citrate",
            "potassium citrate",
            "calcium citrate",
            "sodium lactate",
            "potassium lactate",
            "calcium lactate",
            "sodium acetate",
            "sodium diacetate",
            "monosodium phosphate",
            "disodium phosphate",
            "trisodium phosphate",
            "potassium phosphate",
            "dipotassium phosphate",
            "calcium phosphate",
            "ammonium chloride",
            "sodium hydroxide",
        ),
        codes=(
            "260",
            "261",
            "262",
            "263",
            "270",
            "296",
            "297",
            "325",
            "326",
            "327",
            "330",
            "331",
            "331(i)",
            "331(ii)",
            "331(iii)",
            "331i",
            "331ii",
            "331iii",
            "332",
            "333",
            "334",
            "335",
            "336",
            "337",
            "338",
            "339",
            "339(i)",
            "339(ii)",
            "339(iii)",
            "339ii",
            "340",
            "340(ii)",
            "341",
            "341(i)",
            "341(ii)",
            "341(iii)",
            "341iii",
            "350",
            "351",
            "352",
            "353",
            "354",
            "355",
            "363",
            "510",
            "524",
            "525",
            "526",
            "575",
        ),
    ),
    "anti_caking_agent": _CategoryPatternSpec(
        names_and_headings=(
            "anti-caking agent",
            "anti-caking agents",
            "anticaking agent",
            "anticaking agents",
            "anti caking agent",
            "anti caking agents",
            "silicon dioxide",
            "silica",
            "calcium silicate",
            "magnesium silicate",
            "sodium aluminosilicate",
            "tricalcium phosphate",
            "microcrystalline cellulose",
            "magnesium carbonate",
            "sodium ferrocyanide",
            "potassium ferrocyanide",
            "magnesium stearate",
        ),
        codes=(
            "170",
            "170(i)",
            "170i",
            "341(iii)",
            "341iii",
            "460",
            "460(i)",
            "470",
            "470b",
            "504",
            "535",
            "536",
            "551",
            "552",
            "553",
            "554",
            "559",
            "572",
        ),
    ),
    "antioxidant": _CategoryPatternSpec(
        names_and_headings=(
            "antioxidant",
            "antioxidants",
            "ascorbic acid",
            "sodium ascorbate",
            "calcium ascorbate",
            "ascorbyl palmitate",
            "tocopherol",
            "tocopherols",
            "mixed tocopherols",
            "alpha-tocopherol",
            "vitamin e",
            "erythorbic acid",
            "sodium erythorbate",
            "propyl gallate",
            "tbhq",
            "tertiary butylhydroquinone",
            "tertiary butyl hydroquinone",
            "butylated hydroxyanisole",
            "butylated hydroxytoluene",
            "bha",
            "bht",
            "rosemary extract",
            "extract of rosemary",
            "sodium metabisulfite",
            "sodium metabisulphite",
        ),
        codes=(
            "300",
            "301",
            "302",
            "304",
            "306",
            "307",
            "307b",
            "308",
            "309",
            "310",
            "315",
            "316",
            "319",
            "320",
            "321",
            "392",
            "223",
        ),
    ),
    "colour": _CategoryPatternSpec(
        names_and_headings=(
            "colour",
            "colours",
            "color",
            "colors",
            "permitted natural colour",
            "permitted synthetic food colour",
            "synthetic food colour",
            "tartrazine",
            "quinoline yellow",
            "sunset yellow",
            "carmine",
            "cochineal",
            "carmoisine",
            "azorubine",
            "amaranth",
            "ponceau 4r",
            "erythrosine",
            "allura red",
            "red 40",
            "yellow 5",
            "yellow 6",
            "blue 1",
            "blue 2",
            "indigo carmine",
            "brilliant blue",
            "chlorophyll",
            "caramel colour",
            "caramel color",
            "beta carotene",
            "beta-carotene",
            "carotenoids",
            "annatto",
            "paprika",
            "paprika oleoresin",
            "capsanthin",
            "lycopene",
            "lutein",
            "beetroot red",
            "anthocyanins",
            "titanium dioxide",
            "iron oxide",
            "curcumin",
        ),
        codes=(
            "100",
            "102",
            "104",
            "110",
            "120",
            "122",
            "123",
            "124",
            "127",
            "129",
            "132",
            "133",
            "140",
            "141",
            "150",
            "150a",
            "150b",
            "150c",
            "150d",
            "151",
            "153",
            "160a",
            "160b",
            "160c",
            "160d",
            "161b",
            "162",
            "163",
            "171",
            "172",
        ),
    ),
    "emulsifier": _CategoryPatternSpec(
        names_and_headings=(
            "emulsifier",
            "emulsifiers",
            "emulsifying agent",
            "emulsifying salts",
            "lecithin",
            "lecithins",
            "soy lecithin",
            "soya lecithin",
            "sunflower lecithin",
            "ammonium phosphatides",
            "polysorbate 60",
            "polysorbate 65",
            "polysorbate 80",
            "mono- and diglycerides",
            "mono and diglycerides",
            "monoglycerides",
            "diglycerides",
            "datem",
            "diacetyltartaric",
            "polyglycerol polyricinoleate",
            "pgpr",
            "polyglycerol esters",
            "propylene glycol esters",
            "sodium stearoyl lactylate",
            "calcium stearoyl lactylate",
            "sorbitan monostearate",
            "sorbitan tristearate",
            "sucrose esters",
        ),
        codes=(
            "322",
            "322(i)",
            "322i",
            "432",
            "433",
            "435",
            "436",
            "442",
            "470",
            "471",
            "472a",
            "472b",
            "472c",
            "472e",
            "473",
            "475",
            "476",
            "477",
            "481",
            "482",
            "491",
            "492",
        ),
    ),
    "flavour_enhancer": _CategoryPatternSpec(
        names_and_headings=(
            "flavour enhancer",
            "flavour enhancers",
            "flavor enhancer",
            "flavor enhancers",
            "monosodium glutamate",
            "msg",
            "glutamic acid",
            "monopotassium glutamate",
            "disodium guanylate",
            "disodium inosinate",
            "disodium 5'-ribonucleotides",
            "disodium 5-ribonucleotides",
            "disodium ribonucleotides",
            "maltol",
            "ethyl maltol",
        ),
        codes=("620", "621", "622", "627", "631", "635", "636", "637"),
    ),
    "gelling_agent": _CategoryPatternSpec(
        names_and_headings=(
            "gelling agent",
            "gelling agents",
            "agar",
            "pectin",
            "pectins",
            "carrageenan",
            "gellan gum",
            "sodium alginate",
            "potassium alginate",
            "calcium alginate",
            "gelatin",
            "gelatine",
            "konjac",
        ),
        codes=("401", "402", "404", "406", "407", "418", "425", "428", "440"),
    ),
    "humectant": _CategoryPatternSpec(
        names_and_headings=(
            "humectant",
            "humectants",
            "glycerol",
            "glycerin",
            "glycerine",
            "sorbitol",
            "mannitol",
            "propylene glycol",
            "polydextrose",
            "triacetin",
            "xylitol",
        ),
        codes=("420", "421", "422", "967", "1200", "1518", "1520"),
    ),
    "preservative": _CategoryPatternSpec(
        names_and_headings=(
            "preservative",
            "preservatives",
            "sorbic acid",
            "potassium sorbate",
            "calcium sorbate",
            "benzoic acid",
            "sodium benzoate",
            "potassium benzoate",
            "calcium benzoate",
            "sulfur dioxide",
            "sulphur dioxide",
            "sodium sulfite",
            "sodium sulphite",
            "sodium bisulfite",
            "sodium bisulphite",
            "sodium metabisulfite",
            "sodium metabisulphite",
            "potassium metabisulfite",
            "potassium metabisulphite",
            "nisin",
            "natamycin",
            "sodium nitrite",
            "potassium nitrite",
            "sodium nitrate",
            "potassium nitrate",
            "calcium propionate",
            "sodium propionate",
            "propionic acid",
        ),
        codes=(
            "200",
            "202",
            "203",
            "210",
            "211",
            "212",
            "213",
            "220",
            "221",
            "222",
            "223",
            "224",
            "234",
            "235",
            "249",
            "250",
            "251",
            "252",
            "280",
            "281",
            "282",
        ),
    ),
    "raising_agent": _CategoryPatternSpec(
        names_and_headings=(
            "raising agent",
            "raising agents",
            "leavening agent",
            "leavening agents",
            "baking powder",
            "baking soda",
            "sodium bicarbonate",
            "sodium hydrogen carbonate",
            "sodium carbonate",
            "sodium carbonates",
            "potassium bicarbonate",
            "potassium hydrogen carbonate",
            "potassium carbonate",
            "ammonium bicarbonate",
            "ammonium hydrogen carbonate",
            "ammonium carbonate",
            "sodium acid pyrophosphate",
            "disodium diphosphate",
            "diphosphates",
        ),
        codes=(
            "450",
            "450(i)",
            "450i",
            "500",
            "500(i)",
            "500(ii)",
            "500i",
            "500ii",
            "501",
            "501(i)",
            "501(ii)",
            "501i",
            "503",
            "503(i)",
            "503(ii)",
            "503i",
            "503ii",
        ),
    ),
    "stabilizer": _CategoryPatternSpec(
        names_and_headings=(
            "stabilizer",
            "stabilizers",
            "stabiliser",
            "stabilisers",
            "guar gum",
            "xanthan gum",
            "locust bean gum",
            "carob bean gum",
            "gum arabic",
            "acacia gum",
            "carboxymethyl cellulose",
            "sodium carboxymethyl cellulose",
            "cellulose gum",
            "cmc",
            "hydroxypropyl methylcellulose",
            "hpmc",
            "methylcellulose",
            "carrageenan",
            "gellan gum",
            "sodium alginate",
            "tara gum",
            "karaya gum",
            "triphosphates",
            "sodium tripolyphosphate",
            "polyphosphates",
            "diphosphates",
            "modified starch",
            "modified food starch",
            "dextrin",
        ),
        codes=(
            "401",
            "407",
            "410",
            "412",
            "414",
            "415",
            "416",
            "417",
            "418",
            "450",
            "451",
            "451(i)",
            "451i",
            "452",
            "452(i)",
            "452i",
            "461",
            "464",
            "466",
            "1400",
            "1401",
            "1404",
            "1412",
            "1414",
            "1420",
            "1422",
            "1442",
            "1450",
        ),
    ),
    "sweetener": _CategoryPatternSpec(
        names_and_headings=(
            "sweetener",
            "sweeteners",
            "artificial sweetener",
            "artificial sweeteners",
            "acesulfame k",
            "acesulfame-k",
            "acesulfame potassium",
            "aspartame",
            "cyclamate",
            "sodium cyclamate",
            "isomalt",
            "saccharin",
            "sodium saccharin",
            "sucralose",
            "neotame",
            "advantame",
            "stevia",
            "steviol glycosides",
            "rebiana",
            "thaumatin",
            "sorbitol",
            "mannitol",
            "maltitol",
            "lactitol",
            "xylitol",
            "erythritol",
        ),
        codes=(
            "420",
            "421",
            "950",
            "951",
            "952",
            "953",
            "954",
            "955",
            "957",
            "960",
            "961",
            "962",
            "965",
            "966",
            "967",
            "968",
            "969",
        ),
    ),
    "thickener": _CategoryPatternSpec(
        names_and_headings=(
            "thickener",
            "thickeners",
            "thickening agent",
            "thickening agents",
            "xanthan gum",
            "guar gum",
            "locust bean gum",
            "carob bean gum",
            "gum arabic",
            "acacia gum",
            "carboxymethyl cellulose",
            "sodium carboxymethyl cellulose",
            "cellulose gum",
            "cmc",
            "carrageenan",
            "pectin",
            "pectins",
            "agar",
            "gellan gum",
            "sodium alginate",
            "modified starch",
            "modified food starch",
            "corn starch",
            "cornstarch",
            "potato starch",
            "tapioca starch",
            "dextrin",
        ),
        codes=(
            "401",
            "406",
            "407",
            "410",
            "412",
            "414",
            "415",
            "418",
            "440",
            "466",
            "1400",
            "1401",
            "1404",
            "1412",
            "1414",
            "1420",
            "1422",
            "1442",
            "1450",
        ),
    ),
    "firming_agent": _CategoryPatternSpec(
        names_and_headings=(
            "firming agent",
            "firming agents",
            "potassium chloride",
            "calcium chloride",
            "calcium sulfate",
            "calcium sulphate",
            "magnesium chloride",
            "calcium gluconate",
            "calcium lactate",
        ),
        codes=("327", "508", "509", "511", "516", "578"),
    ),
}

# Dual-role carbonates/bicarbonates declared primarily as Raising/Leavening Agents,
# which also carried `acidity_regulator=1` in the training dataset (996/996 rows).
_BICARBONATE_DUAL_ROLE_NAMES: tuple[str, ...] = (
    "sodium bicarbonate",
    "sodium hydrogen carbonate",
    "sodium carbonate",
    "potassium bicarbonate",
    "potassium hydrogen carbonate",
    "potassium carbonate",
    "ammonium bicarbonate",
    "ammonium hydrogen carbonate",
    "ammonium carbonate",
)
_BICARBONATE_DUAL_ROLE_CODES: tuple[str, ...] = (
    "500",
    "500(i)",
    "500(ii)",
    "500i",
    "500ii",
    "501",
    "501(i)",
    "501(ii)",
    "503",
    "503(i)",
    "503(ii)",
    "503i",
    "503ii",
)


@dataclass(frozen=True)
class CategoryEvidence:
    """Ingredient-level evidence check for a single additive functional category."""

    key: str
    display_name: str
    confidence: float
    model_predicted: bool
    ingredient_supported: bool
    evidence_terms: tuple[str, ...]
    status: str  # "Supported" | "Unverified" | "Not Predicted (Evidence Found)" | "Not Predicted"
    explanation: str


@dataclass(frozen=True)
class AdditiveVerificationSummary:
    """Complete reconciliation between DistilBERT predictions and ingredient evidence."""

    cleaned_text: str
    supported_predictions: tuple[CategoryEvidence, ...]
    unverified_predictions: tuple[CategoryEvidence, ...]
    unpredicted_supported: tuple[CategoryEvidence, ...]
    by_key: dict[str, CategoryEvidence]


def _normalize_for_match(text: str) -> str:
    decoded = html.unescape(text or "")
    return re.sub(r"\s+", " ", decoded).strip().lower()


def _extract_parenthetical_code_tokens(normalized_text: str) -> set[str]:
    """Extract candidate INS/E code tokens appearing inside additive lists or E/INS prefixes."""
    found: set[str] = set()

    # 1. Explicit E/INS prefixed codes anywhere (e.g., E322, INS 500(ii), INS-330, E 471)
    for m in re.finditer(
        r"\b(?:ins|e)\s*[-]?\s*(\d{3,4}(?:\s*\([ivxa-d]+\)|[ivxa-d]+)?)\b",
        normalized_text,
        re.I,
    ):
        compact = re.sub(r"\s+", "", m.group(1).lower())
        found.add(compact)
        found.add(re.sub(r"[()]", "", compact))

    # 2. Bare numeric/sub-letter codes inside (...) or [...] groups that are NOT weights/percentages
    # e.g., "(330, 296, 334)", "[503(ii) & 500(ii)]", "(160c)", "(322(i), 471 & 472e)"
    for grp in re.finditer(r"[\(\[]([^\)\]]{2,80})[\)\]]", normalized_text):
        inner = grp.group(1)
        if re.search(r"\b(?:g|mg|kg|ml|l|kcal|kj|yrs?|months?)\b|%", inner, re.I):
            continue
        # Only parse bare numbers inside parentheses if preceded by an additive keyword or
        # the group holds code-shaped tokens without normal prose words (unless "&"/"and").
        prefix_window = normalized_text[max(0, grp.start() - 45) : grp.start()]
        has_additive_cue = bool(
            re.search(
                r"\b(?:regulators?|emulsifiers?|agents?|stabilizers?|stabilisers?|thickeners?|"
                r"preservatives?|antioxidants?|enhancers?|sweeteners?|humectants?|colours?|colors?|"
                r"additives?|ins|e)\b",
                prefix_window,
            )
        )
        # Split on comma, &, /, +, or "and"
        parts = [p.strip() for p in re.split(r"[,&/+]|\band\b", inner) if p.strip()]
        code_like_count = sum(
            1
            for p in parts
            if re.fullmatch(r"(?:ins\s*[-]?|e\s*[-]?)?\d{3,4}(?:\([ivxa-d]+\)|[ivxa-d]+)?", p, re.I)
        )
        if parts and (has_additive_cue or code_like_count == len(parts)):
            for p in parts:
                cm = re.fullmatch(
                    r"(?:ins\s*[-]?|e\s*[-]?)?(\d{3,4}(?:\s*\([ivxa-d]+\)|[ivxa-d]+)?)",
                    p,
                    re.I,
                )
                if cm:
                    compact = re.sub(r"\s+", "", cm.group(1).lower())
                    found.add(compact)
                    found.add(re.sub(r"[()]", "", compact))

    return found


def _find_category_matches(
    normalized_text: str,
    code_tokens: set[str],
    names_and_headings: Iterable[str],
    codes: Iterable[str],
) -> tuple[str, ...]:
    matches: list[str] = []
    seen: set[str] = set()

    for term in names_and_headings:
        t_low = term.lower().strip()
        if not t_low or t_low in seen:
            continue
        pattern = r"(?<![a-z0-9])" + re.escape(t_low) + r"(?![a-z0-9])"
        if re.search(pattern, normalized_text):
            matches.append(term)
            seen.add(t_low)

    for code in codes:
        c_low = code.lower().strip()
        c_plain = re.sub(r"[()]", "", c_low)
        if c_low in code_tokens or c_plain in code_tokens:
            label = f"E{c_low}" if not c_low.startswith("e") else c_low.upper()
            if label.lower() not in seen:
                matches.append(label)
                seen.add(label.lower())

    return tuple(matches)


def verify_prediction_against_ingredients(
    ingredient_text: str,
    prediction: PredictionResult,
) -> AdditiveVerificationSummary:
    """Reconcile DistilBERT predictions against explicit ingredient/INS/E-number evidence."""
    cleaned_raw = html.unescape(ingredient_text or "").strip()
    normalized = _normalize_for_match(cleaned_raw)
    code_tokens = _extract_parenthetical_code_tokens(normalized)

    bicarb_matches = _find_category_matches(
        normalized, code_tokens, _BICARBONATE_DUAL_ROLE_NAMES, _BICARBONATE_DUAL_ROLE_CODES
    )

    score_by_key: dict[str, CategoryScore] = {s.key: s for s in prediction.scores}
    by_key: dict[str, CategoryEvidence] = {}
    supported_predictions: list[CategoryEvidence] = []
    unverified_predictions: list[CategoryEvidence] = []
    unpredicted_supported: list[CategoryEvidence] = []

    for key in _CATEGORY_ORDER:
        spec = _CATEGORY_SPECS[key]
        score_item = score_by_key.get(key)
        conf = score_item.confidence if score_item is not None else 0.0
        predicted = bool(score_item.predicted) if score_item is not None else False
        display_name = _CATEGORY_LABELS.get(key, key.replace("_", " ").title())

        evidence = _find_category_matches(
            normalized, code_tokens, spec.names_and_headings, spec.codes
        )
        supported = len(evidence) > 0

        if predicted and supported:
            status = "Supported"
            explanation = f"Supported in ingredients by: {', '.join(evidence)}."
            item = CategoryEvidence(
                key=key,
                display_name=display_name,
                confidence=conf,
                model_predicted=True,
                ingredient_supported=True,
                evidence_terms=evidence,
                status=status,
                explanation=explanation,
            )
            supported_predictions.append(item)
        elif predicted and not supported:
            status = "Unverified"
            if key == "acidity_regulator" and bicarb_matches:
                explanation = (
                    "Could not be verified as a declared acidity regulator. "
                    f"Detected leavening carbonate/bicarbonate ({', '.join(bicarb_matches)}), "
                    "which is primarily declared as a Raising/Leavening Agent but carries a "
                    "secondary Codex acidity-regulator training co-label."
                )
            else:
                explanation = (
                    f"No dedicated {display_name.lower()} ingredient name, heading, or INS/E-number "
                    "was identified in the extracted ingredient text."
                )
            item = CategoryEvidence(
                key=key,
                display_name=display_name,
                confidence=conf,
                model_predicted=True,
                ingredient_supported=False,
                evidence_terms=(),
                status=status,
                explanation=explanation,
            )
            unverified_predictions.append(item)
        elif not predicted and supported:
            status = "Not Predicted (Evidence Found)"
            explanation = f"Below model threshold, though text contains: {', '.join(evidence)}."
            item = CategoryEvidence(
                key=key,
                display_name=display_name,
                confidence=conf,
                model_predicted=False,
                ingredient_supported=True,
                evidence_terms=evidence,
                status=status,
                explanation=explanation,
            )
            unpredicted_supported.append(item)
        else:
            item = CategoryEvidence(
                key=key,
                display_name=display_name,
                confidence=conf,
                model_predicted=False,
                ingredient_supported=False,
                evidence_terms=(),
                status="Not Predicted",
                explanation="",
            )

        by_key[key] = item

    supported_predictions.sort(key=lambda x: x.confidence, reverse=True)
    unverified_predictions.sort(key=lambda x: x.confidence, reverse=True)
    unpredicted_supported.sort(key=lambda x: x.confidence, reverse=True)

    return AdditiveVerificationSummary(
        cleaned_text=cleaned_raw,
        supported_predictions=tuple(supported_predictions),
        unverified_predictions=tuple(unverified_predictions),
        unpredicted_supported=tuple(unpredicted_supported),
        by_key=by_key,
    )
