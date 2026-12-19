"""Rule-based personalized food assessment engine for NutriScan.

This module evaluates food ingredient text, optional OCR allergen declarations,
and DistilBERT additive functional category predictions against an individual
user's saved profile, allergies, dietary restrictions, and nutritional goal.

It is intentionally decoupled from Streamlit UI code and never modifies or
replaces the DistilBERT additive prediction logic in ``predictor.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any, Sequence

from database import AllergyRecord, RestrictionRecord, UserProfileRecord
if TYPE_CHECKING:
    from predictor import PredictionResult

SUITABILITY_SUITABLE = "Suitable"
SUITABILITY_CAUTION = "Caution"
SUITABILITY_CONFLICT = "Potential Conflict"
SUITABILITY_INSUFFICIENT = "Insufficient Information"

ALLERGY_CONFLICT = "Potential Allergen Conflict Detected"
ALLERGY_NO_MATCH = "No Known Allergen Match Detected"
ALLERGY_UNABLE = "Unable to Determine Reliably"

DIET_CONFLICT = "Potential Conflict"
DIET_VERIFY = "Requires Verification"
DIET_UNABLE = "Unable to Determine Reliably"
DIET_NO_CONFLICT = "No Conflict Detected"

GOAL_EVALUATED = "Evaluated"
GOAL_UNAVAILABLE = "Unavailable - Nutrition Data Missing"
GOAL_NOT_CONFIGURED = "Not Configured"

EVIDENCE_INGREDIENT = "Ingredient detected in ingredient list"
EVIDENCE_CONTAINS = "Allergen declared under CONTAINS"
EVIDENCE_MAY_CONTAIN = "Allergen declared under MAY CONTAIN"
EVIDENCE_UNAVAILABLE = "Allergen information unavailable"

_MILK_DAIRY_TERMS: frozenset[str] = frozenset(
    {
        "milk",
        "skim milk",
        "skimmed milk",
        "skimmed milk powder",
        "skim milk powder",
        "whole milk",
        "nonfat milk",
        "nonfat dry milk",
        "milk powder",
        "milk solids",
        "dairy solids",
        "condensed milk",
        "sweetened condensed milk",
        "evaporated milk",
        "whey",
        "whey powder",
        "whey protein",
        "casein",
        "caseinate",
        "sodium caseinate",
        "calcium caseinate",
        "lactalbumin",
        "lactoglobulin",
        "lactose",
        "butter",
        "butterfat",
        "butter oil",
        "clarified butter",
        "milk fat",
        "milkfat",
        "buttermilk",
        "cream",
        "cream powder",
        "cheese",
        "cheese powder",
        "ghee",
        "yogurt",
        "curd",
        "paneer",
        "khoya",
        "khoa",
        "mawa",
        "malai",
        "dairy",
        "dairy whitener",
    }
)

# Known allergen synonyms and derivative ingredients for transparent text matching.
ALLERGEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "milk": tuple(sorted(_MILK_DAIRY_TERMS)),
    "dairy": tuple(sorted(_MILK_DAIRY_TERMS)),
    "wheat": (
        "wheat",
        "wheat flour",
        "refined wheat flour",
        "whole wheat flour",
        "maida",
        "atta",
        "enriched flour",
        "unbleached enriched flour",
        "whole wheat",
        "wheat starch",
        "wheat bran",
        "wheat germ",
        "wheat protein",
        "hydrolyzed wheat protein",
        "durum",
        "semolina",
        "spelt",
        "kamut",
        "farro",
        "einkorn",
        "emmer",
        "bulgur",
        "couscous",
        "farina",
        "graham flour",
        "matzo",
        "seitan",
        "triticale",
        "vital wheat gluten",
    ),
    "gluten": (
        "gluten",
        "wheat",
        "wheat flour",
        "refined wheat flour",
        "whole wheat flour",
        "maida",
        "atta",
        "enriched flour",
        "unbleached enriched flour",
        "wheat starch",
        "wheat protein",
        "barley",
        "barley malt",
        "barley malt extract",
        "malt",
        "malt extract",
        "malt syrup",
        "malt vinegar",
        "brewer's yeast",
        "rye",
        "triticale",
        "spelt",
        "semolina",
        "durum",
        "bulgur",
        "couscous",
        "seitan",
    ),
    "soy": (
        "soy",
        "soya",
        "soybean",
        "soybeans",
        "soyabean",
        "soybean oil",
        "soy milk",
        "soy lecithin",
        "soya lecithin",
        "soy protein",
        "soya protein",
        "soy flour",
        "textured vegetable protein",
        "tvp",
        "tofu",
        "tempeh",
        "edamame",
        "tamari",
        "shoyu",
        "soy sauce",
        "miso",
    ),
    "peanut": (
        "peanut",
        "peanuts",
        "peanut butter",
        "peanut oil",
        "peanut flour",
        "peanut paste",
        "groundnut",
        "groundnut oil",
        "arachis",
        "arachis oil",
        "monkey nuts",
    ),
    "peanuts": (
        "peanut",
        "peanuts",
        "peanut butter",
        "peanut oil",
        "peanut flour",
        "peanut paste",
        "groundnut",
        "groundnut oil",
        "arachis",
        "arachis oil",
        "monkey nuts",
    ),
    "tree nuts": (
        "tree nut",
        "tree nuts",
        "almond",
        "almonds",
        "cashew",
        "cashews",
        "walnut",
        "walnuts",
        "pecan",
        "pecans",
        "hazelnut",
        "hazelnuts",
        "pistachio",
        "pistachios",
        "macadamia",
        "brazil nut",
        "brazil nuts",
        "pine nut",
        "pine nuts",
        "chestnut",
        "chestnuts",
        "marzipan",
    ),
    "nuts": (
        "tree nut",
        "tree nuts",
        "almond",
        "almonds",
        "cashew",
        "cashews",
        "walnut",
        "walnuts",
        "pecan",
        "pecans",
        "hazelnut",
        "hazelnuts",
        "pistachio",
        "pistachios",
        "macadamia",
        "brazil nut",
        "pine nut",
        "chestnut",
        "peanut",
        "peanuts",
        "groundnut",
    ),
    "almond": (
        "almond",
        "almonds",
        "roasted almonds",
        "almond oil",
        "almond flour",
        "almond butter",
        "almond paste",
        "almond extract",
        "almond milk",
        "marzipan",
        "badam",
    ),
    "almonds": (
        "almond",
        "almonds",
        "roasted almonds",
        "almond oil",
        "almond flour",
        "almond butter",
        "almond paste",
        "almond extract",
        "almond milk",
        "marzipan",
        "badam",
    ),
    "cashew": ("cashew", "cashews", "cashew nut", "cashew nuts", "cashew butter", "cashew milk", "kaju"),
    "cashews": ("cashew", "cashews", "cashew nut", "cashew nuts", "cashew butter", "cashew milk", "kaju"),
    "walnut": ("walnut", "walnuts", "walnut oil", "akhrot"),
    "walnuts": ("walnut", "walnuts", "walnut oil", "akhrot"),
    "hazelnut": ("hazelnut", "hazelnuts", "hazelnut paste", "filbert", "filberts", "gianduja"),
    "hazelnuts": ("hazelnut", "hazelnuts", "hazelnut paste", "filbert", "filberts", "gianduja"),
    "pistachio": ("pistachio", "pistachios", "pista"),
    "pistachios": ("pistachio", "pistachios", "pista"),
    "pecan": ("pecan", "pecans"),
    "pecans": ("pecan", "pecans"),
    "macadamia": ("macadamia", "macadamias"),
    "brazil nut": ("brazil nut", "brazil nuts"),
    "pine nut": ("pine nut", "pine nuts"),
    "chestnut": ("chestnut", "chestnuts"),
    "egg": (
        "egg",
        "eggs",
        "egg white",
        "egg yolk",
        "whole egg",
        "egg powder",
        "dried egg",
        "egg solids",
        "albumin",
        "albumen",
        "ovalbumin",
        "ovomucoid",
        "lysozyme",
        "mayonnaise",
        "meringue",
    ),
    "eggs": (
        "egg",
        "eggs",
        "egg white",
        "egg yolk",
        "whole egg",
        "egg powder",
        "dried egg",
        "egg solids",
        "albumin",
        "albumen",
        "ovalbumin",
        "ovomucoid",
        "lysozyme",
        "mayonnaise",
        "meringue",
    ),
    "fish": ("fish", "anchovy", "anchovies", "cod", "salmon", "tuna", "pollock", "fish oil"),
    "shellfish": (
        "shellfish",
        "shrimp",
        "shrimps",
        "prawn",
        "prawns",
        "crab",
        "crabs",
        "lobster",
        "lobsters",
        "crayfish",
        "crustacean",
        "clam",
        "mussel",
        "oyster",
        "scallop",
    ),
    "shrimp": ("shrimp", "shrimps"),
    "prawn": ("prawn", "prawns"),
    "prawns": ("prawn", "prawns"),
    "crab": ("crab", "crabs"),
    "lobster": ("lobster", "lobsters"),
    "sesame": ("sesame", "sesame seed", "sesame seeds", "sesame oil", "tahini", "gingelly", "gingelly oil", "til"),
    "mustard": ("mustard", "mustard seed", "mustard flour", "mustard oil"),
    "sulfites": (
        "sulfite",
        "sulfites",
        "sulphite",
        "sulphites",
        "sodium metabisulfite",
        "potassium metabisulfite",
        "sodium bisulfite",
        "sulfur dioxide",
        "sulphur dioxide",
        "e220",
        "e221",
        "e222",
        "e223",
        "e224",
        "e225",
        "e226",
        "e227",
        "e228",
        "ins 220",
        "ins 223",
        "ins 224",
    ),
}

# Umbrella or ambiguous ingredient terms requiring manual verification rather than
# assuming either a definite match or cross-expanding unrelated sibling species.
_AMBIGUOUS_ALLERGEN_TERMS: dict[str, tuple[str, ...]] = {
    "almond": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "almonds": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "cashew": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "cashews": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "walnut": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "walnuts": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "hazelnut": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "hazelnuts": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "pistachio": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "pistachios": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "pecan": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "pecans": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "macadamia": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "brazil nut": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "pine nut": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "chestnut": ("tree nut", "tree nuts", "nuts", "mixed nuts"),
    "peanut": ("nuts", "mixed nuts"),
    "peanuts": ("nuts", "mixed nuts"),
    "shrimp": ("shellfish", "crustacean"),
    "prawn": ("shellfish", "crustacean"),
    "prawns": ("shellfish", "crustacean"),
    "crab": ("shellfish", "crustacean"),
    "lobster": ("shellfish", "crustacean"),
    "soy": ("lecithin", "vegetable protein", "hydrolyzed vegetable protein"),
    "wheat": ("modified food starch", "food starch"),
    "gluten": ("modified food starch", "food starch", "dextrin", "maltodextrin"),
}

# Canonical dietary rules mapping to (definite_conflict_terms, ambiguous_verify_terms, additive_category_keys).
_DIETARY_RULE_SPECS: dict[str, dict[str, tuple[str, ...]]] = {
    "vegetarian": {
        "conflicts": (
            "beef",
            "pork",
            "chicken",
            "turkey",
            "lamb",
            "duck",
            "bacon",
            "ham",
            "meat",
            "lard",
            "tallow",
            "suet",
            "gelatin",
            "gelatine",
            "anchovy",
            "anchovies",
            "fish",
            "salmon",
            "tuna",
            "shrimp",
            "crab",
            "lobster",
            "carmine",
            "cochineal",
            "e120",
            "ins 120",
            "e441",
            "ins 441",
            "e542",
            "e904",
            "ins 904",
            "isinglass",
            "animal fat",
            "chicken fat",
            "pork fat",
            "poultry",
            "mutton",
            "goat",
            "veal",
            "broth",
            "chicken broth",
            "beef broth",
            "bone broth",
            "meat extract",
            "beef extract",
            "fish sauce",
            "oyster sauce",
            "collagen",
            "shellac",
        ),
        "ambiguous": (
            "mono- and diglycerides",
            "monoglycerides",
            "diglycerides",
            "e471",
            "ins 471",
            "glycerin",
            "glycerol",
            "stearic acid",
            "magnesium stearate",
            "rennet",
            "enzymes",
            "natural flavor",
            "natural flavors",
            "natural flavoring",
            "natural flavorings",
            "natural flavour",
            "natural flavours",
            "natural flavouring",
            "natural flavourings",
            "natural flavouring substances",
            "natural flavoring substances",
            "nature identical flavoring",
            "nature identical flavouring",
            "nature-identical flavoring",
            "nature-identical flavouring",
            "nature identical flavouring substances",
            "nature-identical flavouring substances",
            "natural and nature identical flavouring substances",
            "natural and nature-identical flavouring substances",
            "flavouring substances",
            "flavoring substances",
            "worcestershire sauce",
            "e631",
            "ins 631",
            "e627",
            "ins 627",
            "e635",
            "ins 635",
            "lecithin",
            "vitamin d3",
            "l-cysteine",
        ),
        "additive_categories": (),
    },
    "vegan": {
        "conflicts": (
            "beef",
            "pork",
            "chicken",
            "turkey",
            "lamb",
            "bacon",
            "ham",
            "meat",
            "lard",
            "tallow",
            "gelatin",
            "gelatine",
            "fish",
            "anchovy",
            "shrimp",
            "crab",
            "carmine",
            "cochineal",
            "e120",
            "ins 120",
            "e441",
            "ins 441",
            "e904",
            "ins 904",
            "collagen",
            *sorted(_MILK_DAIRY_TERMS),
            "egg",
            "eggs",
            "egg white",
            "egg yolk",
            "egg powder",
            "albumin",
            "honey",
            "beeswax",
            "shellac",
        ),
        "ambiguous": (
            "mono- and diglycerides",
            "monoglycerides",
            "diglycerides",
            "e471",
            "ins 471",
            "glycerin",
            "glycerol",
            "stearic acid",
            "magnesium stearate",
            "natural flavor",
            "natural flavors",
            "natural flavoring",
            "natural flavorings",
            "natural flavour",
            "natural flavours",
            "natural flavouring",
            "natural flavourings",
            "natural flavouring substances",
            "natural flavoring substances",
            "nature identical flavoring",
            "nature identical flavouring",
            "nature-identical flavoring",
            "nature-identical flavouring",
            "nature identical flavouring substances",
            "nature-identical flavouring substances",
            "natural and nature identical flavouring substances",
            "natural and nature-identical flavouring substances",
            "flavouring substances",
            "flavoring substances",
            "artificial flavor",
            "artificial flavors",
            "e631",
            "ins 631",
            "e627",
            "ins 627",
            "e635",
            "ins 635",
            "enzymes",
            "lecithin",
            "vitamin d3",
            "l-cysteine",
            "confectioner's glaze",
        ),
        "additive_categories": (),
    },
    "dairy-free": {
        "conflicts": ALLERGEN_SYNONYMS["dairy"],
        "ambiguous": (
            "natural flavor",
            "natural flavors",
            "natural flavour",
            "natural flavours",
            "lactic acid",
            "caramel",
        ),
        "additive_categories": (),
    },
    "lactose-free": {
        "conflicts": (
            "lactose",
            "milk",
            "skim milk",
            "skimmed milk",
            "skimmed milk powder",
            "skim milk powder",
            "whole milk",
            "nonfat milk",
            "nonfat dry milk",
            "milk powder",
            "milk solids",
            "dairy solids",
            "condensed milk",
            "sweetened condensed milk",
            "evaporated milk",
            "whey",
            "whey powder",
            "whey protein",
            "buttermilk",
            "cream",
            "cream powder",
            "yogurt",
            "curd",
            "paneer",
            "khoya",
            "khoa",
            "mawa",
            "dairy",
            "dairy whitener",
        ),
        "ambiguous": (
            "cheese",
            "cheese powder",
            "butter",
            "butterfat",
            "butter oil",
            "milk fat",
            "milkfat",
            "ghee",
            "clarified butter",
            "casein",
            "caseinate",
            "sodium caseinate",
            "calcium caseinate",
        ),
        "additive_categories": (),
    },
    "wheat-free": {
        "conflicts": ALLERGEN_SYNONYMS["wheat"],
        "ambiguous": ("modified food starch", "food starch"),
        "additive_categories": (),
    },
    "gluten-free": {
        "conflicts": ALLERGEN_SYNONYMS["gluten"],
        "ambiguous": (
            "oats",
            "rolled oats",
            "oat flour",
            "flour",
            "modified food starch",
            "food starch",
            "starch",
            "dextrin",
            "maltodextrin",
            "yeast extract",
            "hydrolyzed vegetable protein",
            "natural flavor",
            "natural flavour",
            "caramel color",
            "caramel colour",
        ),
        "additive_categories": (),
    },
    "halal": {
        "conflicts": ("pork", "lard", "bacon", "ham", "swine", "alcohol", "wine", "beer", "rum"),
        "ambiguous": (
            "gelatin",
            "gelatine",
            "mono- and diglycerides",
            "monoglycerides",
            "diglycerides",
            "glycerin",
            "glycerol",
            "stearic acid",
            "enzymes",
            "rennet",
            "vanilla extract",
            "natural flavor",
            "natural flavour",
            "l-cysteine",
        ),
        "additive_categories": (),
    },
    "kosher": {
        "conflicts": (
            "pork",
            "lard",
            "bacon",
            "ham",
            "shellfish",
            "shrimp",
            "prawn",
            "crab",
            "lobster",
            "clam",
            "oyster",
            "mussel",
        ),
        "ambiguous": (
            "gelatin",
            "gelatine",
            "mono- and diglycerides",
            "glycerin",
            "enzymes",
            "rennet",
            "natural flavor",
            "natural flavour",
            "grape juice",
        ),
        "additive_categories": (),
    },
    "nut-free": {
        "conflicts": ALLERGEN_SYNONYMS["nuts"],
        "ambiguous": ("vegetable oil", "natural flavor", "natural flavour"),
        "additive_categories": (),
    },
    "soy-free": {
        "conflicts": ALLERGEN_SYNONYMS["soy"],
        "ambiguous": ("lecithin", "vegetable oil", "tocopherols"),
        "additive_categories": (),
    },
    "egg-free": {
        "conflicts": ALLERGEN_SYNONYMS["egg"],
        "ambiguous": ("lecithin", "albumin"),
        "additive_categories": (),
    },
    "no artificial sweeteners": {
        "conflicts": (
            "aspartame",
            "sucralose",
            "acesulfame potassium",
            "acesulfame k",
            "acesulfame-k",
            "saccharin",
            "sodium saccharin",
            "neotame",
            "advantame",
            "cyclamate",
            "sodium cyclamate",
            "artificial sweetener",
            "artificial sweeteners",
            "e950",
            "e951",
            "e952",
            "e954",
            "e955",
            "e961",
            "e962",
            "ins 950",
            "ins 951",
            "ins 952",
            "ins 954",
            "ins 955",
            "ins 961",
            "ins 962",
        ),
        "ambiguous": (
            "stevia",
            "steviol glycosides",
            "rebiana",
            "monk fruit",
            "erythritol",
            "xylitol",
            "sorbitol",
            "maltitol",
        ),
        "additive_categories": ("sweetener",),
    },
    "sugar-free": {
        "conflicts": (
            "sugar",
            "cane sugar",
            "brown sugar",
            "high fructose corn syrup",
            "corn syrup",
            "glucose",
            "fructose",
            "sucrose",
            "dextrose",
            "maltose",
            "honey",
            "agave",
            "molasses",
        ),
        "ambiguous": ("maltodextrin",),
        "additive_categories": (),
    },
    "no preservatives": {
        "conflicts": (
            "sodium benzoate",
            "potassium sorbate",
            "calcium propionate",
            "sodium propionate",
            "sorbic acid",
            "benzoic acid",
            "sodium nitrite",
            "sodium nitrate",
            "sodium metabisulfite",
            "potassium metabisulfite",
            "sulfur dioxide",
            "bha",
            "bht",
            "tbhq",
            "e200",
            "e202",
            "e210",
            "e211",
            "e220",
            "e221",
            "e223",
            "e224",
            "e249",
            "e250",
            "e251",
            "e252",
            "e282",
            "e319",
            "e320",
            "e321",
            "ins 202",
            "ins 211",
            "ins 223",
            "ins 282",
            "ins 319",
            "ins 320",
            "ins 321",
        ),
        "ambiguous": (),
        "additive_categories": ("preservative",),
    },
    "no artificial colours": {
        "conflicts": (
            "red 40",
            "allura red",
            "yellow 5",
            "tartrazine",
            "yellow 6",
            "sunset yellow",
            "sunset yellow fcf",
            "blue 1",
            "brilliant blue",
            "brilliant blue fcf",
            "blue 2",
            "indigo carmine",
            "erythrosine",
            "ponceau 4r",
            "carmoisine",
            "quinoline yellow",
            "caramel colour",
            "caramel color",
            "artificial color",
            "artificial colour",
            "artificial colors",
            "artificial colours",
            "synthetic food colour",
            "synthetic food color",
            "e102",
            "e104",
            "e110",
            "e122",
            "e123",
            "e124",
            "e127",
            "e129",
            "e132",
            "e133",
            "e150c",
            "e150d",
            "ins 102",
            "ins 110",
            "ins 122",
            "ins 124",
            "ins 127",
            "ins 129",
            "ins 132",
            "ins 133",
        ),
        "ambiguous": (),
        "additive_categories": ("colour",),
    },
    "ketogenic": {
        "conflicts": (
            "sugar",
            "cane sugar",
            "brown sugar",
            "high fructose corn syrup",
            "corn syrup",
            "glucose",
            "fructose",
            "sucrose",
            "dextrose",
            "maltodextrin",
            "maltose",
            "honey",
            "wheat flour",
            "refined wheat flour",
            "maida",
            "atta",
            "rice flour",
            "cornflour",
            "potato",
        ),
        "ambiguous": ("starch", "modified food starch", "oats"),
        "additive_categories": (),
    },
    "low-sodium": {
        "conflicts": (
            "salt",
            "iodised salt",
            "iodized salt",
            "black salt",
            "sea salt",
            "rock salt",
            "monosodium glutamate",
            "msg",
            "sodium benzoate",
            "soy sauce",
            "brine",
            "sodium bicarbonate",
            "baking soda",
        ),
        "ambiguous": (
            "sodium citrate",
            "sodium acid pyrophosphate",
            "disodium inosinate",
            "disodium guanylate",
        ),
        "additive_categories": (),
    },
}

_RULE_ALIASES: dict[str, str] = {
    "no dairy": "dairy-free",
    "dairy free": "dairy-free",
    "lactose free": "lactose-free",
    "gluten free": "gluten-free",
    "no gluten": "gluten-free",
    "celiac": "gluten-free",
    "wheat free": "wheat-free",
    "no wheat": "wheat-free",
    "nut free": "nut-free",
    "no nuts": "nut-free",
    "soy free": "soy-free",
    "no soy": "soy-free",
    "egg free": "egg-free",
    "no eggs": "egg-free",
    "sugar free": "sugar-free",
    "no added sugar": "sugar-free",
    "no sweeteners": "no artificial sweeteners",
    "no artificial sweetener": "no artificial sweeteners",
    "no artificial sweetners": "no artificial sweeteners",
    "no artificial sweetner": "no artificial sweeteners",
    "artificial sweetners": "no artificial sweeteners",
    "no sweetners": "no artificial sweeteners",
    "no artificial colors": "no artificial colours",
    "no colours": "no artificial colours",
    "no colors": "no artificial colours",
    "pescatarian": "pescatarian",
    "keto": "ketogenic",
    "low sodium": "low-sodium",
    "low salt": "low-sodium",
    "halal": "halal",
    "kosher": "kosher",
}

_DIETARY_RULE_SPECS["pescatarian"] = {
    "conflicts": (
        "beef",
        "pork",
        "chicken",
        "turkey",
        "lamb",
        "duck",
        "bacon",
        "ham",
        "meat",
        "lard",
        "tallow",
        "gelatin",
        "gelatine",
    ),
    "ambiguous": (
        "mono- and diglycerides",
        "glycerin",
        "natural flavor",
        "natural flavour",
        "enzymes",
    ),
    "additive_categories": (),
}


@dataclass(frozen=True)
class OCRQualityContext:
    """Optional OCR extraction quality metadata for uncertainty-aware assessment."""

    is_ocr_input: bool = False
    ingredients_section_found: bool = True
    is_blurry: bool = False
    average_confidence: float = 1.0
    user_edited: bool = False
    data_source: str = ""


@dataclass(frozen=True)
class NutritionFacts:
    """Structured nutrition facts extracted from label OCR or user entry."""

    calories: float | None = None
    total_sugar_g: float | None = None
    added_sugar_g: float | None = None
    sodium_mg: float | None = None
    protein_g: float | None = None
    total_fat_g: float | None = None
    saturated_fat_g: float | None = None
    fiber_g: float | None = None
    serving_size: str | None = None
    trans_fat_g: float | None = None
    cholesterol_mg: float | None = None
    total_carbohydrates_g: float | None = None
    value_basis: str = "per_serving"
    units: dict[str, str] | None = None
    is_confirmed: bool = False
    data_source: str = ""

    def has_any_values(self) -> bool:
        """Return True if at least one quantitative nutrition metric is populated."""
        numeric_fields = (
            self.calories,
            self.total_fat_g,
            self.saturated_fat_g,
            self.trans_fat_g,
            self.cholesterol_mg,
            self.sodium_mg,
            self.total_carbohydrates_g,
            self.fiber_g,
            self.total_sugar_g,
            self.added_sugar_g,
            self.protein_g,
        )
        return any(val is not None for val in numeric_fields)

    def missing_fields(self) -> tuple[str, ...]:
        """Return human-readable names of unavailable nutrition fields."""
        checks = (
            ("Serving size", self.serving_size),
            ("Calories", self.calories),
            ("Total fat", self.total_fat_g),
            ("Saturated fat", self.saturated_fat_g),
            ("Trans fat", self.trans_fat_g),
            ("Cholesterol", self.cholesterol_mg),
            ("Sodium", self.sodium_mg),
            ("Total carbohydrates", self.total_carbohydrates_g),
            ("Dietary fiber", self.fiber_g),
            ("Total sugars", self.total_sugar_g),
            ("Added sugars", self.added_sugar_g),
            ("Protein", self.protein_g),
        )
        return tuple(
            label
            for label, value in checks
            if value is None or (isinstance(value, str) and not value.strip())
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize NutritionFacts for database persistence."""
        return {
            "serving_size": self.serving_size,
            "value_basis": self.value_basis,
            "is_confirmed": self.is_confirmed,
            "data_source": self.data_source,
            "calories": self.calories,
            "total_fat_g": self.total_fat_g,
            "saturated_fat_g": self.saturated_fat_g,
            "trans_fat_g": self.trans_fat_g,
            "cholesterol_mg": self.cholesterol_mg,
            "sodium_mg": self.sodium_mg,
            "total_carbohydrates_g": self.total_carbohydrates_g,
            "fiber_g": self.fiber_g,
            "total_sugar_g": self.total_sugar_g,
            "added_sugar_g": self.added_sugar_g,
            "protein_g": self.protein_g,
            "units": dict(self.units) if self.units else {},
        }


@dataclass(frozen=True)
class NutritionalGoalThresholds:
    """Explicit, configurable per-serving reference benchmarks (informational only).

    These thresholds are reference points aligned with common food-labeling
    benchmarks (such as FDA <=140 mg low-sodium and 50 g daily added-sugar
    reference) and are not universal medical or health prescriptions.
    """

    low_sugar_total_g: float = 5.0
    higher_sugar_total_g: float = 12.0
    higher_added_sugar_g: float = 5.0
    low_sodium_mg: float = 140.0
    higher_sodium_mg: float = 400.0
    moderate_calories_kcal: float = 250.0
    higher_calories_kcal: float = 400.0
    meaningful_protein_g: float = 10.0


@dataclass(frozen=True)
class AllergyFinding:
    """Result of checking one registered allergy against label text."""

    allergen_name: str
    severity: str
    status: str
    matched_terms: tuple[str, ...]
    match_sources: tuple[str, ...]
    reason: str
    evidence_type: str = ""


@dataclass(frozen=True)
class DietaryFinding:
    """Result of checking one dietary restriction or dietary preference."""

    rule_name: str
    source_type: str
    status: str
    matched_terms: tuple[str, ...]
    reason: str
    evidence_type: str = ""


@dataclass(frozen=True)
class NutritionalGoalFinding:
    """Result of evaluating the user's nutritional goal with available data."""

    goal_name: str
    status: str
    reason: str
    observations: tuple[str, ...]
    requires_caution: bool = False


@dataclass(frozen=True)
class PersonalizedAssessmentResult:
    """Complete explainable personalized assessment for a specific user."""

    overall_suitability: str
    overall_summary: str
    allergy_findings: tuple[AllergyFinding, ...]
    restriction_findings: tuple[DietaryFinding, ...]
    preference_finding: DietaryFinding | None
    nutritional_goal_finding: NutritionalGoalFinding
    predicted_additive_categories: tuple[str, ...]
    reasons: tuple[str, ...]
    uncertainties: tuple[str, ...]
    text_incomplete: bool = False
    data_source: str = "manual_text"

    def to_dict(self) -> dict[str, Any]:
        """Convert assessment to a JSON-serializable dictionary for persistence."""
        return {
            "overall_suitability": self.overall_suitability,
            "overall_summary": self.overall_summary,
            "allergy_findings": [
                {
                    "allergen_name": f.allergen_name,
                    "severity": f.severity,
                    "status": f.status,
                    "matched_terms": list(f.matched_terms),
                    "match_sources": list(f.match_sources),
                    "reason": f.reason,
                    "evidence_type": f.evidence_type,
                }
                for f in self.allergy_findings
            ],
            "restriction_findings": [
                {
                    "rule_name": f.rule_name,
                    "source_type": f.source_type,
                    "status": f.status,
                    "matched_terms": list(f.matched_terms),
                    "reason": f.reason,
                    "evidence_type": f.evidence_type,
                }
                for f in self.restriction_findings
            ],
            "preference_finding": (
                {
                    "rule_name": self.preference_finding.rule_name,
                    "source_type": self.preference_finding.source_type,
                    "status": self.preference_finding.status,
                    "matched_terms": list(self.preference_finding.matched_terms),
                    "reason": self.preference_finding.reason,
                    "evidence_type": self.preference_finding.evidence_type,
                }
                if self.preference_finding is not None
                else None
            ),
            "nutritional_goal_finding": {
                "goal_name": self.nutritional_goal_finding.goal_name,
                "status": self.nutritional_goal_finding.status,
                "reason": self.nutritional_goal_finding.reason,
                "observations": list(self.nutritional_goal_finding.observations),
            },
            "predicted_additive_categories": list(self.predicted_additive_categories),
            "reasons": list(self.reasons),
            "uncertainties": list(self.uncertainties),
            "data_source": self.data_source,
        }


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _find_matching_terms(text: str, candidates: Sequence[str]) -> list[str]:
    """Find whole-word/phrase matches in ``text`` preserving candidate order."""
    if not text or not candidates:
        return []
    normalized = _normalize_text(text)
    matches: list[str] = []
    seen: set[str] = set()
    for term in candidates:
        cleaned = _normalize_text(term)
        if not cleaned or cleaned in seen:
            continue
        pattern = r"(?<![a-z0-9])" + re.escape(cleaned) + r"(?![a-z0-9])"
        if re.search(pattern, normalized):
            matches.append(cleaned)
            seen.add(cleaned)
    return _dedupe_overlapping_matches(matches)


def _is_ocr_incomplete(
    ingredient_text: str,
    ocr_context: OCRQualityContext | None,
) -> tuple[bool, list[str]]:
    """Assess whether OCR or input text shows signs of incompleteness or low quality."""
    notes: list[str] = []
    incomplete = False
    stripped = ingredient_text.strip()

    if len(stripped) < 12:
        incomplete = True
        notes.append(
            "The ingredient text is very short and may be incomplete."
        )
    elif stripped.endswith((",", "-", ":", "...")):
        incomplete = True
        notes.append(
            "The ingredient text appears truncated at the end."
        )
    elif re.search(r"(?:https?://|www\.|facebook\.com|instagram\.com|find\s+us\s+on)", stripped, re.I):
        incomplete = True
        notes.append(
            "The supplied text contains packaging/promotional details rather than verified ingredients."
        )

    if ocr_context is not None and ocr_context.is_ocr_input:
        if ocr_context.is_blurry:
            incomplete = True
            notes.append(
                "OCR input image was flagged as blurry, so characters or allergen lines may be misread."
            )
        if ocr_context.average_confidence < 0.70:
            incomplete = True
            notes.append(
                f"OCR recognition confidence was low ({ocr_context.average_confidence * 100:.1f}%)."
            )
        if not ocr_context.ingredients_section_found:
            incomplete = True
            notes.append(
                "No explicit 'Ingredients:' heading was detected during OCR extraction."
            )

    return incomplete, notes


def _dedupe_terms(terms: Sequence[str]) -> tuple[str, ...]:
    deduped: list[str] = []
    seen: set[str] = set()
    for term in terms:
        cleaned = _normalize_text(term)
        if cleaned and cleaned not in seen:
            deduped.append(cleaned)
            seen.add(cleaned)
    return tuple(deduped)


def _expand_allergen_terms_detailed(
    allergen_name: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(exact_terms, related_ambiguous_terms)`` without cross-expanding tree nuts."""
    key = _normalize_text(allergen_name)
    exact: list[str] = [key]
    if key.endswith("s") and len(key) > 3:
        exact.append(key[:-1])
    elif key:
        exact.append(f"{key}s")

    ambiguous: list[str] = []
    if key in ALLERGEN_SYNONYMS:
        exact.extend(ALLERGEN_SYNONYMS[key])
    else:
        for syn_key in ALLERGEN_SYNONYMS:
            # Match whole-phrase allergen keys contained in compound user entries (e.g., "Soy / Wheat").
            if re.search(r"(?<![a-z0-9])" + re.escape(syn_key) + r"(?![a-z0-9])", key):
                exact.extend(ALLERGEN_SYNONYMS[syn_key])

    if key in _AMBIGUOUS_ALLERGEN_TERMS:
        ambiguous.extend(_AMBIGUOUS_ALLERGEN_TERMS[key])
    else:
        for amb_key, amb_terms in _AMBIGUOUS_ALLERGEN_TERMS.items():
            if re.search(r"(?<![a-z0-9])" + re.escape(amb_key) + r"(?![a-z0-9])", key):
                ambiguous.extend(amb_terms)

    exact_tuple = _dedupe_terms(exact)
    exact_set = set(exact_tuple)
    ambiguous_tuple = tuple(t for t in _dedupe_terms(ambiguous) if t not in exact_set)
    return (exact_tuple, ambiguous_tuple)


def _expand_allergen_terms(allergen_name: str) -> tuple[str, ...]:
    """Return exact allergen terms plus known derivatives."""
    exact_terms, _ = _expand_allergen_terms_detailed(allergen_name)
    return exact_terms


def _resolve_data_source(ocr_context: OCRQualityContext | None) -> str:
    if ocr_context is not None and ocr_context.data_source:
        return ocr_context.data_source
    if ocr_context is not None and ocr_context.is_ocr_input:
        return "image_ocr"
    return "manual_text"


def _origin_phrase_for_source(data_source: str) -> str:
    if data_source == "product_dataset":
        return "in the product dataset"
    if data_source == "image_ocr":
        return "on the uploaded food label"
    return "in the allergen declaration"


def _split_allergen_declaration(allergen_declaration: str) -> tuple[str, str]:
    """Separate explicit CONTAINS declarations from MAY CONTAIN precautionary traces."""
    raw = (allergen_declaration or "").strip()
    if not raw:
        return ("", "")

    clause_re = re.compile(
        r"(?i)\b(?:may\s+contain(?:\s+traces(?:\s+of)?)?|contains|processed\s+in\s+a\s+facility|manufactured\s+(?:on|in)\s+(?:shared\s+)?equipment)\b"
    )
    matches = list(clause_re.finditer(raw))
    if not matches:
        return (raw, "")

    contains_parts: list[str] = []
    may_contain_parts: list[str] = []
    if matches[0].start() > 0:
        lead = raw[: matches[0].start()].strip(" .;:\n")
        if lead:
            contains_parts.append(lead)

    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        segment = raw[match.start() : end].strip(" .;:\n")
        head = match.group(0).lower()
        if head.startswith("may") or head.startswith("processed") or head.startswith("manufactured"):
            may_contain_parts.append(segment)
        else:
            contains_parts.append(segment)

    return (". ".join(contains_parts), ". ".join(may_contain_parts))


def _separate_inline_allergen_notes(ingredient_text: str) -> tuple[str, str, str]:
    """Split trailing allergen/may-contain clauses embedded inside ingredient text."""
    raw = (ingredient_text or "").strip()
    if not raw:
        return ("", "", "")

    inline_decl_re = re.compile(
        r"(?i)(?:^|[.;\n]\s*)(?:allergen(?:\s+(?:information|advice|declaration))?\s*[:\-]|may\s+contain(?:\s+traces(?:\s+of)?)?|processed\s+in\s+a\s+facility|manufactured\s+(?:on|in)\s+(?:shared\s+)?equipment)\b"
    )
    match = inline_decl_re.search(raw)
    if not match:
        return (raw, "", "")

    clean_ing = raw[: match.start()].strip(" .;:\n")
    tail = raw[match.start() :].lstrip(" .;:\n")
    tail_cleaned = re.sub(
        r"(?i)^allergen(?:\s+(?:information|advice|declaration))?\s*[:\-]\s*",
        "",
        tail,
    ).strip()
    contains_part, may_contain_part = _split_allergen_declaration(tail_cleaned)
    return (clean_ing, contains_part, may_contain_part)


def _contains_milk_term(terms: Sequence[str]) -> bool:
    return any(term.lower() in _MILK_DAIRY_TERMS for term in terms)


def _dedupe_overlapping_matches(matches: Sequence[str]) -> list[str]:
    """Keep the most specific matched phrases when shorter terms are strict substrings of another match."""
    unique = list(dict.fromkeys(matches))
    if len(unique) <= 1:
        return unique
    kept: list[str] = []
    for cand in unique:
        if any(cand != other and re.search(r"(?<![a-z0-9])" + re.escape(cand) + r"(?![a-z0-9])", other) for other in unique):
            continue
        kept.append(cand)
    return kept or unique


def assess_allergies(
    ingredient_text: str,
    allergen_declaration: str,
    allergies: Sequence[AllergyRecord],
    ocr_context: OCRQualityContext | None = None,
) -> tuple[tuple[AllergyFinding, ...], list[str]]:
    """Evaluate user's registered allergies against allergen declarations and ingredient text."""
    uncertainties: list[str] = []
    if not allergies:
        uncertainties.append("No allergies are registered in your profile.")
        return ((), uncertainties)

    effective_source = _resolve_data_source(ocr_context)
    if effective_source == "image_ocr":
        decl_source_label = "OCR Allergen Declaration"
    elif effective_source == "product_dataset":
        decl_source_label = "Dataset Allergen Declaration"
    else:
        decl_source_label = "Provided Allergen Declaration"

    incomplete, quality_notes = _is_ocr_incomplete(ingredient_text, ocr_context)
    uncertainties.extend(quality_notes)

    has_declaration = bool(allergen_declaration and allergen_declaration.strip())
    if not has_declaration:
        if effective_source == "image_ocr":
            uncertainties.append(
                "No separate allergen declaration was extracted."
            )
        elif effective_source == "product_dataset":
            uncertainties.append(
                "Allergen and trace tags are unavailable in the dataset for this product."
            )
        else:
            uncertainties.append(
                "No separate allergen declaration was provided."
            )

    findings: list[AllergyFinding] = []
    combined_for_specific_lecithin = f"{ingredient_text}\n{allergen_declaration}"
    has_qualified_lecithin = bool(
        _find_matching_terms(
            combined_for_specific_lecithin,
            ("soy lecithin", "soya lecithin", "sunflower lecithin"),
        )
    )

    ing_body, inline_contains, inline_may_contain = _separate_inline_allergen_notes(ingredient_text)
    raw_contains_decl, raw_may_contain_decl = _split_allergen_declaration(allergen_declaration)
    contains_decl_text = "\n".join(p for p in (raw_contains_decl, inline_contains) if p)
    may_contain_decl_text = "\n".join(p for p in (raw_may_contain_decl, inline_may_contain) if p)
    origin_phrase = _origin_phrase_for_source(effective_source)

    for entry in allergies:
        display_allergen = entry.allergen_name[:1].upper() + entry.allergen_name[1:]
        exact_terms, ambiguous_terms = _expand_allergen_terms_detailed(entry.allergen_name)
        ing_matches = _find_matching_terms(ing_body, exact_terms)
        contains_matches = _find_matching_terms(contains_decl_text, exact_terms)
        trace_matches = _find_matching_terms(may_contain_decl_text, exact_terms)

        sources: list[str] = []
        matched: list[str] = []
        if contains_matches or trace_matches:
            sources.append(decl_source_label)
        for term in [*contains_matches, *trace_matches]:
            if term not in matched:
                matched.append(term)
        if ing_matches:
            sources.append("Ingredient Text")
            for term in ing_matches:
                if term not in matched:
                    matched.append(term)

        filtered_ambiguous = (
            [t for t in ambiguous_terms if t != "lecithin"]
            if has_qualified_lecithin
            else list(ambiguous_terms)
        )
        ambig_contains = _find_matching_terms(contains_decl_text, filtered_ambiguous)
        ambig_trace = _find_matching_terms(may_contain_decl_text, filtered_ambiguous)
        ambig_ing = _find_matching_terms(ing_body, filtered_ambiguous)
        ambig_matched: list[str] = []
        ambig_sources: list[str] = []
        if ambig_contains or ambig_trace:
            ambig_sources.append(decl_source_label)
        for term in [*ambig_contains, *ambig_trace]:
            if term not in ambig_matched:
                ambig_matched.append(term)
        if ambig_ing:
            ambig_sources.append("Ingredient Text")
            for term in ambig_ing:
                if term not in ambig_matched:
                    ambig_matched.append(term)

        if matched:
            if ing_matches:
                ev_type = EVIDENCE_INGREDIENT
                if _contains_milk_term(ing_matches) and entry.allergen_name.strip().lower() in {"milk", "dairy", "lactose"}:
                    reason = (
                        f"Milk-derived ingredient detected in the ingredient list ({', '.join(ing_matches)}) "
                        f"for registered allergy '{entry.allergen_name}' ({entry.severity})."
                    )
                else:
                    reason = (
                        f"Matched '{', '.join(ing_matches)}' in the ingredient list for registered allergy "
                        f"'{entry.allergen_name}' ({entry.severity})."
                    )
                if contains_matches:
                    reason += f" Also declared under CONTAINS ({', '.join(contains_matches)})."
            elif contains_matches:
                ev_type = EVIDENCE_CONTAINS
                reason = (
                    f"Declared under CONTAINS {origin_phrase}: {', '.join(contains_matches)} "
                    f"(matches registered allergy '{entry.allergen_name}', {entry.severity})."
                )
            else:
                ev_type = EVIDENCE_MAY_CONTAIN
                if _contains_milk_term(trace_matches) or entry.allergen_name.strip().lower() in {"milk", "dairy", "lactose"}:
                    reason = (
                        f"Precautionary milk cross-contact warning is recorded {origin_phrase} "
                        f"(MAY CONTAIN: {', '.join(trace_matches)}) for registered allergy '{entry.allergen_name}' ({entry.severity})."
                    )
                else:
                    reason = (
                        f"Precautionary {entry.allergen_name.lower()} cross-contact warning is recorded {origin_phrase} "
                        f"(MAY CONTAIN: {', '.join(trace_matches)}) for registered allergy '{entry.allergen_name}' ({entry.severity})."
                    )
            findings.append(
                AllergyFinding(
                    allergen_name=entry.allergen_name,
                    severity=entry.severity,
                    status=ALLERGY_CONFLICT,
                    matched_terms=tuple(matched),
                    match_sources=tuple(sources),
                    reason=reason,
                    evidence_type=ev_type,
                )
            )
        elif ambig_matched:
            ev_type = EVIDENCE_MAY_CONTAIN if (ambig_trace and not ambig_ing and not ambig_contains) else EVIDENCE_UNAVAILABLE
            findings.append(
                AllergyFinding(
                    allergen_name=entry.allergen_name,
                    severity=entry.severity,
                    status=ALLERGY_UNABLE,
                    matched_terms=tuple(ambig_matched),
                    match_sources=tuple(ambig_sources),
                    reason=(
                        f"Ambiguous term '{', '.join(ambig_matched)}' detected in "
                        f"{' and '.join(ambig_sources)}, which may involve '{entry.allergen_name}'."
                    ),
                    evidence_type=ev_type,
                )
            )
        elif incomplete:
            findings.append(
                AllergyFinding(
                    allergen_name=entry.allergen_name,
                    severity=entry.severity,
                    status=ALLERGY_UNABLE,
                    matched_terms=(),
                    match_sources=(),
                    reason=(
                        f"{display_allergen}: Extracted ingredient text appears incomplete."
                    ),
                    evidence_type=EVIDENCE_UNAVAILABLE,
                )
            )
        elif not has_declaration:
            findings.append(
                AllergyFinding(
                    allergen_name=entry.allergen_name,
                    severity=entry.severity,
                    status=ALLERGY_UNABLE,
                    matched_terms=(),
                    match_sources=(),
                    reason=(
                        f"{display_allergen}: No direct match identified in the extracted "
                        "ingredient information; allergen declaration is unavailable."
                    ),
                    evidence_type=EVIDENCE_UNAVAILABLE,
                )
            )
        else:
            findings.append(
                AllergyFinding(
                    allergen_name=entry.allergen_name,
                    severity=entry.severity,
                    status=ALLERGY_NO_MATCH,
                    matched_terms=(),
                    match_sources=(),
                    reason=(
                        f"{display_allergen}: No direct match identified in the extracted "
                        "ingredient information or allergen declaration."
                    ),
                    evidence_type="",
                )
            )

    return (tuple(findings), uncertainties)


def _resolve_canonical_rule_key(rule_name: str) -> str | None:
    key = _normalize_text(rule_name)
    if key in _DIETARY_RULE_SPECS:
        return key
    if key in _RULE_ALIASES:
        return _RULE_ALIASES[key]
    for spec_key in _DIETARY_RULE_SPECS:
        if spec_key in key:
            return spec_key
    return None


def _resolve_rule_spec(rule_name: str) -> dict[str, tuple[str, ...]] | None:
    canonical = _resolve_canonical_rule_key(rule_name)
    if canonical is None:
        return None
    return _DIETARY_RULE_SPECS.get(canonical)


def _evaluate_single_dietary_rule(
    rule_name: str,
    source_type: str,
    ingredient_text: str,
    allergen_declaration: str,
    prediction: PredictionResult,
    data_source: str = "manual_text",
    incomplete_text: bool = False,
    nutrition_facts: NutritionFacts | None = None,
) -> DietaryFinding:
    """Evaluate one dietary restriction or dietary preference with channel-specific evidence."""
    ing_body, inline_contains, inline_may_contain = _separate_inline_allergen_notes(ingredient_text)
    raw_contains_text, raw_may_contain_text = _split_allergen_declaration(allergen_declaration)
    contains_text = "\n".join(p for p in (raw_contains_text, inline_contains) if p)
    may_contain_text = "\n".join(p for p in (raw_may_contain_text, inline_may_contain) if p)
    combined_non_trace = f"{ing_body}\n{contains_text}".strip()
    combined_all = f"{ing_body}\n{contains_text}\n{may_contain_text}".strip()
    origin_phrase = _origin_phrase_for_source(data_source)
    canonical_key = _resolve_canonical_rule_key(rule_name)
    spec = _DIETARY_RULE_SPECS.get(canonical_key) if canonical_key else None

    def _format_ingredient_reason(terms: Sequence[str]) -> str:
        if _contains_milk_term(terms):
            if canonical_key == "lactose-free" and "lactose" in [t.lower() for t in terms]:
                return (
                    "Lactose and milk-derived ingredient detected in the ingredient list "
                    f"({', '.join(terms)})."
                )
            return f"Milk-derived ingredient detected in the ingredient list ({', '.join(terms)})."
        return f"Incompatible ingredient(s) detected in the ingredient list: {', '.join(terms)}."

    def _format_trace_reason(terms: Sequence[str]) -> str:
        if _contains_milk_term(terms):
            return (
                f"Precautionary milk cross-contact warning is recorded {origin_phrase} "
                f"(MAY CONTAIN: {', '.join(terms)})."
            )
        return (
            f"Precautionary {', '.join(terms)} cross-contact warning is recorded {origin_phrase} "
            f"(MAY CONTAIN: {', '.join(terms)})."
        )

    if spec is None:
        # Handle custom user restrictions like "No MSG", "Avoid palm oil", "No carrageenan".
        cleaned = _normalize_text(rule_name)
        target_phrase = re.sub(
            r"^(?:no|avoid|free\s+of|without|exclude)\s+",
            "",
            cleaned,
        ).strip()
        if not target_phrase:
            return DietaryFinding(
                rule_name=rule_name,
                source_type=source_type,
                status=DIET_VERIFY,
                matched_terms=(),
                reason=f"Rule '{rule_name}' requires manual ingredient review.",
                evidence_type="",
            )

        custom_terms = [target_phrase]
        if target_phrase in ALLERGEN_SYNONYMS:
            custom_terms.extend(ALLERGEN_SYNONYMS[target_phrase])
        ing_hits = _find_matching_terms(ing_body, custom_terms)
        contains_hits = _find_matching_terms(contains_text, custom_terms)
        trace_hits = _find_matching_terms(may_contain_text, custom_terms)
        if ing_hits:
            return DietaryFinding(
                rule_name=rule_name,
                source_type=source_type,
                status=DIET_CONFLICT,
                matched_terms=tuple(ing_hits),
                reason=_format_ingredient_reason(ing_hits),
                evidence_type=EVIDENCE_INGREDIENT,
            )
        if contains_hits:
            return DietaryFinding(
                rule_name=rule_name,
                source_type=source_type,
                status=DIET_CONFLICT,
                matched_terms=tuple(contains_hits),
                reason=(
                    f"Allergen declared under CONTAINS {origin_phrase}: {', '.join(contains_hits)}."
                ),
                evidence_type=EVIDENCE_CONTAINS,
            )
        if trace_hits:
            return DietaryFinding(
                rule_name=rule_name,
                source_type=source_type,
                status=DIET_VERIFY,
                matched_terms=tuple(trace_hits),
                reason=_format_trace_reason(trace_hits),
                evidence_type=EVIDENCE_MAY_CONTAIN,
            )
        if incomplete_text or not ingredient_text.strip():
            return DietaryFinding(
                rule_name=rule_name,
                source_type=source_type,
                status=DIET_UNABLE,
                matched_terms=(),
                reason=(
                    f"Unable to reliably rule out conflicts for '{rule_name}' because "
                    "ingredient information is missing, incomplete, or unverified."
                ),
                evidence_type=EVIDENCE_UNAVAILABLE,
            )
        return DietaryFinding(
            rule_name=rule_name,
            source_type=source_type,
            status=DIET_NO_CONFLICT,
            matched_terms=(),
            reason=(
                f"No direct match for '{target_phrase}' was detected in the supplied text."
            ),
            evidence_type="",
        )

    ing_conflicts = _find_matching_terms(ing_body, spec["conflicts"])
    contains_conflicts = _find_matching_terms(contains_text, spec["conflicts"])
    trace_conflicts = _find_matching_terms(may_contain_text, spec["conflicts"])

    # Avoid false conflict on "soy lecithin" vs generic "lecithin" for vegan/vegetarian,
    # while preserving "lecithin" ambiguity when unqualified.
    ambiguous_candidates = list(spec["ambiguous"])
    if "lecithin" in ambiguous_candidates and _find_matching_terms(
        combined_non_trace, ("soy lecithin", "soya lecithin", "sunflower lecithin")
    ):
        ambiguous_candidates = [t for t in ambiguous_candidates if t != "lecithin"]

    if "flour" in ambiguous_candidates:
        # Remove plain "flour" ambiguity when every "flour" mention is explicitly non-gluten.
        stripped_non_gluten_flours = re.sub(
            r"(?i)\b(?:rice|corn|tapioca|potato|chickpea|gram|almond|coconut|soy|soya|sorghum|millet|buckwheat|quinoa|cassava)\s+flour\b",
            "",
            combined_all,
        )
        if not re.search(r"(?<![a-z0-9])flour(?![a-z0-9])", stripped_non_gluten_flours, re.I):
            ambiguous_candidates = [t for t in ambiguous_candidates if t != "flour"]

    ambiguous_matches = _find_matching_terms(combined_all, ambiguous_candidates)

    predicted_keys = {item.key for item in prediction.predicted_categories}
    matched_categories = [
        cat for cat in spec["additive_categories"] if cat in predicted_keys
    ]

    if ing_conflicts:
        return DietaryFinding(
            rule_name=rule_name,
            source_type=source_type,
            status=DIET_CONFLICT,
            matched_terms=tuple(ing_conflicts),
            reason=_format_ingredient_reason(ing_conflicts),
            evidence_type=EVIDENCE_INGREDIENT,
        )

    if contains_conflicts:
        return DietaryFinding(
            rule_name=rule_name,
            source_type=source_type,
            status=DIET_CONFLICT,
            matched_terms=tuple(contains_conflicts),
            reason=(
                f"Allergen declared under CONTAINS {origin_phrase}: "
                f"{', '.join(contains_conflicts)}."
            ),
            evidence_type=EVIDENCE_CONTAINS,
        )

    if trace_conflicts:
        return DietaryFinding(
            rule_name=rule_name,
            source_type=source_type,
            status=DIET_VERIFY,
            matched_terms=tuple(trace_conflicts),
            reason=_format_trace_reason(trace_conflicts),
            evidence_type=EVIDENCE_MAY_CONTAIN,
        )

    if matched_categories:
        cat_labels = ", ".join(matched_categories)
        if canonical_key == "no artificial sweeteners":
            cat_reason = (
                "DistilBERT flagged sweetener functional category; specific sweetener source "
                "could not be confirmed as nutritive or artificial."
            )
        else:
            cat_reason = (
                f"Predicted additive category ({cat_labels}) has inconclusive origin for '{rule_name}'."
            )
        return DietaryFinding(
            rule_name=rule_name,
            source_type=source_type,
            status=DIET_VERIFY,
            matched_terms=tuple(matched_categories),
            reason=cat_reason,
            evidence_type="",
        )

    if ambiguous_matches:
        matched_str = ", ".join(ambiguous_matches)
        if canonical_key in ("vegetarian", "vegan", "pescatarian"):
            ambig_reason = (
                f"{matched_str.capitalize()} was identified, but its source could not be "
                "established from the available information."
            )
        elif canonical_key == "lactose-free":
            ambig_reason = (
                f"Dairy-derived ingredient ({matched_str}) detected; actual lactose content "
                "depends on processing and cannot be confirmed from ingredients alone."
            )
        else:
            ambig_reason = (
                f"Ingredient origin classification is inconclusive for {matched_str}."
            )
        return DietaryFinding(
            rule_name=rule_name,
            source_type=source_type,
            status=DIET_VERIFY,
            matched_terms=tuple(ambiguous_matches),
            reason=ambig_reason,
            evidence_type="",
        )

    if incomplete_text or not ingredient_text.strip():
        return DietaryFinding(
            rule_name=rule_name,
            source_type=source_type,
            status=DIET_UNABLE,
            matched_terms=(),
            reason=(
                f"Ingredient information is insufficient to confirm {rule_name}."
            ),
            evidence_type=EVIDENCE_UNAVAILABLE,
        )

    # Quantitative Nutrition Facts verification for Ketogenic and Low-Sodium dietary rules.
    if canonical_key in ("ketogenic", "low-sodium") and nutrition_facts is not None:
        scaled_vals, eval_mode, _ = _resolve_goal_nutrition_basis(nutrition_facts)
        if canonical_key == "ketogenic" and scaled_vals.get("total_carbohydrates_g") is not None:
            carbs_val = scaled_vals["total_carbohydrates_g"]
            assert carbs_val is not None
            if eval_mode in ("per_serving", "converted_serving") and carbs_val > 10.0:
                return DietaryFinding(
                    rule_name=rule_name,
                    source_type=source_type,
                    status=DIET_CONFLICT,
                    matched_terms=("total carbohydrates",),
                    reason=f"Total carbohydrates ({carbs_val:.1f} g/serving) exceed typical ketogenic limits.",
                    evidence_type="",
                )
        if canonical_key == "low-sodium" and scaled_vals.get("sodium_mg") is not None:
            sod_val = scaled_vals["sodium_mg"]
            assert sod_val is not None
            if eval_mode in ("per_serving", "converted_serving") and sod_val > 400.0:
                return DietaryFinding(
                    rule_name=rule_name,
                    source_type=source_type,
                    status=DIET_CONFLICT,
                    matched_terms=("sodium",),
                    reason=f"Sodium ({sod_val:.0f} mg/serving) exceeds 400 mg reference for Low-Sodium preference.",
                    evidence_type="",
                )
            if eval_mode in ("per_serving", "converted_serving") and sod_val > 140.0:
                return DietaryFinding(
                    rule_name=rule_name,
                    source_type=source_type,
                    status=DIET_VERIFY,
                    matched_terms=("sodium",),
                    reason=f"Sodium ({sod_val:.0f} mg/serving) is above the <=140 mg low-sodium reference.",
                    evidence_type="",
                )

    if canonical_key == "lactose-free":
        reason_text = (
            "No milk-derived ingredient was identified in the available ingredient list "
            "(evaluated separately from a milk-protein allergy). "
            "This finding does not independently establish a certified lactose-free status."
        )
    elif canonical_key == "dairy-free":
        reason_text = "No milk or dairy-derived ingredient was detected in the available ingredient list."
    elif canonical_key == "gluten-free":
        reason_text = "No wheat, barley, rye, or gluten-containing derivative was detected in the ingredient list."
    elif canonical_key == "wheat-free":
        reason_text = "No wheat or wheat-derived ingredient was detected in the ingredient list."
    elif canonical_key == "no artificial sweeteners":
        reason_text = "No recognized artificial sweeteners detected in the ingredient list."
    else:
        reason_text = f"No conflicting ingredients detected for {rule_name}."

    return DietaryFinding(
        rule_name=rule_name,
        source_type=source_type,
        status=DIET_NO_CONFLICT,
        matched_terms=(),
        reason=reason_text,
        evidence_type="",
    )


def assess_dietary_rules(
    ingredient_text: str,
    allergen_declaration: str,
    prediction: PredictionResult,
    profile: UserProfileRecord | None,
    restrictions: Sequence[RestrictionRecord],
    data_source: str = "manual_text",
    incomplete_text: bool = False,
    nutrition_facts: NutritionFacts | None = None,
) -> tuple[tuple[DietaryFinding, ...], DietaryFinding | None]:
    """Evaluate user dietary restrictions and dietary preference."""
    restriction_findings = tuple(
        _evaluate_single_dietary_rule(
            rule_name=entry.restriction_name,
            source_type="Dietary Restriction",
            ingredient_text=ingredient_text,
            allergen_declaration=allergen_declaration,
            prediction=prediction,
            data_source=data_source,
            incomplete_text=incomplete_text,
            nutrition_facts=nutrition_facts,
        )
        for entry in restrictions
    )

    preference_finding: DietaryFinding | None = None
    if profile is not None and profile.dietary_preference:
        pref = profile.dietary_preference.strip()
        if pref and pref.lower() not in {"none", "none / general", "other"}:
            preference_finding = _evaluate_single_dietary_rule(
                rule_name=pref,
                source_type="Dietary Preference",
                ingredient_text=ingredient_text,
                allergen_declaration=allergen_declaration,
                prediction=prediction,
                data_source=data_source,
                incomplete_text=incomplete_text,
                nutrition_facts=nutrition_facts,
            )

    return restriction_findings, preference_finding


def _extract_serving_weight_or_volume(serving_size: str | None) -> tuple[float | None, str]:
    """Parse gram or milliliter quantity from a label serving size string."""
    if not serving_size or not serving_size.strip():
        return (None, "")
    matches = list(
        re.finditer(r"(\d+(?:\.\d+)?)\s*(kg|mg|g|ml|l)\b", serving_size.strip(), re.I)
    )
    if not matches:
        return (None, "")
    for m in matches:
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit == "g":
            return (val, "g")
        if unit == "kg":
            return (val * 1000.0, "g")
        if unit == "mg":
            return (val / 1000.0, "g")
        if unit == "ml":
            return (val, "ml")
        if unit == "l":
            return (val * 1000.0, "ml")
    return (None, "")


def _resolve_goal_nutrition_basis(
    nutrition_facts: NutritionFacts,
) -> tuple[dict[str, float | None], str, str]:
    """Return scaled nutrient map, evaluation mode, and readable basis label."""
    raw_fields: dict[str, float | None] = {
        "calories": nutrition_facts.calories,
        "total_fat_g": nutrition_facts.total_fat_g,
        "saturated_fat_g": nutrition_facts.saturated_fat_g,
        "trans_fat_g": nutrition_facts.trans_fat_g,
        "cholesterol_mg": nutrition_facts.cholesterol_mg,
        "sodium_mg": nutrition_facts.sodium_mg,
        "total_carbohydrates_g": nutrition_facts.total_carbohydrates_g,
        "fiber_g": nutrition_facts.fiber_g,
        "total_sugar_g": nutrition_facts.total_sugar_g,
        "added_sugar_g": nutrition_facts.added_sugar_g,
        "protein_g": nutrition_facts.protein_g,
    }
    basis = nutrition_facts.value_basis or "unknown"
    if basis == "per_serving":
        return (raw_fields, "per_serving", "per serving")

    if basis in ("per_100g", "per_100ml"):
        qty, unit_kind = _extract_serving_weight_or_volume(nutrition_facts.serving_size)
        expected_kind = "g" if basis == "per_100g" else "ml"
        if qty is not None and qty > 0 and unit_kind == expected_kind:
            factor = qty / 100.0
            scaled = {
                k: (round(v * factor, 2) if v is not None else None)
                for k, v in raw_fields.items()
            }
            ss_label = (nutrition_facts.serving_size or "").strip()
            return (
                scaled,
                "converted_serving",
                f"per {ss_label} serving (converted from {basis.replace('_', ' ')})",
            )
        return (raw_fields, basis, basis.replace("_", " "))

    return (raw_fields, "unknown", "basis unverified")


def _assess_nutritional_metrics(
    nutrition_facts: NutritionFacts,
    cfg: NutritionalGoalThresholds,
    goal_lower: str,
) -> tuple[list[str], list[str], bool]:
    """Evaluate all available confirmed nutrients across serving and density benchmarks."""
    scaled, eval_mode, basis_label = _resolve_goal_nutrition_basis(nutrition_facts)
    notes: list[str] = []
    density_flags: list[str] = []
    caution = False

    cal = scaled["calories"]
    fat = scaled["total_fat_g"]
    sat_fat = scaled["saturated_fat_g"]
    trans_fat = scaled["trans_fat_g"]
    sodium = scaled["sodium_mg"]
    carbs = scaled["total_carbohydrates_g"]
    fiber = scaled["fiber_g"]
    tot_sugar = scaled["total_sugar_g"]
    add_sugar = scaled["added_sugar_g"]
    protein = scaled["protein_g"]

    is_serving_eval = eval_mode in ("per_serving", "converted_serving")
    is_100g = eval_mode == "per_100g"

    # Evaluate per-100g nutrient density alongside serving metrics when label gives per_100g data.
    if nutrition_facts.value_basis == "per_100g":
        if nutrition_facts.calories is not None and nutrition_facts.calories > 450.0:
            density_flags.append(f"energy-dense ({nutrition_facts.calories:.0f} kcal/100g)")
        if nutrition_facts.total_fat_g is not None and nutrition_facts.total_fat_g > 17.5:
            density_flags.append(f"high total fat per 100g ({nutrition_facts.total_fat_g:.1f} g/100g)")
            caution = True
        if nutrition_facts.saturated_fat_g is not None and nutrition_facts.saturated_fat_g > 5.0:
            density_flags.append(f"high saturated fat per 100g ({nutrition_facts.saturated_fat_g:.1f} g/100g)")
            caution = True
        if nutrition_facts.sodium_mg is not None and nutrition_facts.sodium_mg > 600.0:
            density_flags.append(f"high sodium density ({nutrition_facts.sodium_mg:.0f} mg/100g)")
            caution = True
        if nutrition_facts.total_sugar_g is not None and nutrition_facts.total_sugar_g > 22.5:
            density_flags.append(f"high sugar density ({nutrition_facts.total_sugar_g:.1f} g/100g)")
            caution = True

    if eval_mode == "unknown":
        caution = True

    if cal is not None:
        if is_serving_eval:
            if cal > cfg.higher_calories_kcal:
                caution = True
                notes.append(f"Calories: {cal:.0f} kcal/serving (high relative to {cfg.higher_calories_kcal:.0f} kcal/serving reference)")
            elif cal <= cfg.moderate_calories_kcal:
                notes.append(f"Calories: {cal:.0f} kcal/serving (modest energy per serving)")
            else:
                notes.append(f"Calories: {cal:.0f} kcal/serving (moderate)")
        else:
            notes.append(f"Calories: {cal:.0f} kcal ({basis_label})")

    if fat is not None or sat_fat is not None:
        fat_parts: list[str] = []
        if fat is not None:
            fat_parts.append(f"{fat:.1f} g total fat")
            if is_serving_eval and fat > 17.0:
                caution = True
        if sat_fat is not None:
            if is_serving_eval and sat_fat > 5.0:
                caution = True
                fat_parts.append(f"{sat_fat:.1f} g saturated fat (elevated)")
            else:
                fat_parts.append(f"{sat_fat:.1f} g saturated fat")
        notes.append("Fat: " + ", ".join(fat_parts))

    if trans_fat is not None:
        if trans_fat > 0.1:
            caution = True
            notes.append(f"Trans fat: {trans_fat:.2f} g (present — limit intake)")
        elif trans_fat == 0.0:
            notes.append("Trans fat: 0.0 g")
        else:
            notes.append(f"Trans fat: {trans_fat:.2f} g (trace)")

    if sodium is not None:
        if is_serving_eval:
            if sodium > cfg.higher_sodium_mg:
                caution = True
                notes.append(f"Sodium: {sodium:.0f} mg/serving (high relative to {cfg.higher_sodium_mg:.0f} mg reference)")
            elif sodium <= cfg.low_sodium_mg:
                notes.append(f"Sodium: {sodium:.0f} mg/serving (low)")
            else:
                if "sodium" in goal_lower or "salt" in goal_lower:
                    caution = True
                notes.append(f"Sodium: {sodium:.0f} mg/serving (moderate)")
        elif is_100g:
            if sodium > 600.0:
                caution = True
                notes.append(f"Sodium: {sodium:.0f} mg/100g (elevated)")
            else:
                notes.append(f"Sodium: {sodium:.0f} mg/100g")
        else:
            notes.append(f"Sodium: {sodium:.0f} mg ({basis_label})")

    if carbs is not None:
        notes.append(f"Carbohydrates: {carbs:.1f} g")

    if tot_sugar is not None:
        if is_serving_eval:
            if tot_sugar > cfg.higher_sugar_total_g:
                caution = True
                notes.append(f"Total sugars: {tot_sugar:.1f} g/serving (elevated)")
            elif tot_sugar <= cfg.low_sugar_total_g:
                notes.append(f"Total sugars: {tot_sugar:.1f} g/serving (low)")
            else:
                if "sugar" in goal_lower:
                    caution = True
                notes.append(f"Total sugars: {tot_sugar:.1f} g/serving (moderate)")
        else:
            notes.append(f"Total sugars: {tot_sugar:.1f} g ({basis_label})")

    if add_sugar is not None:
        if is_serving_eval and add_sugar > cfg.higher_added_sugar_g:
            caution = True
            notes.append(f"Added sugars: {add_sugar:.1f} g/serving (elevated)")
        elif add_sugar == 0.0:
            notes.append("Added sugars: 0.0 g")
        else:
            if "sugar" in goal_lower and is_serving_eval and add_sugar > 2.0:
                caution = True
            notes.append(f"Added sugars: {add_sugar:.2f} g")

    if fiber is not None:
        if is_serving_eval and fiber >= 3.0:
            notes.append(f"Dietary fiber: {fiber:.1f} g/serving (good source)")
        elif is_100g and fiber >= 6.0:
            notes.append(f"Dietary fiber: {fiber:.1f} g/100g (high fiber)")
        else:
            notes.append(f"Dietary fiber: {fiber:.1f} g")

    if protein is not None:
        if is_serving_eval:
            if protein >= cfg.meaningful_protein_g:
                notes.append(f"Protein: {protein:.1f} g/serving (meaningful protein)")
            else:
                if "muscle" in goal_lower or "protein" in goal_lower:
                    caution = True
                notes.append(f"Protein: {protein:.1f} g/serving (modest)")
        else:
            notes.append(f"Protein: {protein:.1f} g ({basis_label})")

    return notes, density_flags, caution


def assess_nutritional_goal(
    ingredient_text: str,
    profile: UserProfileRecord | None,
    nutrition_facts: NutritionFacts | None = None,
    thresholds: NutritionalGoalThresholds | None = None,
) -> tuple[NutritionalGoalFinding, list[str]]:
    """Evaluate nutritional goal strictly using supplied nutrition values (never fabricated)."""
    uncertainties: list[str] = []
    cfg = thresholds or NutritionalGoalThresholds()
    goal = (
        profile.nutritional_goal.strip()
        if profile is not None and profile.nutritional_goal
        else ""
    )
    if not goal:
        return (
            NutritionalGoalFinding(
                goal_name="Not set",
                status=GOAL_NOT_CONFIGURED,
                reason="No nutritional goal is configured in your user profile.",
                observations=(),
            ),
            uncertainties,
        )

    observations: list[str] = []
    sweetener_terms = _find_matching_terms(
        ingredient_text,
        ("sugar", "cane sugar", "high fructose corn syrup", "corn syrup", "sucralose", "aspartame"),
    )
    if sweetener_terms and (
        nutrition_facts is None or nutrition_facts.total_sugar_g is None
    ):
        observations.append(
            f"Ingredient list contains sugar/sweetener terms ({', '.join(sweetener_terms)}); "
            "sugar quantity cannot be inferred without Nutrition Facts."
        )
    sodium_terms = _find_matching_terms(
        ingredient_text,
        ("salt", "sea salt", "sodium benzoate", "monosodium glutamate", "baking soda"),
    )
    if sodium_terms and (
        nutrition_facts is None or nutrition_facts.sodium_mg is None
    ):
        observations.append(
            f"Ingredient list contains sodium-containing terms ({', '.join(sodium_terms)}); "
            "sodium quantity cannot be inferred without Nutrition Facts."
        )

    if nutrition_facts is None or not nutrition_facts.has_any_values():
        uncertainties.append(
            "Nutritional values are unavailable for goal evaluation."
        )
        return (
            NutritionalGoalFinding(
                goal_name=goal,
                status=GOAL_UNAVAILABLE,
                reason=(
                    f"{goal}: Nutrition values unavailable. NutriScan does not estimate "
                    "or fabricate nutritional values."
                ),
                observations=tuple(observations),
            ),
            uncertainties,
        )

    scaled, eval_mode, basis_label = _resolve_goal_nutrition_basis(nutrition_facts)
    goal_lower = goal.lower()
    all_notes, density_flags, overall_metric_caution = _assess_nutritional_metrics(
        nutrition_facts, cfg, goal_lower
    )

    eval_notes: list[str] = []
    requires_caution = False

    if "sugar" in goal_lower:
        if scaled["total_sugar_g"] is not None:
            tot_note = next((n for n in all_notes if n.startswith("Total sugars:")), None)
            if tot_note:
                eval_notes.append(tot_note + ".")
            if eval_mode in ("per_serving", "converted_serving") and (scaled["total_sugar_g"] or 0.0) > cfg.low_sugar_total_g:
                requires_caution = True
        else:
            uncertainties.append("Total sugars value was not available for the Low Sugar goal.")
        if scaled["added_sugar_g"] is not None:
            add_note = next((n for n in all_notes if n.startswith("Added sugars:")), None)
            if add_note:
                eval_notes.append(add_note + ".")
            if eval_mode in ("per_serving", "converted_serving") and (scaled["added_sugar_g"] or 0.0) > cfg.higher_added_sugar_g:
                requires_caution = True
        else:
            uncertainties.append("Added sugars value was not available; total and added sugars are tracked separately.")
        for prefix in ("Carbohydrates:", "Calories:"):
            extra = next((n for n in all_notes if n.startswith(prefix)), None)
            if extra:
                eval_notes.append(extra + ".")

    elif "sodium" in goal_lower or "salt" in goal_lower:
        if scaled["sodium_mg"] is not None:
            sod_note = next((n for n in all_notes if n.startswith("Sodium:")), None)
            if sod_note:
                eval_notes.append(sod_note + ".")
            requires_caution = overall_metric_caution or (
                eval_mode in ("per_serving", "converted_serving")
                and (scaled["sodium_mg"] or 0.0) > cfg.low_sodium_mg
            )
        else:
            uncertainties.append("Sodium value was not available for the Low Sodium goal.")
        if density_flags:
            eval_notes.append("Density note: " + ", ".join(density_flags) + ".")

    elif "weight" in goal_lower or "calorie" in goal_lower:
        if nutrition_facts.serving_size:
            eval_notes.append(f"Serving size: {nutrition_facts.serving_size}.")
        else:
            uncertainties.append("Serving size was not available to contextualize calorie density per portion.")
        if scaled["calories"] is not None:
            for prefix in ("Calories:", "Fat:", "Total sugars:", "Dietary fiber:", "Protein:"):
                extra = next((n for n in all_notes if n.startswith(prefix)), None)
                if extra:
                    eval_notes.append(extra + ".")
            if eval_mode in ("per_serving", "converted_serving") and (scaled["calories"] or 0.0) > cfg.higher_calories_kcal:
                requires_caution = True
        else:
            uncertainties.append("Calories value was not available for the Weight Management goal.")

    elif "muscle" in goal_lower or "protein" in goal_lower:
        if scaled["protein_g"] is not None:
            for prefix in ("Protein:", "Calories:", "Fat:", "Carbohydrates:"):
                extra = next((n for n in all_notes if n.startswith(prefix)), None)
                if extra:
                    eval_notes.append(extra + ".")
            if eval_mode in ("per_serving", "converted_serving") and (scaled["protein_g"] or 0.0) < cfg.meaningful_protein_g:
                requires_caution = True
        else:
            uncertainties.append("Protein value was not available for the Muscle Gain goal.")

    else:
        # Balanced diet / general nutritional goal: structured multi-nutrient assessment.
        if all_notes:
            eval_notes.append(
                f"Assessed {basis_label}: " + "; ".join(all_notes) + "."
            )
        if density_flags:
            eval_notes.append("Watch-outs: " + ", ".join(density_flags) + ".")
        requires_caution = overall_metric_caution

    if eval_mode in ("per_100g", "per_100ml", "unknown"):
        requires_caution = True

    if not eval_notes:
        uncertainties.append(
            f"Supplied Nutrition Facts did not include the specific fields required for '{goal}'."
        )
        return (
            NutritionalGoalFinding(
                goal_name=goal,
                status=GOAL_UNAVAILABLE,
                reason=(
                    f"Insufficient numeric Nutrition Facts fields supplied to evaluate '{goal}'."
                ),
                observations=tuple(observations),
            ),
            uncertainties,
        )

    return (
        NutritionalGoalFinding(
            goal_name=goal,
            status=GOAL_EVALUATED,
            reason=" ".join(eval_notes),
            observations=tuple(observations),
            requires_caution=requires_caution,
        ),
        uncertainties,
    )


def assess_food_product(
    ingredient_text: str,
    prediction: PredictionResult,
    profile: UserProfileRecord | None,
    allergies: Sequence[AllergyRecord],
    restrictions: Sequence[RestrictionRecord],
    allergen_declaration: str = "",
    ocr_context: OCRQualityContext | None = None,
    nutrition_facts: NutritionFacts | None = None,
    thresholds: NutritionalGoalThresholds | None = None,
) -> PersonalizedAssessmentResult:
    """Perform a complete, explainable personalized assessment for the signed-in user."""
    resolved_source = _resolve_data_source(ocr_context)
    incomplete_text, text_notes = _is_ocr_incomplete(ingredient_text, ocr_context)
    allergy_findings, allergy_uncertainties = assess_allergies(
        ingredient_text=ingredient_text,
        allergen_declaration=allergen_declaration,
        allergies=allergies,
        ocr_context=ocr_context,
    )
    restriction_findings, preference_finding = assess_dietary_rules(
        ingredient_text=ingredient_text,
        allergen_declaration=allergen_declaration,
        prediction=prediction,
        profile=profile,
        restrictions=restrictions,
        data_source=resolved_source,
        incomplete_text=incomplete_text,
        nutrition_facts=nutrition_facts,
    )
    goal_finding, goal_uncertainties = assess_nutritional_goal(
        ingredient_text=ingredient_text,
        profile=profile,
        nutrition_facts=nutrition_facts,
        thresholds=thresholds,
    )

    all_dietary: list[DietaryFinding] = list(restriction_findings)
    if preference_finding is not None:
        all_dietary.append(preference_finding)

    has_allergy_conflict = any(f.status == ALLERGY_CONFLICT for f in allergy_findings)
    has_allergy_unable = any(f.status == ALLERGY_UNABLE for f in allergy_findings)
    has_diet_conflict = any(f.status == DIET_CONFLICT for f in all_dietary)
    has_diet_unable = any(f.status == DIET_UNABLE for f in all_dietary)
    has_diet_verify = any(f.status == DIET_VERIFY for f in all_dietary)

    reasons: list[str] = []
    uncertainties: list[str] = []
    seen_uncertainties: set[str] = set()
    for note in [*text_notes, *allergy_uncertainties, *goal_uncertainties]:
        if note not in seen_uncertainties:
            uncertainties.append(note)
            seen_uncertainties.add(note)

    for af in allergy_findings:
        reasons.append(af.reason)
    for df in all_dietary:
        if df.status in (DIET_CONFLICT, DIET_VERIFY, DIET_UNABLE):
            rule_prefix = (
                f"{df.rule_name} preference"
                if df.source_type == "Preference" and "preference" not in df.rule_name.lower()
                else df.rule_name
            )
            reasons.append(f"{rule_prefix}: {df.reason}")

    if goal_finding.status == GOAL_UNAVAILABLE:
        reasons.append(goal_finding.reason)
    elif goal_finding.status == GOAL_EVALUATED:
        reasons.append(goal_finding.reason)

    has_any_profile_rules = bool(
        allergies
        or restrictions
        or preference_finding is not None
        or goal_finding.status != GOAL_NOT_CONFIGURED
    )

    if has_allergy_conflict or has_diet_conflict:
        overall = SUITABILITY_CONFLICT
        summary = (
            "Potential conflict detected against your registered allergies or dietary "
            "restrictions/preferences. Review the matched items below carefully."
        )
    elif has_allergy_unable or has_diet_unable or (incomplete_text and has_any_profile_rules) or not has_any_profile_rules:
        overall = SUITABILITY_INSUFFICIENT
        if not has_any_profile_rules:
            summary = (
                "Your profile has no saved allergies, dietary restrictions, dietary preference, "
                "or nutritional goal to evaluate against this product."
            )
            reasons.append(summary)
        else:
            summary = (
                "Insufficient or potentially incomplete label information to reliably confirm "
                "suitability for your profile."
            )
    elif (
        has_diet_verify
        or goal_finding.status == GOAL_UNAVAILABLE
        or goal_finding.requires_caution
        or (allergies and not allergen_declaration.strip())
    ):
        overall = SUITABILITY_CAUTION
        summary = (
            "No direct conflict detected; some items remain inconclusive based on "
            "the available label data."
        )
        if not reasons:
            reasons.append(summary)
    else:
        overall = SUITABILITY_SUITABLE
        summary = (
            "No conflicts detected against your saved allergies, dietary restrictions, "
            "or dietary preference based on the supplied label text."
        )
        reasons.append(summary)

    predicted_categories = tuple(item.key for item in prediction.predicted_categories)

    return PersonalizedAssessmentResult(
        overall_suitability=overall,
        overall_summary=summary,
        allergy_findings=allergy_findings,
        restriction_findings=restriction_findings,
        preference_finding=preference_finding,
        nutritional_goal_finding=goal_finding,
        predicted_additive_categories=predicted_categories,
        reasons=tuple(reasons),
        uncertainties=tuple(uncertainties),
        text_incomplete=incomplete_text,
        data_source=_resolve_data_source(ocr_context),
    )
