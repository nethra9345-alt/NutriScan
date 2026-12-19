"""OCR preprocessing and food-label text extraction module using PaddleOCR.

This module is intentionally decoupled from the Streamlit UI and from
``predictor.py`` so OCR engine management, image validation, and ingredient
section isolation can be maintained and tested independently.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import io
import logging
import os
from pathlib import Path
import re
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
SUPPORTED_PIL_FORMATS: tuple[str, ...] = ("JPEG", "PNG")
MIN_IMAGE_DIMENSION_PX: int = 32
UPSCALE_TRIGGER_MIN_EDGE_PX: int = 650
UPSCALE_MIN_EDGE_PX: int = 1000
MAX_OCR_EDGE_PX: int = 1600
MAX_UPSCALE_FACTOR: float = 2.5
BLUR_WARNING_VARIANCE: float = 35.0
CRITICAL_BLUR_VARIANCE: float = 12.0

MISSING_INGREDIENTS_WARNING: str = (
    "Ingredients section not detected. Please upload a clear image of the package's ingredients panel."
)

_INGREDIENTS_START_RE = re.compile(
    r"\b(?:[i1]ngred[i1]ents?|[i1]ngred[i1]ent\s+l[i1]st)\b\s*[:;\-\.]?\s*",
    re.IGNORECASE,
)

_INLINE_INGREDIENTS_HEADING_RE = re.compile(
    r"(?:^|[|•/.;\n]|\s{2,})(?:[i1]ngred[i1]ents?|[i1]ngred[i1]ent\s+l[i1]st)\s*[:;\-]\s*",
    re.IGNORECASE,
)

_MARKETING_INGREDIENTS_PHRASE_RE = re.compile(
    r"\b(?:100%\s+)?(?:natural|fresh|real|quality|wholesome|finest|organic|simple|"
    r"whole|pure|selected|authentic|active)\s+ingredients?\b"
    r"|\bingredients?\s+(?:may\s+vary|sourced|you\s+can\s+trust|for\s+a\s+better)\b",
    re.IGNORECASE,
)

# Phrases that commonly follow the ingredients section on packaged food labels.
_SECTION_STOP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*nutrition(?:al)?\s*(?:facts|information)\b", re.IGNORECASE),
    re.compile(r"^\s*(?:serving\s+size|servings\s+per\s+container|amount\s+per\s+serving)\b", re.IGNORECASE),
    re.compile(r"^\s*%\s*daily\s+value\b", re.IGNORECASE),
    re.compile(r"^\s*(?:allergen\s+information|allergy\s+advice)\b", re.IGNORECASE),
    re.compile(r"^\s*(?:distributed\s+by|manufactured\s+(?:by|for)|packed\s+by|imported\s+by)\b", re.IGNORECASE),
    re.compile(r"^\s*(?:storage(?:\s+instructions?)?|keep\s+refrigerated|store\s+in\s+a\s+cool)\b", re.IGNORECASE),
    re.compile(r"^\s*(?:best\s+before|best\s+by|use\s+by|expiry\s+date|mfg\.?\s+date)\b", re.IGNORECASE),
    re.compile(r"^\s*(?:cooking\s+instructions?|directions\s+for\s+use|preparation)\b", re.IGNORECASE),
    re.compile(r"^\s*(?:net\s+weight|net\s+wt\.?|net\s+contents?)\b", re.IGNORECASE),
    re.compile(
        r"^\s*(?:\*?as\s+flavouring\s+agent\b|to\s+know\s+the\s+specific\b|"
        r"match\s+the\s+symbol\b|last\s+character\s+of\s+batch\b|proprietary\s+food\b|"
        r"find\s+us\s+on\b|customer\s+care\b)",
        re.IGNORECASE,
    ),
)

# Lines characteristic of Nutrition Facts tables or packaging metadata.
_NON_INGREDIENT_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*nutrition(?:al)?\s*(?:facts|information)\b", re.IGNORECASE),
    re.compile(r"^\s*(?:serving\s+size|servings?\s+per|amount\s+per\s+serving)\b", re.IGNORECASE),
    re.compile(
        r"^\s*(?:calories|energy|total\s+fat|saturated\s+fat|trans\s+fat|"
        r"cholesterol|sodium|total\s+carbohydrate|dietary\s+fiber|"
        r"total\s+sugars?|added\s+sugars?|protein|vitamin\s+[a-z0-9]+|"
        r"calcium|iron|potassium)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:kcal|kj|mg|mcg|µg)\b", re.IGNORECASE),
    re.compile(r"^\s*\d+(?:\.\d+)?\s*%\s*(?:dv|daily\s+value)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*[\d\s\.,/%\-\|]+$"),
)


class OCRLoadError(RuntimeError):
    """Raised when PaddleOCR cannot be imported or initialized."""


class ImageValidationError(ValueError):
    """Raised when an uploaded image is empty, unsupported, or unreadable."""


class OCRExtractionError(RuntimeError):
    """Raised when OCR fails or produces no usable ingredient text."""


@dataclass(frozen=True)
class OCRLine:
    """Single recognized text segment with layout bounding-box coordinates."""

    text: str
    confidence: float
    y_min: float = 0.0
    x_min: float = 0.0
    y_max: float = 0.0
    x_max: float = 0.0

    @property
    def width(self) -> float:
        return max(0.0, self.x_max - self.x_min)

    @property
    def height(self) -> float:
        return max(0.0, self.y_max - self.y_min)

    @property
    def x_center(self) -> float:
        return (self.x_min + self.x_max) / 2.0 if self.x_max > self.x_min else self.x_min

    @property
    def y_center(self) -> float:
        return (self.y_min + self.y_max) / 2.0 if self.y_max > self.y_min else self.y_min


@dataclass(frozen=True)
class OCRResult:
    """Structured OCR output and isolated ingredients text for UI review."""

    raw_text: str
    extracted_ingredients: str
    ingredients_section_found: bool
    line_count: int
    average_confidence: float
    blur_score: float
    is_blurry: bool
    image_size: tuple[int, int]
    warnings: tuple[str, ...]
    allergen_declaration: str = ""
    ocr_lines: tuple[OCRLine, ...] = ()


def load_ocr_engine(lang: str = "en") -> Any:
    """Initialize and return a PaddleOCR engine instance.

    Compatible with both PaddleOCR v3.x (``use_textline_orientation``) and
    legacy v2.x (``use_angle_cls``) constructor signatures.

    Raises:
        OCRLoadError: If ``paddleocr``/``paddlepaddle`` is missing or fails to init.
    """
    try:
        # Avoid blocking CPU init on remote model hoster connectivity pings.
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        # Import torch first on Windows so PyTorch DLL dependencies initialize
        # before PaddlePaddle/PaddleOCR loads its native shared libraries.
        import torch  # noqa: F401
        from paddleocr import PaddleOCR
    except Exception as exc:
        logger.exception("Failed to import PaddleOCR.")
        raise OCRLoadError(
            "PaddleOCR is not installed or failed to import. Install "
            "`paddlepaddle` and `paddleocr` from requirements.txt. "
            f"Details: {exc}"
        ) from exc

    try:
        sig_params = inspect.signature(PaddleOCR.__init__).parameters
        kwargs: dict[str, Any] = {"lang": lang}

        if "use_textline_orientation" in sig_params:
            # PaddleOCR v3.x+ pipeline options: PP-OCRv4 mobile runs ~2.5-3x faster on CPU
            # than PP-OCRv6_medium with comparable food-label accuracy; extract_text_from_image
            # handles 90/270/180 rotation recovery directly without running PP-LCNet per crop.
            if "ocr_version" in sig_params:
                kwargs["ocr_version"] = "PP-OCRv4"
            kwargs["use_textline_orientation"] = False
            # Disable oneDNN/MKL-DNN to prevent PIR ConvertPirAttribute2RuntimeAttribute errors on CPU.
            kwargs["enable_mkldnn"] = False
            if "use_doc_orientation_classify" in sig_params:
                kwargs["use_doc_orientation_classify"] = False
            if "use_doc_unwarping" in sig_params:
                kwargs["use_doc_unwarping"] = False
        elif "use_angle_cls" in sig_params:
            # PaddleOCR v2.x options
            kwargs["use_angle_cls"] = True
            if "enable_mkldnn" in sig_params:
                kwargs["enable_mkldnn"] = False

        if "show_log" in sig_params:
            kwargs["show_log"] = False

        return PaddleOCR(**kwargs)
    except Exception as exc:
        logger.exception("Failed to initialize PaddleOCR engine.")
        raise OCRLoadError(f"Unable to initialize PaddleOCR engine: {exc}") from exc


def _crop_relevant_label_region(bgr_array: np.ndarray) -> np.ndarray:
    """Detect and crop the primary text/label region when surrounded by large background margins."""
    height, width = bgr_array.shape[:2]
    if height < 120 or width < 120:
        return bgr_array

    gray = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    grad_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    grad = cv2.morphologyEx(blurred, cv2.MORPH_GRADIENT, grad_kernel)
    _, thresh = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    close_w = max(15, width // 35)
    close_h = max(7, height // 50)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, close_h))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return bgr_array

    min_area = 0.002 * float(width * height)
    boxes = [
        cv2.boundingRect(cnt)
        for cnt in contours
        if cv2.contourArea(cnt) >= min_area
    ]
    if not boxes:
        return bgr_array

    x_min = min(x for x, _, _, _ in boxes)
    y_min = min(y for _, y, _, _ in boxes)
    x_max = max(x + w for x, _, w, _ in boxes)
    y_max = max(y + h for _, y, _, h in boxes)

    pad_x = int(round(0.04 * width))
    pad_y = int(round(0.04 * height))
    x0 = max(0, x_min - pad_x)
    y0 = max(0, y_min - pad_y)
    x1 = min(width, x_max + pad_x)
    y1 = min(height, y_max + pad_y)

    crop_w = x1 - x0
    crop_h = y1 - y0
    original_area = float(width * height)
    cropped_area = float(crop_w * crop_h)

    # Crop only when a meaningful label region exists and removes >=15% unused margins.
    if (
        crop_w >= 0.25 * width
        and crop_h >= 0.20 * height
        and cropped_area < 0.85 * original_area
    ):
        return bgr_array[y0:y1, x0:x1]
    return bgr_array


def _enhance_image_for_ocr(
    bgr_array: np.ndarray,
    blur_score: float | None = None,
) -> np.ndarray:
    """Resize adaptively and enhance only small or low-clarity/low-contrast images."""
    height, width = bgr_array.shape[:2]
    max_edge = max(width, height)
    min_edge = min(width, height)

    prepared = bgr_array
    was_upscaled = False
    if min_edge < UPSCALE_TRIGGER_MIN_EDGE_PX and max_edge < MAX_OCR_EDGE_PX:
        scale = min(
            MAX_UPSCALE_FACTOR,
            UPSCALE_MIN_EDGE_PX / float(min_edge),
            MAX_OCR_EDGE_PX / float(max_edge),
        )
        if scale > 1.05:
            prepared = cv2.resize(
                prepared,
                dsize=None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )
            was_upscaled = True
    elif max_edge > MAX_OCR_EDGE_PX:
        scale = MAX_OCR_EDGE_PX / float(max_edge)
        prepared = cv2.resize(
            prepared,
            dsize=None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

    # Skip heavy bilateral/CLAHE/unsharp passes when already crisp and sufficiently sized.
    if (
        not was_upscaled
        and min_edge >= UPSCALE_TRIGGER_MIN_EDGE_PX
        and blur_score is not None
        and blur_score >= 120.0
    ):
        return prepared

    # Mild edge-preserving denoise to suppress JPEG ringing without smearing small glyphs.
    denoised = cv2.bilateralFilter(prepared, d=5, sigmaColor=25, sigmaSpace=25)

    # Gentle CLAHE on luminance channel only to avoid color distortion.
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    contrast_bgr = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    # Subtle unsharp mask to crisp up small food-label lettering without eroding strokes.
    gaussian = cv2.GaussianBlur(contrast_bgr, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(contrast_bgr, 1.25, gaussian, -0.25, 0)
    return sharpened


def validate_and_prepare_image(
    image_bytes: bytes,
    filename: str | None = None,
) -> tuple[np.ndarray, tuple[int, int], float]:
    """Validate uploaded image bytes and apply character-safe OpenCV preprocessing.

    Returns:
        Tuple of ``(bgr_image, (width, height), blur_variance_score)``.

    Raises:
        ImageValidationError: If bytes are empty, format unsupported, or corrupt.
    """
    if not image_bytes:
        raise ImageValidationError(
            "Uploaded image file is empty. Please upload a valid JPG, JPEG, or PNG image."
        )

    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix and suffix not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ImageValidationError(
                f"Unsupported image format '{suffix}'. Please upload a JPG, JPEG, or PNG file."
            )

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img_format = (img.format or "").upper()
            if img_format and img_format not in SUPPORTED_PIL_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{img_format}'. Please upload JPG, JPEG, or PNG."
                )
            transposed = ImageOps.exif_transpose(img)
            rgb_image = transposed.convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            "Could not decode the uploaded file as an image. Ensure it is a valid "
            f"JPG, JPEG, or PNG image. Details: {exc}"
        ) from exc

    width, height = rgb_image.size
    if width < MIN_IMAGE_DIMENSION_PX or height < MIN_IMAGE_DIMENSION_PX:
        raise ImageValidationError(
            f"Image resolution ({width}x{height}) is too small for label OCR. "
            "Please upload a clearer, higher-resolution photo."
        )

    rgb_array = np.asarray(rgb_image, dtype=np.uint8)
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

    # Measure blur on the original grayscale image before contrast/sharpening.
    gray = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    cropped = _crop_relevant_label_region(bgr_array)
    processed = _enhance_image_for_ocr(cropped, blur_score=blur_score)

    return processed, (width, height), blur_score


def _extract_poly_bounds(poly: Any) -> tuple[float, float, float, float]:
    """Extract bounding box ``(x_min, y_min, x_max, y_max)`` from a polygon."""
    if poly is None:
        return (0.0, 0.0, 0.0, 0.0)
    try:
        arr = np.asarray(poly, dtype=float)
        if arr.ndim >= 2 and arr.shape[-1] >= 2:
            xs = arr[..., 0]
            ys = arr[..., 1]
            return (
                float(np.min(xs)),
                float(np.min(ys)),
                float(np.max(xs)),
                float(np.max(ys)),
            )
    except Exception:
        pass
    return (0.0, 0.0, 0.0, 0.0)


def _parse_paddle_results(raw_results: Any) -> list[OCRLine]:
    """Parse PaddleOCR v2.x (`.ocr`) and v3.x (`.predict`) outputs into OCRLine items."""
    lines: list[OCRLine] = []
    if not raw_results:
        return lines

    # PaddleOCR v3.x `.predict()` yields dicts or result objects with `.json` / mapping keys.
    if isinstance(raw_results, list) or hasattr(raw_results, "__iter__"):
        for entry in raw_results:
            if entry is None:
                continue

            entry_dict: dict[str, Any] | None = None
            if isinstance(entry, dict):
                entry_dict = entry
            elif hasattr(entry, "json") and isinstance(entry.json, dict):
                entry_dict = entry.json
            elif hasattr(entry, "res") and isinstance(entry.res, dict):
                entry_dict = entry.res

            if entry_dict is not None and "rec_texts" in entry_dict:
                texts = entry_dict.get("rec_texts") or []
                scores = entry_dict.get("rec_scores") or [1.0] * len(texts)
                polys = (
                    entry_dict.get("dt_polys")
                    or entry_dict.get("rec_polys")
                    or [None] * len(texts)
                )
                for text, score, poly in zip(texts, scores, polys):
                    cleaned = str(text).strip()
                    if cleaned:
                        x_min, y_min, x_max, y_max = _extract_poly_bounds(poly)
                        lines.append(
                            OCRLine(
                                text=cleaned,
                                confidence=float(score),
                                y_min=y_min,
                                x_min=x_min,
                                y_max=y_max,
                                x_max=x_max,
                            )
                        )
                continue

            # PaddleOCR v2.x `.ocr()` returns [[ [box, (text, conf)], ... ]]
            if isinstance(entry, list):
                for item in entry:
                    if (
                        isinstance(item, (list, tuple))
                        and len(item) >= 2
                        and isinstance(item[1], (list, tuple))
                        and len(item[1]) >= 2
                    ):
                        box = item[0]
                        text = str(item[1][0]).strip()
                        conf = float(item[1][1])
                        if text:
                            x_min, y_min, x_max, y_max = _extract_poly_bounds(box)
                            lines.append(
                                OCRLine(
                                    text=text,
                                    confidence=conf,
                                    y_min=y_min,
                                    x_min=x_min,
                                    y_max=y_max,
                                    x_max=x_max,
                                )
                            )

    # Sort primarily top-to-bottom (bucketed by ~12px row tolerance), then left-to-right.
    lines.sort(key=lambda item: (round(item.y_min / 12.0), item.x_min))
    return lines


def _run_paddle_inference(ocr_engine: Any, bgr_image: np.ndarray) -> list[OCRLine]:
    """Execute OCR using `.predict` (v3.x) or `.ocr` (v2.x) depending on installed version."""
    if hasattr(ocr_engine, "predict"):
        raw = ocr_engine.predict(bgr_image)
        return _parse_paddle_results(raw)

    if hasattr(ocr_engine, "ocr"):
        try:
            raw = ocr_engine.ocr(bgr_image, cls=True)
        except TypeError:
            raw = ocr_engine.ocr(bgr_image)
        return _parse_paddle_results(raw)

    raise OCRExtractionError("Loaded PaddleOCR object has neither '.predict' nor '.ocr'.")


def _join_ingredient_lines(lines: Sequence[str]) -> str:
    """Reconstruct wrapped ingredient lines into clean single-block text."""
    joined_parts: list[str] = []
    for raw_line in lines:
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        if joined_parts and joined_parts[-1].endswith("-") and not joined_parts[-1].endswith(" -"):
            # Rejoin hyphenated word split across label lines (e.g. "sodium ben-" + "zoate").
            joined_parts[-1] = joined_parts[-1][:-1] + line
        else:
            joined_parts.append(line)

    text = " ".join(joined_parts)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def _is_non_ingredient_line(line: str) -> bool:
    """Return True if a line looks like Nutrition Facts or packaging metadata."""
    return any(pattern.search(line) for pattern in _NON_INGREDIENT_LINE_PATTERNS)


def _is_section_stop_line(line: str) -> bool:
    """Return True if a line marks a section after the ingredients list."""
    return any(pattern.search(line) for pattern in _SECTION_STOP_PATTERNS)


_INGREDIENTS_HEADING_RE = re.compile(
    r"^\s*(?:[i1]ngred[i1]ents?|[i1]ngred[i1]ent\s+l[i1]st)\b\s*[:;\-\.]?\s*",
    re.IGNORECASE,
)

# Allergen boundary patterns such as "CONTAINS: WHEAT, SOY." (does NOT match
# "CONTAINS 2% OR LESS OF:" which is part of an ingredient list).
_ALLERGEN_LINE_RE = re.compile(
    r"^\s*(?:contains\s*[:\-]|allergen\s+(?:information|advice|declaration|statement)\s*[:\-]?|may\s+contain\s*[:\-]?)\s*(.*)$",
    re.IGNORECASE,
)

_COLONLESS_ALLERGEN_LINE_RE = re.compile(
    r"^\s*(?:contains|may\s+contain(?:\s+traces\s+of)?)\s+"
    r"(?=.*\b(?:milk|dairy|wheat|gluten|soy|soya|soybean|peanut|peanuts|"
    r"almond|cashew|walnut|tree\s+nut|nuts|egg|eggs|fish|shellfish|crustacean|"
    r"sesame|mustard|sulfite|sulphite|barley|oat|oats|rye)\b)(.+)$",
    re.IGNORECASE,
)

_INLINE_ALLERGEN_RE = re.compile(
    r"\b(?:contains\s*:\s*|allergen\s+(?:information|advice|declaration|statement)\s*[:\-]\s*)(.+)$",
    re.IGNORECASE,
)

_INLINE_STOP_RE = re.compile(
    r"(?:\b(?:nutrition(?:al)?\s*(?:facts|information)|(?:serving|serve)\s+size|"
    r"amount\s+per\s+serving|distributed\s+by|manufactured\s+(?:by|for)|"
    r"allergen\s+information|best\s+before|to\s+know\s+the\s+specific|"
    r"match\s+the\s+symbol|last\s+character\s+of\s+batch|proprietary\s+food|"
    r"find\s+us\s+on|customer\s+care)\b|['\*]?as\s+flavouring\s+agent\b)",
    re.IGNORECASE,
)


def _trim_inline_stop_marker(text: str) -> tuple[str, bool, str]:
    """Trim trailing non-ingredient or allergen sections merged onto a line.

    Returns:
        Tuple of ``(ingredient_prefix, stopped, allergen_text)``.
    """
    allergen_match = _INLINE_ALLERGEN_RE.search(text)
    stop_match = _INLINE_STOP_RE.search(text)

    if allergen_match and (
        stop_match is None or allergen_match.start() <= stop_match.start()
    ):
        prefix = text[: allergen_match.start()].rstrip(" ,;:-")
        allergen_tail = allergen_match.group(0).strip()
        if stop_match and stop_match.start() > allergen_match.start():
            allergen_tail = text[allergen_match.start() : stop_match.start()].strip(" ,;:-")
        return (prefix, True, allergen_tail)

    if stop_match:
        prefix = text[: stop_match.start()].rstrip(" ,;:-.")
        return (prefix, True, "")

    return (text, False, "")


def _estimate_line_height(ocr_lines: Sequence[OCRLine]) -> float:
    """Estimate typical text line height from bounding boxes."""
    heights = sorted(item.height for item in ocr_lines if item.height > 1.0)
    if not heights:
        return 20.0
    return float(heights[len(heights) // 2])


def _has_spatial_boxes(ocr_lines: Sequence[OCRLine]) -> bool:
    """Return True if bounding-box dimensions are available for spatial analysis."""
    return any(item.x_max > item.x_min and item.y_max > item.y_min for item in ocr_lines)


def _group_into_rows(
    ocr_lines: Sequence[OCRLine],
    line_height: float,
) -> list[list[OCRLine]]:
    """Group OCR boxes into visual horizontal rows sorted left-to-right."""
    if not ocr_lines:
        return []
    row_tol = max(6.0, 0.55 * line_height)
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


def _match_ingredients_heading(text: str) -> re.Match[str] | None:
    """Match genuine Ingredients headings while ignoring marketing slogans."""
    if _MARKETING_INGREDIENTS_PHRASE_RE.search(text):
        # Still allow if explicit 'Ingredients:' heading follows separately after a claim.
        inline_hit = _INLINE_INGREDIENTS_HEADING_RE.search(text)
        return inline_hit
    head_hit = _INGREDIENTS_HEADING_RE.match(text)
    if head_hit:
        return head_hit
    return _INLINE_INGREDIENTS_HEADING_RE.search(text)


def _find_ingredients_anchor(ocr_lines: Sequence[OCRLine]) -> tuple[int, re.Match[str]] | None:
    """Locate the primary Ingredients heading/start OCR box."""
    for idx, item in enumerate(ocr_lines):
        if _MARKETING_INGREDIENTS_PHRASE_RE.search(item.text):
            continue
        match = _INGREDIENTS_HEADING_RE.match(item.text)
        if match:
            return (idx, match)

    for idx, item in enumerate(ocr_lines):
        match = _INLINE_INGREDIENTS_HEADING_RE.search(item.text)
        if match:
            return (idx, match)

    return None


def _select_spatial_region_lines(
    ocr_lines: Sequence[OCRLine],
    anchor: OCRLine,
) -> list[str]:
    """Reconstruct reading-order text lines belonging to the Ingredients column/region."""
    line_h = _estimate_line_height(ocr_lines)
    rows = _group_into_rows(ocr_lines, line_h)

    anchor_row_idx: int | None = None
    anchor_pos_in_row: int = 0
    for r_idx, row in enumerate(rows):
        for c_idx, box in enumerate(row):
            if box is anchor or (
                box.text == anchor.text
                and box.x_min == anchor.x_min
                and box.y_min == anchor.y_min
            ):
                anchor_row_idx = r_idx
                anchor_pos_in_row = c_idx
                break
        if anchor_row_idx is not None:
            break

    if anchor_row_idx is None:
        return [item.text for item in ocr_lines]

    anchor_row = rows[anchor_row_idx]
    gutter_thresh = max(24.0, 1.4 * line_h)

    # Detect left/right column barriers from multi-box rows overlapping the anchor column.
    left_col_edges: list[float] = []
    right_col_edges: list[float] = []
    ing_left_edges: list[float] = [anchor.x_min]
    ing_right_edges: list[float] = [anchor.x_max]

    if anchor_pos_in_row > 0:
        left_neighbor = anchor_row[anchor_pos_in_row - 1]
        if anchor.x_min - left_neighbor.x_max > 0.4 * line_h:
            left_col_edges.append(left_neighbor.x_max)

    # Include same-row boxes to the right of the anchor unless separated by a column gutter.
    col_x_min = anchor.x_min
    col_x_max = anchor.x_max
    anchor_row_boxes: list[OCRLine] = [anchor]

    prev_x_max = anchor.x_max
    for box in anchor_row[anchor_pos_in_row + 1 :]:
        gap = box.x_min - prev_x_max
        if gap > gutter_thresh and _is_non_ingredient_line(box.text):
            right_col_edges.append(box.x_min)
            break
        if gap > max(60.0, 3.0 * line_h):
            right_col_edges.append(box.x_min)
            break
        anchor_row_boxes.append(box)
        col_x_max = max(col_x_max, box.x_max)
        ing_right_edges.append(box.x_max)
        prev_x_max = box.x_max

    # Check subsequent rows for persistent multi-column gutters adjacent to the anchor column.
    for row in rows[anchor_row_idx + 1 :]:
        if len(row) < 2:
            continue
        for left_box, right_box in zip(row, row[1:]):
            gap = right_box.x_min - left_box.x_max
            if gap <= gutter_thresh:
                continue
            # Left column separated from the Ingredients column.
            if (
                left_box.x_max < anchor.x_min - 0.3 * line_h
                and right_box.x_max >= anchor.x_min
            ):
                left_col_edges.append(left_box.x_max)
                ing_left_edges.append(right_box.x_min)
            # Right column separated from the Ingredients column.
            elif (
                left_box.x_min <= col_x_max + 1.5 * line_h
                and right_box.x_min > col_x_max - 0.3 * line_h
                and (_is_non_ingredient_line(right_box.text) or _is_section_stop_line(right_box.text))
            ):
                right_col_edges.append(right_box.x_min)
                ing_right_edges.append(left_box.x_max)

    left_barrier: float | None = None
    if left_col_edges:
        left_edge = max(left_col_edges)
        ing_left = min(ing_left_edges)
        if left_edge < ing_left:
            left_barrier = (left_edge + ing_left) / 2.0
        else:
            left_barrier = (left_edge + anchor.x_min) / 2.0

    right_barrier: float | None = None
    if right_col_edges:
        right_edge = min(right_col_edges)
        ing_right = max(ing_right_edges)
        if ing_right < right_edge:
            right_barrier = (ing_right + right_edge) / 2.0
        else:
            right_barrier = (col_x_max + right_edge) / 2.0

    # Expand column right/left bounds cleanly from lines that clearly belong to this column.
    x_tol = max(18.0, 1.2 * line_h)
    selected_lines: list[str] = [" ".join(box.text for box in anchor_row_boxes)]
    last_y_max = max(box.y_max for box in anchor_row_boxes)

    for row in rows[anchor_row_idx + 1 :]:
        row_candidates: list[OCRLine] = []
        for box in row:
            if left_barrier is not None and box.x_center < left_barrier:
                continue
            if right_barrier is not None and box.x_center > right_barrier:
                continue

            # If a barrier exists, trust the column side; otherwise require horizontal overlap
            # with the expanding paragraph envelope so unrelated distant columns are excluded.
            overlaps_column = (
                box.x_max >= col_x_min - x_tol
                and box.x_min <= col_x_max + max(80.0, 4.0 * line_h)
            )
            if left_barrier is not None or right_barrier is not None or overlaps_column:
                row_candidates.append(box)

        if not row_candidates:
            continue

        row_y_min = min(box.y_min for box in row_candidates)
        if row_y_min - last_y_max > max(90.0, 5.0 * line_h):
            break

        # Update envelope safely within any column barriers.
        for box in row_candidates:
            if left_barrier is None or box.x_min >= left_barrier:
                col_x_min = min(col_x_min, box.x_min)
            if right_barrier is None or box.x_max <= right_barrier:
                col_x_max = max(col_x_max, box.x_max)

        last_y_max = max(last_y_max, max(box.y_max for box in row_candidates))
        selected_lines.append(" ".join(box.text for box in row_candidates))

    return selected_lines


def _extract_from_ordered_lines(
    cleaned_lines: Sequence[str],
    raw_full_text: str,
) -> tuple[str, str, bool, str]:
    """Run start/stop/allergen boundary extraction on ordered region lines."""
    if not cleaned_lines:
        return ("", raw_full_text, False, "")

    start_idx: int | None = None
    first_line_remainder: str = ""

    for idx, line in enumerate(cleaned_lines):
        match = _match_ingredients_heading(line)
        if match:
            start_idx = idx
            first_line_remainder = line[match.end() :].strip()
            break

    if start_idx is not None:
        collected: list[str] = []
        allergen_lines: list[str] = []
        in_allergen_block = False
        stopped_inline = False

        if first_line_remainder:
            trimmed, stopped_inline, inline_allergen = _trim_inline_stop_marker(
                first_line_remainder
            )
            if trimmed:
                collected.append(trimmed)
            if inline_allergen:
                allergen_lines.append(inline_allergen)

        if not stopped_inline:
            for line in cleaned_lines[start_idx + 1 :]:
                if in_allergen_block:
                    if _is_section_stop_line(line) or (
                        _is_non_ingredient_line(line) and "," not in line
                    ):
                        break
                    allergen_lines.append(line)
                    continue

                allergen_match = _ALLERGEN_LINE_RE.match(line) or _COLONLESS_ALLERGEN_LINE_RE.match(
                    line
                )
                if allergen_match:
                    in_allergen_block = True
                    allergen_lines.append(line)
                    continue

                if _is_section_stop_line(line):
                    break

                # Stop if a Nutrition Facts metric line appears inside the same column.
                if collected and _is_non_ingredient_line(line) and "," not in line:
                    break

                trimmed_line, line_stopped, inline_allergen = _trim_inline_stop_marker(line)
                if trimmed_line:
                    collected.append(trimmed_line)
                if inline_allergen:
                    allergen_lines.append(inline_allergen)
                    in_allergen_block = True
                if line_stopped and not inline_allergen:
                    break

        extracted = _join_ingredient_lines(collected)
        allergen_text = _join_ingredient_lines(allergen_lines)
        if extracted:
            return (extracted, raw_full_text, True, allergen_text)

    # If no explicit Ingredients heading is detected, do NOT treat arbitrary branding or
    # Nutrition Facts text as ingredients; keep raw_full_text for debugging & Nutrition extraction.
    return ("", raw_full_text, False, "")


def extract_ingredients_section(
    lines: Sequence[str | OCRLine],
) -> tuple[str, str, bool, str]:
    """Isolate and prioritize the ingredients section from OCR lines or boxes.

    Accepts either plain text strings or spatial ``OCRLine`` instances with
    bounding-box coordinates. When spatial coordinates are present, multi-column
    layouts (such as Nutrition Facts beside Ingredients) are separated by column
    region before reconstructing the ingredient declaration.

    Returns:
        Tuple of ``(extracted_ingredients, raw_full_text, ingredients_section_found, allergen_declaration)``.
    """
    if not lines:
        return ("", "", False, "")

    if all(isinstance(item, str) for item in lines):
        cleaned_lines = [
            re.sub(r"\s+", " ", str(line)).strip() for line in lines if str(line).strip()
        ]
        raw_full_text = "\n".join(cleaned_lines)
        return _extract_from_ordered_lines(cleaned_lines, raw_full_text)

    ocr_items = [
        item
        if isinstance(item, OCRLine)
        else OCRLine(text=str(item), confidence=1.0)
        for item in lines
        if (item.text if isinstance(item, OCRLine) else str(item)).strip()
    ]
    if not ocr_items:
        return ("", "", False, "")

    raw_full_text = "\n".join(
        re.sub(r"\s+", " ", item.text).strip() for item in ocr_items
    )

    if _has_spatial_boxes(ocr_items):
        anchor_hit = _find_ingredients_anchor(ocr_items)
        if anchor_hit is not None:
            anchor_idx, _ = anchor_hit
            region_lines = _select_spatial_region_lines(ocr_items, ocr_items[anchor_idx])
            cleaned_region = [
                re.sub(r"\s+", " ", line).strip() for line in region_lines if line.strip()
            ]
            return _extract_from_ordered_lines(cleaned_region, raw_full_text)

    cleaned_all = [
        re.sub(r"\s+", " ", item.text).strip() for item in ocr_items
    ]
    return _extract_from_ordered_lines(cleaned_all, raw_full_text)


def _boxes_appear_vertical(ocr_lines: Sequence[OCRLine]) -> bool:
    """Return True when multi-character boxes are taller than wide (90/270-degree rotation)."""
    tall = 0
    wide = 0
    for box in ocr_lines:
        if len(box.text.strip()) >= 3 and box.width > 1.0 and box.height > 1.0:
            if box.height > 1.25 * box.width:
                tall += 1
            elif box.width > 1.25 * box.height:
                wide += 1
    return tall > wide and tall >= 2


def _score_orientation_candidate(
    ocr_lines: Sequence[OCRLine],
    section_found: bool,
    extracted: str,
    avg_conf: float,
) -> tuple[int, int, float, int]:
    return (
        1 if section_found else 0,
        1 if len(extracted.strip()) >= 12 else 0,
        round(avg_conf, 3),
        len(ocr_lines),
    )


def extract_text_from_image(
    image_bytes: bytes,
    ocr_engine: Any,
    filename: str | None = None,
) -> OCRResult:
    """Validate a food-label image, run PaddleOCR, and isolate ingredients text.

    Args:
        image_bytes: Raw bytes from an uploaded JPG, JPEG, or PNG file.
        ocr_engine: Cached PaddleOCR instance returned by ``load_ocr_engine``.
        filename: Optional original filename for extension validation.

    Returns:
        OCRResult containing raw OCR text, prioritized ingredients text, and diagnostics.

    Raises:
        ImageValidationError: If the uploaded image is invalid or unsupported.
        OCRExtractionError: If OCR fails or cannot extract any readable text.
    """
    bgr_image, image_size, blur_score = validate_and_prepare_image(
        image_bytes=image_bytes,
        filename=filename,
    )

    is_blurry = blur_score < BLUR_WARNING_VARIANCE
    warnings: list[str] = []
    if is_blurry:
        warnings.append(
            "The uploaded image appears blurry or low-contrast. Please review and "
            "correct the extracted text before running analysis."
        )

    try:
        ocr_lines = _run_paddle_inference(ocr_engine, bgr_image)
    except OCRExtractionError:
        raise
    except Exception as exc:
        logger.exception("PaddleOCR extraction failed.")
        raise OCRExtractionError(
            f"OCR processing failed on the uploaded image: {exc}"
        ) from exc

    avg_confidence = (
        float(sum(item.confidence for item in ocr_lines) / len(ocr_lines))
        if ocr_lines
        else 0.0
    )
    extracted_ingredients, raw_text, section_found, allergen_declaration = (
        extract_ingredients_section(ocr_lines)
        if ocr_lines
        else ("", "", False, "")
    )

    # Attempt rotated recovery (90/270/180 deg) on sharp images when 0-deg looks rotated or incomplete.
    should_try_rotation = blur_score >= CRITICAL_BLUR_VARIANCE and (
        not ocr_lines
        or _boxes_appear_vertical(ocr_lines)
        or (not section_found and (avg_confidence < 0.72 or len(ocr_lines) < 2))
    )
    if should_try_rotation:
        best_score = _score_orientation_candidate(
            ocr_lines, section_found, extracted_ingredients, avg_confidence
        )
        rotated_used = False
        for rot_code in (
            cv2.ROTATE_90_CLOCKWISE,
            cv2.ROTATE_90_COUNTERCLOCKWISE,
            cv2.ROTATE_180,
        ):
            rot_img = cv2.rotate(bgr_image, rot_code)
            try:
                cand_lines = _run_paddle_inference(ocr_engine, rot_img)
            except Exception:
                continue
            if not cand_lines:
                continue
            cand_raw_plain = "\n".join(line.text for line in cand_lines)
            if cand_raw_plain == "\n".join(line.text for line in ocr_lines) and ocr_lines:
                # Identical output across image rotation (e.g., deterministic mock stub): stop early.
                break
            cand_conf = float(sum(item.confidence for item in cand_lines) / len(cand_lines))
            cand_ing, cand_raw, cand_found, cand_decl = extract_ingredients_section(
                cand_lines
            )
            cand_score = _score_orientation_candidate(
                cand_lines, cand_found, cand_ing, cand_conf
            )
            if cand_score > best_score:
                best_score = cand_score
                ocr_lines = cand_lines
                avg_confidence = cand_conf
                extracted_ingredients = cand_ing
                raw_text = cand_raw
                section_found = cand_found
                allergen_declaration = cand_decl
                rotated_used = True
                if cand_found and cand_conf >= 0.75:
                    break
        if rotated_used:
            warnings.append(
                "Image orientation appeared rotated; automatic rotated OCR recovery was applied. "
                "Please verify the extracted text carefully."
            )

    if not ocr_lines:
        if blur_score < CRITICAL_BLUR_VARIANCE:
            raise OCRExtractionError(
                "The uploaded image is too blurry to read text reliably. Please upload "
                "a sharper, well-lit photo of the ingredients section or use Manual Input."
            )
        raise OCRExtractionError(
            "No readable text was detected in the uploaded image. Ensure the "
            "ingredients list is clearly visible, well-lit, and in focus, or switch "
            "to Manual Input."
        )

    if avg_confidence < 0.50:
        warnings.append(
            "OCR recognition confidence is low. Check for misread ingredient names "
            "in the editor below."
        )

    if not section_found or not extracted_ingredients.strip():
        extracted_ingredients = ""
        section_found = False
        warnings.append(MISSING_INGREDIENTS_WARNING)

    return OCRResult(
        raw_text=raw_text,
        extracted_ingredients=extracted_ingredients,
        ingredients_section_found=section_found,
        line_count=len(ocr_lines),
        average_confidence=avg_confidence,
        blur_score=blur_score,
        is_blurry=is_blurry,
        image_size=image_size,
        warnings=tuple(warnings),
        allergen_declaration=allergen_declaration,
        ocr_lines=tuple(ocr_lines),
    )
