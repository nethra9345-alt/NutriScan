"""Inference module for NutriScan DistilBERT food additive classification.

This module is intentionally decoupled from the Streamlit UI so it can be
imported, tested, and deployed independently.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Sequence

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

logger = logging.getLogger(__name__)

MODEL_REPO_ID: str = "NethraRathinam/nutriscan-distilbert"
TOKENIZER_NAME: str = "distilbert-base-uncased"
MAX_SEQUENCE_LENGTH: int = 256
DEFAULT_THRESHOLD: float = 0.5

# Exact label order matching the fine-tuned model's output logits (indices 0..13).
ADDITIVE_CATEGORIES: tuple[str, ...] = (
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

CATEGORY_DISPLAY_NAMES: dict[str, str] = {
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


class ModelLoadError(RuntimeError):
    """Raised when loading the model or tokenizer from Hugging Face fails."""


class InferenceError(RuntimeError):
    """Raised when tokenization or model forward pass fails."""


@dataclass(frozen=True)
class CategoryScore:
    """Prediction score for a single food additive functional category."""

    key: str
    display_name: str
    confidence: float
    predicted: bool


@dataclass(frozen=True)
class PredictionResult:
    """Complete multi-label prediction output for an ingredient list."""

    input_text: str
    threshold: float
    scores: tuple[CategoryScore, ...]
    predicted_categories: tuple[CategoryScore, ...]
    device: str


@dataclass(frozen=True)
class ModelArtifacts:
    """Loaded tokenizer, model, and execution device."""

    tokenizer: PreTrainedTokenizerBase
    model: PreTrainedModel
    device: torch.device


def format_category_name(category_key: str) -> str:
    """Convert a snake_case category key to a human-readable label."""
    return CATEGORY_DISPLAY_NAMES.get(
        category_key, category_key.replace("_", " ").title()
    )


def load_model_artifacts(
    model_repo_id: str = MODEL_REPO_ID,
    tokenizer_name: str = TOKENIZER_NAME,
    device: str | torch.device | None = None,
) -> ModelArtifacts:
    """Load the fine-tuned DistilBERT model and tokenizer from Hugging Face.

    Args:
        model_repo_id: Hugging Face Hub repository containing model weights.
        tokenizer_name: Pretrained tokenizer identifier (`distilbert-base-uncased`).
        device: Optional target device. Defaults to CUDA if available, else CPU.

    Returns:
        ModelArtifacts containing the tokenizer, eval-mode model, and device.

    Raises:
        ModelLoadError: If downloading or initializing the model/tokenizer fails.
    """
    try:
        resolved_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if tokenizer is None:
            raise ModelLoadError(
                f"Tokenizer '{tokenizer_name}' could not be initialized."
            )
        model = AutoModelForSequenceClassification.from_pretrained(model_repo_id)
        model.to(resolved_device)
        model.eval()

        num_labels = getattr(model.config, "num_labels", len(ADDITIVE_CATEGORIES))
        if num_labels != len(ADDITIVE_CATEGORIES):
            raise ModelLoadError(
                f"Expected {len(ADDITIVE_CATEGORIES)} output labels, "
                f"but loaded model has {num_labels}."
            )

        return ModelArtifacts(
            tokenizer=tokenizer,
            model=model,
            device=resolved_device,
        )
    except ModelLoadError:
        raise
    except Exception as exc:
        logger.exception("Failed to load NutriScan model artifacts.")
        raise ModelLoadError(
            f"Unable to load model '{model_repo_id}' with tokenizer "
            f"'{tokenizer_name}': {exc}"
        ) from exc


def predict_additives(
    ingredient_text: str,
    artifacts: ModelArtifacts,
    threshold: float = DEFAULT_THRESHOLD,
    categories: Sequence[str] = ADDITIVE_CATEGORIES,
) -> PredictionResult:
    """Predict food additive functional categories for an ingredient text.

    Args:
        ingredient_text: Raw ingredient list string from a food label.
        artifacts: Loaded ModelArtifacts instance.
        threshold: Probability cutoff in [0.0, 1.0] for positive predictions.
        categories: Ordered sequence of category keys matching model logits.

    Returns:
        PredictionResult with scores for all 14 categories and active predictions.

    Raises:
        ValueError: If ingredient_text is empty/whitespace or threshold is invalid.
        InferenceError: If tokenization or model execution fails.
    """
    cleaned_text = ingredient_text.strip() if isinstance(ingredient_text, str) else ""
    if not cleaned_text:
        raise ValueError("Please enter an ingredient list before running analysis.")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Threshold must be between 0.0 and 1.0, got {threshold}.")

    try:
        encoded = artifacts.tokenizer(
            cleaned_text,
            truncation=True,
            max_length=MAX_SEQUENCE_LENGTH,
            padding=True,
            return_tensors="pt",
        )
        encoded = encoded.to(artifacts.device)

        with torch.no_grad():
            outputs = artifacts.model(**encoded)
            probs_tensor = torch.sigmoid(outputs.logits).squeeze(0).detach().cpu()

        if probs_tensor.ndim == 0:
            probabilities = [float(probs_tensor.item())]
        else:
            probabilities = [float(prob) for prob in probs_tensor.tolist()]

        if len(probabilities) != len(categories):
            raise InferenceError(
                f"Model returned {len(probabilities)} scores, expected {len(categories)}."
            )

        scores = tuple(
            CategoryScore(
                key=category_key,
                display_name=format_category_name(category_key),
                confidence=float(prob),
                predicted=float(prob) >= threshold,
            )
            for category_key, prob in zip(categories, probabilities)
        )

        predicted = tuple(
            sorted(
                (score for score in scores if score.predicted),
                key=lambda item: item.confidence,
                reverse=True,
            )
        )

        return PredictionResult(
            input_text=cleaned_text,
            threshold=threshold,
            scores=scores,
            predicted_categories=predicted,
            device=str(artifacts.device),
        )
    except (ValueError, InferenceError):
        raise
    except Exception as exc:
        logger.exception("Inference failed for NutriScan input.")
        raise InferenceError(f"Prediction failed during model inference: {exc}") from exc
