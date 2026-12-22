"""Pydantic request and response schemas for the Sentiment Analysis API."""

from __future__ import annotations

import html
import re
from typing import Literal, Optional

# --- Project-root bootstrap: makes this file runnable from any folder --------
# The project root is derived from this file's own location, never from the
# current working directory, so all of these work:
#   python -m gui.app            (from the project root)
#   python gui\api_client.py     (from inside gui\, or from anywhere)
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))
# -----------------------------------------------------------------------------

from pydantic import BaseModel, Field, field_validator

_HTML_TAG_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_review_text(text: str) -> str:
    """Clean review text consistently with the preprocessing pipeline."""
    if not isinstance(text, str):
        return ""
    cleaned = _HTML_TAG_RE.sub(" ", text)
    cleaned = html.unescape(cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


class PredictRequest(BaseModel):
    """Request payload for sentiment prediction."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=50000,
        description="English movie review text to classify.",
        examples=[
            "This movie was absolutely wonderful! The story was engaging and the acting was superb."
        ],
    )
    model: str = Field(
        default="tfidf_logreg",
        min_length=1,
        max_length=64,
        description="Verified available model key (e.g. 'tfidf_logreg' or 'bert').",
        examples=["tfidf_logreg"],
    )

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = clean_review_text(value)
        if not cleaned:
            raise ValueError("Review text must not be empty or whitespace/HTML-only.")
        return cleaned

    @field_validator("model")
    @classmethod
    def validate_model_key(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("Model name must not be empty.")
        return normalized


class PredictResponse(BaseModel):
    """Response payload for sentiment prediction."""

    sentiment: Literal["Positive", "Negative"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    model: str
    model_name: str
    experimental: bool
    warning: Optional[str] = None
    inference_ms: float = Field(..., ge=0.0)


class ModelInfo(BaseModel):
    """Metadata describing a verified available model."""

    key: str
    display_name: str
    short_name: str
    model_type: Literal["baseline", "transformer"]
    status: Literal["available", "experimental"]
    evaluated: bool
    experimental: bool
    fair_comparison: bool
    evaluation_scope: str
    loaded: bool
    note: Optional[str] = None
    metrics: Optional[dict[str, float]] = None


class ModelsResponse(BaseModel):
    """Response payload for listing verified available models."""

    count: int
    default_model: Optional[str] = None
    models: list[ModelInfo]


class HealthResponse(BaseModel):
    """Response payload for service health check."""

    status: Literal["ok", "degraded"]
    service: str
    models_loaded: int
    available_models: list[str]
    device: str


class ErrorResponse(BaseModel):
    """Consistent JSON error payload returned for all API errors."""

    error: str
    message: str
    detail: Optional[object] = None
    available_models: Optional[list[str]] = None
