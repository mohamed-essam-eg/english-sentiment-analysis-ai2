"""Safe model discovery, startup loading, and inference for available models."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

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

import joblib
import numpy as np

from api import PROJECT_ROOT
from api.schemas import ModelInfo, clean_review_text

logger = logging.getLogger(__name__)

MODEL_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "tfidf_logreg",
        "display_name": "TF-IDF + Logistic Regression (Baseline)",
        "short_name": "TF-IDF (LR)",
        "model_type": "baseline",
    },
    {
        "key": "distilbert",
        "display_name": "DistilBERT (distilbert-base-uncased)",
        "short_name": "DistilBERT",
        "model_type": "transformer",
    },
    {
        "key": "bert",
        "display_name": "BERT-base (bert-base-uncased)",
        "short_name": "BERT-base",
        "model_type": "transformer",
    },
    {
        "key": "roberta",
        "display_name": "RoBERTa-base (roberta-base)",
        "short_name": "RoBERTa",
        "model_type": "transformer",
    },
    {
        "key": "albert",
        "display_name": "ALBERT-base-v2 (albert-base-v2)",
        "short_name": "ALBERT",
        "model_type": "transformer",
    },
    {
        "key": "electra",
        "display_name": "ELECTRA-small (google/electra-small-discriminator)",
        "short_name": "ELECTRA",
        "model_type": "transformer",
    },
    {
        "key": "deberta",
        "display_name": "DeBERTa-v3-small (microsoft/deberta-v3-small)",
        "short_name": "DeBERTa-v3",
        "model_type": "transformer",
    },
)

SPEC_BY_KEY: dict[str, dict[str, str]] = {spec["key"]: spec for spec in MODEL_SPECS}

_TRANSFORMER_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
_TRANSFORMER_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "spiece.model",
    "spm.model",
)


@dataclass
class LoadedModelEntry:
    """Holds a loaded model handle alongside its verified metadata."""

    info: ModelInfo
    handle: Any


class ModelManager:
    """Discovers, validates, caches, and serves verified sentiment models."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        results_dir: Optional[Path] = None,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir else PROJECT_ROOT / "models"
        self.results_dir = Path(results_dir) if results_dir else PROJECT_ROOT / "docs" / "results"
        self._entries: dict[str, LoadedModelEntry] = {}
        self._device: str = "cpu"

    @property
    def device(self) -> str:
        return self._device

    def available_keys(self) -> list[str]:
        return list(self._entries.keys())

    def default_model_key(self) -> Optional[str]:
        if "tfidf_logreg" in self._entries:
            return "tfidf_logreg"
        return next(iter(self._entries.keys()), None)

    def get_models_info(self) -> list[ModelInfo]:
        return [entry.info for entry in self._entries.values()]

    def has_model(self, model_key: str) -> bool:
        return model_key in self._entries

    def _has_verified_artifacts(self, key: str, model_type: str) -> bool:
        model_dir = self.models_dir / key
        if not model_dir.is_dir():
            return False

        if model_type == "baseline":
            vec_path = model_dir / "tfidf_vectorizer.joblib"
            clf_path = model_dir / "logreg_model.joblib"
            return (
                vec_path.is_file()
                and vec_path.stat().st_size > 0
                and clf_path.is_file()
                and clf_path.stat().st_size > 0
            )

        config_ok = (model_dir / "config.json").is_file()
        weights_ok = any(
            (model_dir / fname).is_file() and (model_dir / fname).stat().st_size > 0
            for fname in _TRANSFORMER_WEIGHT_FILES
        )
        tokenizer_ok = any((model_dir / fname).is_file() for fname in _TRANSFORMER_TOKENIZER_FILES)
        return config_ok and weights_ok and tokenizer_ok

    def _read_result_metadata(self, key: str) -> Optional[dict[str, Any]]:
        result_path = self.results_dir / f"{key}.json"
        if not result_path.is_file():
            return None
        try:
            with result_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning("Failed to parse result JSON for %s (%s): %s", key, result_path, exc)
            return None

    def _build_model_info(self, spec: dict[str, str], loaded: bool) -> ModelInfo:
        key = spec["key"]
        model_type = spec["model_type"]
        result_data = self._read_result_metadata(key)

        metrics: Optional[dict[str, float]] = None
        if result_data and isinstance(result_data.get("test_metrics"), dict):
            raw_metrics = result_data["test_metrics"]
            metrics = {
                metric_name: round(float(raw_metrics[metric_name]), 4)
                for metric_name in ("accuracy", "precision", "recall", "f1")
                if metric_name in raw_metrics
            }

        if model_type == "baseline":
            evaluated = metrics is not None
            experimental = False
            fair_comparison = evaluated
            status = "available"
            evaluation_scope = "Full fair test split (24,676 reviews)" if evaluated else "Artifacts only"
            note = (
                "Fully evaluated baseline on the 24,676-review test split."
                if evaluated
                else "Baseline artifacts loaded; evaluation JSON not found."
            )
        else:
            cpu_fallback = bool(result_data.get("cpu_fallback_active")) if result_data else True
            evaluated = metrics is not None and not cpu_fallback
            experimental = (result_data is None) or cpu_fallback
            fair_comparison = (result_data is not None) and (not cpu_fallback)
            status = "experimental" if experimental else "available"
            if result_data is None:
                evaluation_scope = "Experimental CPU-subset model (results JSON missing; not fair-comparable)"
                note = (
                    "Experimental CPU-subset model trained on 1,500 samples for 1 epoch. "
                    "Not a fair-comparison model; full GPU training and evaluation JSON are pending."
                )
            elif cpu_fallback:
                evaluation_scope = str(
                    result_data.get("evaluation_scope", "CPU subset (not fair-comparable)")
                )
                note = (
                    "Experimental CPU-subset model; not fair-comparable against the full test split."
                )
            else:
                evaluation_scope = str(
                    result_data.get("evaluation_scope", "Full fair test split")
                )
                note = "Fully evaluated Transformer model on the shared test split."

        return ModelInfo(
            key=key,
            display_name=spec["display_name"],
            short_name=spec["short_name"],
            model_type=model_type,  # type: ignore[arg-type]
            status=status,  # type: ignore[arg-type]
            evaluated=evaluated,
            experimental=experimental,
            fair_comparison=fair_comparison,
            evaluation_scope=evaluation_scope,
            loaded=loaded,
            note=note,
            metrics=metrics,
        )

    def _load_handle(self, key: str, model_type: str) -> Any:
        model_dir = self.models_dir / key
        if model_type == "baseline":
            vectorizer = joblib.load(model_dir / "tfidf_vectorizer.joblib")
            classifier = joblib.load(model_dir / "logreg_model.joblib")
            return {"vectorizer": vectorizer, "classifier": classifier}

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True
        )
        model.to(device)
        model.eval()
        neg_idx, pos_idx = _resolve_label_indices(model.config.id2label)
        return {
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "neg_idx": neg_idx,
            "pos_idx": pos_idx,
        }

    def preload_available_models(self) -> list[str]:
        """Discover verified models and load each once into memory."""
        loaded_entries: dict[str, LoadedModelEntry] = {}
        for spec in MODEL_SPECS:
            key = spec["key"]
            model_type = spec["model_type"]
            if not self._has_verified_artifacts(key, model_type):
                logger.info("Skipping unavailable/incomplete model '%s'", key)
                continue

            try:
                handle = self._load_handle(key, model_type)
                info = self._build_model_info(spec, loaded=True)
                loaded_entries[key] = LoadedModelEntry(info=info, handle=handle)
                logger.info("Loaded model '%s' (%s)", key, info.status)
            except Exception as exc:
                logger.exception("Failed to load model '%s'; excluding from available models: %s", key, exc)

        self._entries = loaded_entries
        return list(self._entries.keys())

    def predict(self, text: str, model_key: str) -> dict[str, Any]:
        """Run sentiment prediction using a verified, loaded model."""
        if model_key not in self._entries:
            raise KeyError(f"Model '{model_key}' is not available.")

        cleaned = clean_review_text(text)
        if not cleaned:
            raise ValueError("Review text must not be empty.")

        entry = self._entries[model_key]
        info = entry.info
        handle = entry.handle

        t_start = time.perf_counter()
        if info.model_type == "baseline":
            vec = handle["vectorizer"]
            clf = handle["classifier"]
            raw_probs = clf.predict_proba(vec.transform([cleaned]))[0]
            classes = [int(c) for c in getattr(clf, "classes_", [0, 1])]
            neg_idx = classes.index(0) if 0 in classes else 0
            pos_idx = classes.index(1) if 1 in classes else 1
            prob_neg = float(raw_probs[neg_idx])
            prob_pos = float(raw_probs[pos_idx])
        else:
            import torch

            tok = handle["tokenizer"]
            mdl = handle["model"]
            device = handle["device"]
            neg_idx = handle["neg_idx"]
            pos_idx = handle["pos_idx"]
            encoded = tok(
                [cleaned],
                truncation=True,
                max_length=256,
                padding=True,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                logits = mdl(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            prob_neg = float(probs[neg_idx])
            prob_pos = float(probs[pos_idx])

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        sentiment = "Positive" if prob_pos >= prob_neg else "Negative"
        confidence = prob_pos if sentiment == "Positive" else prob_neg
        warning = info.note if info.experimental else None

        return {
            "sentiment": sentiment,
            "confidence": round(float(confidence), 6),
            "probabilities": {
                "Negative": round(float(prob_neg), 6),
                "Positive": round(float(prob_pos), 6),
            },
            "model": info.key,
            "model_name": info.display_name,
            "experimental": info.experimental,
            "warning": warning,
            "inference_ms": round(float(elapsed_ms), 3),
        }


def _resolve_label_indices(id2label: Optional[dict[Any, str]]) -> tuple[int, int]:
    """Map Negative/Positive label names to class indices safely."""
    if not id2label:
        return 0, 1
    neg_idx = 0
    pos_idx = 1
    for idx_raw, label_name in id2label.items():
        idx = int(idx_raw)
        lowered = str(label_name).strip().lower()
        if lowered in {"neg", "negative", "label_0"}:
            neg_idx = idx
        elif lowered in {"pos", "positive", "label_1"}:
            pos_idx = idx
    return neg_idx, pos_idx
