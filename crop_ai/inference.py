"""Inference engine for the crop recommendation system."""

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crop_ai import config as Config

logger = logging.getLogger(__name__)


class InferenceEngine:
    """Load trained artifacts and produce top-3 crop recommendations."""

    def __init__(self) -> None:
        self._model: Any = None
        self._scaler: Any = None
        self._encoder: Any = None
        self._feature_cols: list[str] | None = None

    def _validate_input(self, input_dict: dict) -> None:
        """Raise KeyError identifying any missing key from Config.INFERENCE_INPUT_KEYS."""
        missing = [k for k in Config.INFERENCE_INPUT_KEYS if k not in input_dict]
        if missing:
            raise KeyError(f"Missing required input keys: {missing}")

    def _load_artifacts(self) -> None:
        """Lazy-load model, scaler, encoder, and feature_cols from Config.MODELS_DIR.

        Raises:
            FileNotFoundError: If any required artifact file is missing.
        """
        models_dir = Path(Config.MODELS_DIR)
        artifacts = {"model": None, "scaler": None, "encoder": None}

        for name in artifacts:
            path = models_dir / f"{name}.pkl"
            if not path.exists():
                raise FileNotFoundError(f"Artifact not found: {path}")
            with open(path, "rb") as f:
                artifacts[name] = pickle.load(f)

        self._model = artifacts["model"]
        self._scaler = artifacts["scaler"]
        self._encoder = artifacts["encoder"]

        # Load feature column list if available (saved by Trainer)
        feature_path = models_dir / "feature_cols.pkl"
        if feature_path.exists():
            with open(feature_path, "rb") as f:
                self._feature_cols = pickle.load(f)
        else:
            self._feature_cols = Config.INFERENCE_INPUT_KEYS

        logger.info("Artifacts loaded from %s", models_dir)

    def predict(self, input_dict: dict) -> list[dict]:
        """Validate input, run inference, return top-3 crops with confidence scores.

        Args:
            input_dict: Dict mapping feature names to numeric values.

        Returns:
            List of exactly 3 dicts: [{"crop": str, "confidence": float}, ...]
            sorted by confidence descending.

        Raises:
            KeyError: If a required input key is missing.
            FileNotFoundError: If artifact files are absent.
        """
        self._validate_input(input_dict)

        if self._model is None:
            self._load_artifacts()

        # Build feature vector using the columns the scaler was trained on
        # Missing columns (not in INFERENCE_INPUT_KEYS) default to 0.0
        feature_values = [[float(input_dict.get(k, 0.0)) for k in self._feature_cols]]
        X = self._scaler.transform(feature_values)

        proba = self._model.predict_proba(X)[0]  # shape: (n_classes,)
        classes = self._encoder.classes_

        # Sort by confidence descending, take top 3
        top3_indices = np.argsort(proba)[::-1][:3]
        results = [
            {"crop": str(classes[i]), "confidence": float(proba[i])}
            for i in top3_indices
        ]
        return results
