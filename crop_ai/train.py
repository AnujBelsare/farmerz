"""Training module for the crop recommendation system."""

import logging
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

from crop_ai import config as Config

logger = logging.getLogger(__name__)

_FEATURE_COLS = [
    "nitrogen", "phosphorus", "potassium",
    "temperature", "humidity", "rainfall", "ph",
]
_TARGET_COL = "crop"


@dataclass
class TrainingResult:
    accuracy: float
    classification_report: str
    artifact_paths: dict[str, Path]
    elapsed_seconds: float


class Trainer:
    """Train an XGBoost classifier on the Final_Dataset."""

    def train(self, df: pd.DataFrame) -> TrainingResult:
        """Orchestrate the full training pipeline.

        Args:
            df: Cleaned, feature-engineered Final_Dataset.

        Returns:
            TrainingResult with metrics and artifact paths.
        """
        start = time.time()

        X_train, X_test, y_train, y_test = self._split(df)
        scaler = self._fit_scaler(X_train)
        encoder = self._fit_encoder(y_train)

        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        y_train_enc = encoder.transform(y_train)
        y_test_enc = encoder.transform(y_test)

        model = self._fit_model(X_train_scaled, y_train_enc)
        accuracy, report = self._evaluate(model, X_test_scaled, y_test_enc, encoder)
        artifact_paths = self._save_artifacts(model, scaler, encoder)
        self._plot_feature_importance(model, _FEATURE_COLS)

        elapsed = time.time() - start
        return TrainingResult(
            accuracy=accuracy,
            classification_report=report,
            artifact_paths=artifact_paths,
            elapsed_seconds=elapsed,
        )

    def _split(self, df: pd.DataFrame):
        """Split df into train/test sets using Config.RANDOM_SEED and Config.TEST_SIZE."""
        available = [c for c in _FEATURE_COLS if c in df.columns]
        X = df[available].fillna(0)
        y = df[_TARGET_COL]
        return train_test_split(
            X, y,
            test_size=Config.TEST_SIZE,
            random_state=Config.RANDOM_SEED,
        )

    def _fit_scaler(self, X_train: pd.DataFrame) -> StandardScaler:
        """Fit a StandardScaler on training features only."""
        scaler = StandardScaler()
        scaler.fit(X_train)
        return scaler

    def _fit_encoder(self, y_train: pd.Series) -> LabelEncoder:
        """Fit a LabelEncoder on training labels only."""
        encoder = LabelEncoder()
        encoder.fit(y_train)
        return encoder

    def _fit_model(self, X_scaled, y_encoded) -> XGBClassifier:
        """Train an XGBClassifier."""
        model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=Config.RANDOM_SEED,
            eval_metric="mlogloss",
            use_label_encoder=False,
        )
        model.fit(X_scaled, y_encoded)
        return model

    def _evaluate(self, model, X_test_scaled, y_test_enc, encoder) -> tuple[float, str]:
        """Compute accuracy and classification report; log results."""
        y_pred = model.predict(X_test_scaled)
        accuracy = float(accuracy_score(y_test_enc, y_pred))
        report = classification_report(
            y_test_enc, y_pred,
            target_names=encoder.classes_,
            zero_division=0,
        )
        logger.info("Test accuracy: %.4f", accuracy)
        logger.info("Classification report:\n%s", report)
        if accuracy < 0.70:
            logger.warning("Model accuracy %.4f is below the 0.70 threshold", accuracy)
        return accuracy, report

    def _save_artifacts(self, model, scaler, encoder) -> dict[str, Path]:
        """Pickle model, scaler, and encoder to Config.MODELS_DIR."""
        models_dir = Path(Config.MODELS_DIR)
        models_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Saving artifacts to %s", models_dir)
        start = time.time()

        paths: dict[str, Path] = {}
        for name, obj in [("model", model), ("scaler", scaler), ("encoder", encoder)]:
            p = models_dir / f"{name}.pkl"
            with open(p, "wb") as f:
                pickle.dump(obj, f)
            paths[name] = p

        # Save the feature column list so inference uses the same features
        feature_path = models_dir / "feature_cols.pkl"
        with open(feature_path, "wb") as f:
            pickle.dump(_FEATURE_COLS, f)
        paths["feature_cols"] = feature_path

        elapsed = time.time() - start
        logger.info("Artifacts saved in %.2fs: %s", elapsed, {k: str(v) for k, v in paths.items()})
        return paths

    def _plot_feature_importance(self, model, feature_names: list[str]) -> None:
        """Save top-15 feature importance bar chart; skip gracefully if matplotlib missing."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not available — skipping feature importance plot")
            return

        importances = model.feature_importances_
        pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:15]
        names, values = zip(*pairs) if pairs else ([], [])

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(list(names), list(values))
        ax.set_xlabel("Importance")
        ax.set_title("Top-15 Feature Importances")
        ax.invert_yaxis()

        out_path = Path(Config.MODELS_DIR) / "feature_importance.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("Feature importance plot saved to %s", out_path)
