"""Centralized configuration for the crop recommendation system."""

import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_DATA_DIR: Path = Path("crop_ai/data/raw")
PROCESSED_DATA_DIR: Path = Path("crop_ai/data/processed")
MODELS_DIR: Path = Path("crop_ai/models")

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.2

# ---------------------------------------------------------------------------
# Zone rainfall thresholds (mm)
# ---------------------------------------------------------------------------
ZONE_THRESHOLDS: dict = {
    "arid": 250,
    "semi_arid": 750,
    "sub_humid": 1500,
    # >= 1500 -> "humid"
}

# ---------------------------------------------------------------------------
# Kaggle dataset slugs
# ---------------------------------------------------------------------------
KAGGLE_DATASETS: list[str] = [
    "karimipavan/smart-crop-recommendation",
    "ankanhore545/district-wise-major-crops-production-in-india",
    "sujaldhanwani/fao-crop-dataset",
    "arjunyadav99/indian-agricultural-mandi-prices-20232025",
    "kevinmathewsgeorge/india-drought-analysis-data-2000-2023",
]

# ---------------------------------------------------------------------------
# Required columns in Final_Dataset
# ---------------------------------------------------------------------------
REQUIRED_COLUMNS: list[str] = [
    "nitrogen",
    "phosphorus",
    "potassium",
    "temperature",
    "humidity",
    "rainfall",
    "ph",
    "district",
    "state",
    "irrigation_ratio",
    "yield_rice",
    "yield_wheat",
    "npk_sum",
    "n_to_p",
    "p_to_k",
    "zone",
    "crop",
]

# ---------------------------------------------------------------------------
# Inference input keys
# ---------------------------------------------------------------------------
INFERENCE_INPUT_KEYS: list[str] = [
    "nitrogen",
    "phosphorus",
    "potassium",
    "temperature",
    "humidity",
    "rainfall",
    "ph",
]

# ---------------------------------------------------------------------------
# Logging — configure root logger at INFO level writing to stdout
# ---------------------------------------------------------------------------
def configure_logging() -> None:
    """Configure the root logger at INFO level writing to stdout."""
    root_logger = logging.getLogger()
    if root_logger.handlers:
        # Already configured; avoid adding duplicate handlers
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    handler.setFormatter(formatter)
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(handler)


# Apply logging configuration on import
configure_logging()
