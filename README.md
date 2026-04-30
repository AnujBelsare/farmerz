# Crop Recommendation System

A modular machine-learning pipeline that recommends the best crops to grow based on soil composition and climate conditions. Built with Python, XGBoost, and FastAPI.

---

## Table of Contents

1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Installation](#installation)
4. [Configuration](#configuration)
5. [Training the Model](#training-the-model)
   - [CLI Usage](#cli-usage)
   - [Pipeline Stages](#pipeline-stages)
   - [Model Details](#model-details)
   - [Artifacts](#artifacts)
6. [Running the API](#running-the-api)
7. [API Reference](#api-reference)
   - [GET /health](#get-health)
   - [POST /predict](#post-predict)
   - [POST /predict/all](#post-predictall)
   - [Input Field Reference](#input-field-reference)
   - [Error Responses](#error-responses)
8. [Module Reference](#module-reference)
9. [Testing](#testing)
10. [Datasets](#datasets)

---

## Overview

The system takes 7 soil and climate measurements as input and returns ranked crop recommendations with confidence scores. The full pipeline covers:

- Downloading raw agricultural datasets from Kaggle
- Cleaning, normalizing, and imputing missing values
- Engineering derived features (NPK ratios, rainfall zones)
- Merging multiple datasets into a single training set
- Training an XGBoost multi-class classifier
- Serving predictions via a FastAPI REST backend

---

## Project Structure

```
farmBackend/
├── crop_ai/
│   ├── __init__.py
│   ├── config.py              # All constants, paths, hyperparameters
│   ├── data_download.py       # Kaggle dataset downloader
│   ├── data_loader.py         # CSV loader
│   ├── data_cleaning.py       # Column normalization + imputation
│   ├── feature_engineering.py # NPK ratios + rainfall zone assignment
│   ├── merge_pipeline.py      # Dataset merging + validation
│   ├── train.py               # XGBoost training pipeline
│   ├── inference.py           # Artifact loading + prediction
│   ├── api.py                 # FastAPI application
│   └── data/
│       ├── raw/               # Downloaded Kaggle CSVs
│       └── processed/         # Final_Dataset.csv after merging
├── crop_ai/models/            # Saved model artifacts (.pkl files)
├── tests/
│   ├── unit/                  # Unit tests per module
│   ├── property/              # Hypothesis property-based tests
│   └── integration/           # End-to-end CLI and pipeline tests
├── main.py                    # CLI entry point
└── requirements.txt
```

---

## Installation

**Python 3.12+ required.**

```bash
pip install -r requirements.txt
```

To also install `matplotlib` for feature importance plots (optional):

```bash
pip install matplotlib
```

**Kaggle credentials** are required for dataset download. Set them up via:

```bash
# Option 1 — environment variables
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_api_key

# Option 2 — kaggle.json file at ~/.kaggle/kaggle.json
# {"username": "your_username", "key": "your_api_key"}
```

---

## Configuration

All constants live in `crop_ai/config.py`. Edit this file to change paths or hyperparameters — no other files need to change.

| Constant | Default | Description |
|---|---|---|
| `RAW_DATA_DIR` | `crop_ai/data/raw` | Where downloaded CSVs are stored |
| `PROCESSED_DATA_DIR` | `crop_ai/data/processed` | Where `Final_Dataset.csv` is written |
| `MODELS_DIR` | `crop_ai/models` | Where trained artifacts are saved |
| `RANDOM_SEED` | `42` | Seed for reproducible train/test splits |
| `TEST_SIZE` | `0.2` | Fraction of data held out for evaluation |
| `ZONE_THRESHOLDS` | `{arid: 250, semi_arid: 750, sub_humid: 1500}` | Rainfall thresholds in mm |

---

## Training the Model

### CLI Usage

```bash
# Download data, clean, engineer features, merge, train, save artifacts
python main.py --train

# Predict from the command line (after training)
python main.py --predict nitrogen=90 phosphorus=42 potassium=43 \
    temperature=20.87 humidity=82 rainfall=202.93 ph=6.5
```

Example predict output:

```
Top 3 crop recommendations:
  1. rice (confidence: 0.7231)
  2. maize (confidence: 0.1543)
  3. wheat (confidence: 0.0812)
```

### Pipeline Stages

Training runs these stages in order:

```
DataDownloader  →  DataLoader  →  DataCleaner  →  FeatureEngineer
      ↓
MergePipeline  →  Trainer  →  artifacts saved to crop_ai/models/
```

| Stage | Class | What it does |
|---|---|---|
| Download | `DataDownloader` | Downloads 5 Kaggle datasets via `kagglehub` |
| Load | `DataLoader` | Reads each CSV into a pandas DataFrame |
| Clean | `DataCleaner` | Lowercases columns, renames N/P/K, imputes missing values |
| Engineer | `FeatureEngineer` | Adds `npk_sum`, `n_to_p`, `p_to_k`, `zone` columns |
| Merge | `MergePipeline` | Joins datasets, validates required columns, saves CSV |
| Train | `Trainer` | Scales features, encodes labels, trains XGBoost, saves artifacts |

### Model Details

| Property | Value |
|---|---|
| Algorithm | XGBoost (`XGBClassifier`) |
| Task | Multi-class classification |
| Target | `crop` (crop type label) |
| Evaluation metric | `mlogloss` |
| Feature scaling | `StandardScaler` (fit on training set only) |
| Label encoding | `LabelEncoder` |
| Train/test split | 80% / 20%, stratified by `RANDOM_SEED = 42` |
| Accuracy threshold | Warning logged if accuracy < 0.70 |

**Training features (13 total):**

| Feature | Description |
|---|---|
| `nitrogen` | Soil nitrogen content (kg/ha) |
| `phosphorus` | Soil phosphorus content (kg/ha) |
| `potassium` | Soil potassium content (kg/ha) |
| `temperature` | Average temperature (°C) |
| `humidity` | Relative humidity (%) |
| `rainfall` | Annual rainfall (mm) |
| `ph` | Soil pH |
| `irrigation_ratio` | Fraction of irrigated area |
| `yield_rice` | Historical rice yield |
| `yield_wheat` | Historical wheat yield |
| `npk_sum` | nitrogen + phosphorus + potassium |
| `n_to_p` | nitrogen / phosphorus (NaN if phosphorus = 0) |
| `p_to_k` | phosphorus / potassium (NaN if potassium = 0) |

**Rainfall zone assignment:**

| Zone | Rainfall range |
|---|---|
| `arid` | < 250 mm |
| `semi_arid` | 250 – 749 mm |
| `sub_humid` | 750 – 1499 mm |
| `humid` | ≥ 1500 mm |

### Artifacts

After training, these files are saved to `crop_ai/models/`:

| File | Contents |
|---|---|
| `model.pkl` | Trained `XGBClassifier` |
| `scaler.pkl` | Fitted `StandardScaler` |
| `encoder.pkl` | Fitted `LabelEncoder` (maps integers back to crop names) |
| `feature_cols.pkl` | Ordered list of feature column names used during training |
| `feature_importance.png` | Bar chart of top-15 feature importances (if matplotlib installed) |

---

## Running the API

```bash
uvicorn crop_ai.api:app --reload --host 0.0.0.0 --port 8000
```

The API loads model artifacts at startup. If artifacts are not found, it will retry on the first request.

Interactive docs are available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

---

## API Reference

### GET /health

Returns the current health status of the API and whether the model is loaded.

**Response `200 OK`:**

```json
{
  "status": "ok",
  "model_loaded": true,
  "version": "1.0.0"
}
```

---

### POST /predict

Returns the **top 3** crop recommendations for the given soil and climate inputs.

**Request body:**

```json
{
  "nitrogen": 90,
  "phosphorus": 42,
  "potassium": 43,
  "temperature": 20.87,
  "humidity": 82.0,
  "rainfall": 202.93,
  "ph": 6.5
}
```

**Response `200 OK`:**

```json
{
  "top_crop": "rice",
  "recommendations": [
    { "rank": 1, "crop": "rice",   "confidence": 0.7231, "confidence_pct": "72.3%" },
    { "rank": 2, "crop": "maize",  "confidence": 0.1543, "confidence_pct": "15.4%" },
    { "rank": 3, "crop": "wheat",  "confidence": 0.0812, "confidence_pct": "8.1%"  }
  ]
}
```

**cURL example:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "nitrogen": 90, "phosphorus": 42, "potassium": 43,
    "temperature": 20.87, "humidity": 82.0,
    "rainfall": 202.93, "ph": 6.5
  }'
```

---

### POST /predict/all

Returns **all crops** ranked by confidence score. Useful for displaying a full probability distribution in your app.

**Request body:** same as `/predict`

**Response `200 OK`:**

```json
{
  "crops": [
    { "rank": 1, "crop": "rice",      "confidence": 0.7231, "confidence_pct": "72.3%" },
    { "rank": 2, "crop": "maize",     "confidence": 0.1543, "confidence_pct": "15.4%" },
    { "rank": 3, "crop": "wheat",     "confidence": 0.0812, "confidence_pct": "8.1%"  },
    { "rank": 4, "crop": "cotton",    "confidence": 0.0214, "confidence_pct": "2.1%"  },
    ...
  ],
  "input_summary": {
    "nitrogen": 90.0,
    "phosphorus": 42.0,
    "potassium": 43.0,
    "temperature": 20.87,
    "humidity": 82.0,
    "rainfall": 202.93,
    "ph": 6.5
  }
}
```

---

### Input Field Reference

All fields are required. Values outside the valid range return `HTTP 422`.

| Field | Type | Min | Max | Unit | Description |
|---|---|---|---|---|---|
| `nitrogen` | float | 0 | 140 | kg/ha | Nitrogen content in soil |
| `phosphorus` | float | 0 | 145 | kg/ha | Phosphorus content in soil |
| `potassium` | float | 0 | 205 | kg/ha | Potassium content in soil |
| `temperature` | float | 0 | 50 | °C | Average ambient temperature |
| `humidity` | float | 0 | 100 | % | Relative humidity |
| `rainfall` | float | 0 | 3000 | mm | Annual rainfall |
| `ph` | float | 0 | 14 | — | Soil pH |

---

### Error Responses

| Status | When |
|---|---|
| `422 Unprocessable Entity` | A required field is missing or a value is out of range |
| `503 Service Unavailable` | Model artifacts not found — run `python main.py --train` first |
| `500 Internal Server Error` | Unexpected error during prediction |

**422 example:**

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "nitrogen"],
      "msg": "Field required"
    }
  ]
}
```

**503 example:**

```json
{
  "detail": "Model artifacts not found. Run training first."
}
```

---

## Module Reference

### `crop_ai.config`

Central configuration module. Imported by all other modules. Configures the root logger at INFO level on import.

### `crop_ai.data_download.DataDownloader`

| Method | Description |
|---|---|
| `download_all()` | Downloads all datasets in `Config.KAGGLE_DATASETS`. Returns `dict[slug, Path]`. Raises on first failure. |
| `_download_one(slug)` | Downloads a single dataset. Logs ERROR and re-raises on failure. |

### `crop_ai.data_loader.DataLoader`

| Method | Description |
|---|---|
| `load_csv(path)` | Reads a CSV into a DataFrame. Raises `FileNotFoundError` or `ValueError`. Logs shape at INFO. |
| `load_all(paths)` | Calls `load_csv` for each entry in a `dict[name, path]`. Returns `dict[name, DataFrame]`. |

### `crop_ai.data_cleaning.DataCleaner`

| Method | Description |
|---|---|
| `clean(df)` | Normalizes columns then imputes. Raises `ValueError` if result is empty. |
| `_normalize_columns(df)` | Lowercases and strips all column names. Renames `n`→`nitrogen`, `p`→`phosphorus`, `k`→`potassium`. |
| `_impute(df)` | Fills numeric NaNs with column median, categorical NaNs with column mode. Logs imputed counts at INFO. |

### `crop_ai.feature_engineering.FeatureEngineer`

| Method | Description |
|---|---|
| `engineer(df)` | Runs both helpers. Raises `KeyError` if required columns are missing. |
| `_compute_npk_features(df)` | Adds `npk_sum`, `n_to_p`, `p_to_k` columns. Division by zero yields `NaN`. |
| `_assign_zone(df)` | Adds `zone` column based on `rainfall` and `Config.ZONE_THRESHOLDS`. Logs zone distribution at INFO. |

### `crop_ai.merge_pipeline.MergePipeline`

| Method | Description |
|---|---|
| `merge(dataframes)` | Joins `icrisat` + `weather` on `district`/`state`, concatenates with `smart_crop`. Validates required columns. |
| `_validate_columns(df)` | Returns list of columns from `Config.REQUIRED_COLUMNS` missing from `df`. |
| `save(df)` | Writes `Final_Dataset.csv` to `Config.PROCESSED_DATA_DIR`. Returns the output path. |

### `crop_ai.train.Trainer`

| Method | Description |
|---|---|
| `train(df)` | Orchestrates the full training pipeline. Returns a `TrainingResult` dataclass. |
| `_split(df)` | 80/20 train/test split using `Config.RANDOM_SEED`. |
| `_fit_scaler(X_train)` | Fits `StandardScaler` on training features only. |
| `_fit_encoder(y_train)` | Fits `LabelEncoder` on training labels only. |
| `_fit_model(X_scaled, y_encoded)` | Trains `XGBClassifier`. |
| `_evaluate(...)` | Computes accuracy and classification report. Logs WARNING if accuracy < 0.70. |
| `_save_artifacts(...)` | Pickles model, scaler, encoder, and feature column list to `Config.MODELS_DIR`. |
| `_plot_feature_importance(...)` | Saves top-15 bar chart as `feature_importance.png`. Skips gracefully if matplotlib is absent. |

**`TrainingResult` fields:**

| Field | Type | Description |
|---|---|---|
| `accuracy` | float | Test set accuracy (0.0 – 1.0) |
| `classification_report` | str | Full sklearn classification report |
| `artifact_paths` | dict | Mapping of artifact name to saved file path |
| `elapsed_seconds` | float | Total training time in seconds |

### `crop_ai.inference.InferenceEngine`

| Method | Description |
|---|---|
| `predict(input_dict)` | Validates input, loads artifacts if needed, returns top-3 crops as `[{"crop": str, "confidence": float}]`. |
| `_validate_input(input_dict)` | Raises `KeyError` listing any missing keys from `Config.INFERENCE_INPUT_KEYS`. |
| `_load_artifacts()` | Loads `model.pkl`, `scaler.pkl`, `encoder.pkl`, `feature_cols.pkl` from `Config.MODELS_DIR`. Raises `FileNotFoundError` if any are missing. |

Artifacts are lazy-loaded on the first `predict()` call and cached for all subsequent calls.

---

## Testing

```bash
# Run all tests
py -m pytest tests/ -v

# Run only unit tests
py -m pytest tests/unit/ -v

# Run only property-based tests
py -m pytest tests/property/ -v

# Run only integration tests
py -m pytest tests/integration/ -v
```

The test suite includes:

| Type | Count | What is covered |
|---|---|---|
| Unit tests | 39 | Each module's public interface, error paths, logging |
| Property-based tests | 10 | Universal correctness properties via `hypothesis` |
| Integration tests | 4 | Full CLI pipeline and end-to-end train → predict flow |

**Property tests (hypothesis, 100 examples each):**

| Property | Validates |
|---|---|
| CSV loading returns valid DataFrame | `DataLoader.load_csv` shape matches file content |
| Column normalization | All columns lowercase, stripped, NPK renamed |
| Imputation completeness | No NaNs remain; imputed values equal pre-clean median/mode |
| NPK derived features correctness | `npk_sum`, `n_to_p`, `p_to_k` are arithmetically exact |
| Zone assignment correctness | Every row's `zone` matches threshold rules |
| Final_Dataset required columns | Merged result always contains all `Config.REQUIRED_COLUMNS` |
| Deterministic train/test split | Same seed → identical row indices across two calls |
| Scaler fitted on training data only | `scaler.mean_` and `scaler.scale_` match training set statistics |
| Predict output validity | Output is exactly 3 items; confidence in [0, 1]; probabilities sum to 1 |
| Deterministic inference | Same input → identical output across two calls |

---

## Datasets

Five Kaggle datasets are used. A Kaggle account and API key are required.

| Slug | Description |
|---|---|
| `karimipavan/smart-crop-recommendation` | Primary crop recommendation dataset with soil and climate features |
| `ankanhore545/district-wise-major-crops-production-in-india` | District-level crop production data (ICRISAT) |
| `sujaldhanwani/fao-crop-dataset` | FAO crop statistics |
| `arjunyadav99/indian-agricultural-mandi-prices-20232025` | Mandi price data |
| `kevinmathewsgeorge/india-drought-analysis-data-2000-2023` | Drought and weather data |
#   f a r m e r z  
 