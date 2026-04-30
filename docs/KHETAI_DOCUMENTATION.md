# KhetAI — Complete Project Documentation

> AI-powered crop recommendation system for Indian farmers.  
> Recommends the best crop to grow based on soil nutrients, live weather, and district-level historical soil data.

---

## Table of Contents

1. [What KhetAI Does](#1-what-khetai-does)
2. [System Architecture](#2-system-architecture)
3. [Dataset](#3-dataset)
4. [District Soil Database](#4-district-soil-database)
5. [ML Model](#5-ml-model)
6. [Feature Engineering](#6-feature-engineering)
7. [Model Accuracy & Performance](#7-model-accuracy--performance)
8. [Supported Crops (22)](#8-supported-crops-22)
9. [Backend Services](#9-backend-services)
10. [Web Application](#10-web-application)
11. [API Reference](#11-api-reference)
12. [Running the Project](#12-running-the-project)
13. [Running Tests](#13-running-tests)
14. [Project File Structure](#14-project-file-structure)
15. [Environment Variables](#15-environment-variables)

---

## 1. What KhetAI Does

KhetAI helps Indian farmers decide which crop to grow by analysing:

- **Soil nutrients** — Nitrogen, Phosphorus, Potassium, and pH
- **Climate conditions** — Temperature, Humidity, and Rainfall
- **District-level soil data** — Pre-computed averages from 50+ million soil samples across 738 Indian districts

A farmer selects their **state and district** from a dropdown. The app automatically fills in the soil parameters from the district database and fetches live weather. The farmer can review and override any value, then get a ranked list of the top 3 crops with confidence scores.

---

## 2. System Architecture

```
Browser (Next.js)
    │
    ├── GET /api/states          ─┐
    ├── GET /api/districts        │  Next.js API Routes
    ├── GET /api/district-data    │  (proxy layer)
    ├── GET /api/weather          │
    └── POST /api/predict        ─┘
              │
              ▼
    District Service (FastAPI, port 8001)
    backend/main.py
    ├── GET  /states              → soil_service (district_soil_lookup.csv)
    ├── GET  /districts           → soil_service
    ├── GET  /district-data/{id}  → soil_service + weather_service
    │                               (OpenWeatherMap + imd_rainfall_lookup.csv)
    └── POST /predict             → model_service (proxy)
              │
              ▼
    Crop AI Service (FastAPI, port 8000)
    crop_ai/api.py
    └── POST /predict             → InferenceEngine (XGBoost model)
```

**Three separate processes run simultaneously:**

| Process | Port | Technology | Purpose |
|---------|------|-----------|---------|
| Next.js web app | 3000 | Next.js 14, React 18, Tailwind | User interface |
| District Service | 8001 | FastAPI, pandas | District lookup, weather, proxy |
| Crop AI Service | 8000 | FastAPI, XGBoost | ML inference |

---

## 3. Dataset

### Primary Training Dataset

| Property | Value |
|----------|-------|
| Source | [Kaggle — karimipavan/smart-crop-recommendation](https://www.kaggle.com/datasets/karimipavan/smart-crop-recommendation) |
| File | `Crop_recommendation.csv` |
| Rows | **2,200** |
| Columns | 8 (7 features + 1 label) |
| Class balance | Perfectly balanced — **100 samples per crop** |
| Missing values | None |
| Duplicates | None |

### Input Features

| Feature | Description | Unit | Range |
|---------|-------------|------|-------|
| `nitrogen` | Nitrogen content in soil | kg/ha | 0 – 140 |
| `phosphorus` | Phosphorus content in soil | kg/ha | 0 – 145 |
| `potassium` | Potassium content in soil | kg/ha | 0 – 205 |
| `temperature` | Average ambient temperature | °C | 0 – 50 |
| `humidity` | Relative humidity | % | 0 – 100 |
| `rainfall` | Annual rainfall | mm | 0 – 3,000 |
| `ph` | Soil pH | — | 0 – 14 |

### Why Only This Dataset?

Five Kaggle datasets were downloaded and evaluated. Only the smart-crop-recommendation dataset has the correct structure (soil + climate → crop label). The other datasets (FAO, ICRISAT, mandi prices, drought data) contain yield/production/price data without matching crop labels. Mixing them caused class overlap and dropped accuracy to ~24%. Training on the clean dataset alone gives **98.86% accuracy**.

---

## 4. District Soil Database

The district soil lookup is a pre-computed dataset of average soil values per Indian district, derived from government soil health card data.

### Database Statistics

| Metric | Value |
|--------|-------|
| Total districts covered | **738** |
| States and UTs covered | **32** |
| Total soil samples | **50,721,885** (50.7 million) |
| Minimum samples per district | 264 |
| Maximum samples per district | 420,472 |
| Districts with "very_high" confidence | 736 (99.7%) |
| Districts with "high" confidence | 2 (0.3%) |

### Data Confidence Levels

Confidence is derived from the number of soil samples for a district:

| Level | Sample Count | Badge Color |
|-------|-------------|-------------|
| `low` | < 100 | Amber / Yellow |
| `medium` | 100 – 999 | Green |
| `high` | 1,000 – 9,999 | Green |
| `very_high` | ≥ 10,000 | Green |

Since 99.7% of districts have 10,000+ samples, almost all auto-filled values are highly reliable.

### Soil Fields Provided Per District

| Field | Description |
|-------|-------------|
| `nitrogen` | Average nitrogen (kg/ha) |
| `phosphorus` | Average phosphorus (kg/ha) |
| `potassium` | Average potassium (kg/ha) |
| `ph` | Average soil pH |
| `total_soil_samples` | Number of samples used |
| `data_confidence` | Reliability label |

### IMD Rainfall Fallback

When live weather rainfall is zero (common in dry seasons), the system falls back to historical average annual rainfall from the IMD (India Meteorological Department) lookup:

- File: `imd_rainfall_lookup.csv`
- Threshold: rainfall < 0.1 mm triggers fallback
- `rainfall_source` field in response indicates `"live"` or `"imd_fallback"`

---

## 5. ML Model

### Algorithm

**XGBoost Classifier** (`XGBClassifier`) — gradient boosted decision trees with multi-class softmax probability output.

### Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `n_estimators` | 300 | Enough trees for stable convergence |
| `max_depth` | 6 | Balances complexity vs. overfitting |
| `learning_rate` | 0.1 | Standard conservative rate |
| `subsample` | 0.8 | Row sampling for regularization |
| `colsample_bytree` | 0.8 | Feature sampling per tree |
| `eval_metric` | mlogloss | Multi-class log loss |
| `random_state` | 42 | Reproducible results |

### Preprocessing

| Step | Method | Detail |
|------|--------|--------|
| Feature scaling | `StandardScaler` | Zero mean, unit variance — fitted on training set only |
| Label encoding | `LabelEncoder` | Maps 22 crop names to integers 0–21 |
| Train/test split | 80% / 20% | Seed = 42 for reproducibility |

### Saved Artifacts

All artifacts are stored in `crop_ai/models/`:

| File | Contents |
|------|---------|
| `model.pkl` | Trained XGBClassifier |
| `scaler.pkl` | Fitted StandardScaler |
| `encoder.pkl` | Fitted LabelEncoder |
| `feature_cols.pkl` | Ordered list of 7 feature names |
| `feature_importance.png` | Top-15 feature importance chart |

---

## 6. Feature Engineering

### Derived Features (added during training, not required at inference)

| Feature | Formula | Purpose |
|---------|---------|---------|
| `npk_sum` | N + P + K | Total nutrient load |
| `n_to_p` | N ÷ P | Nitrogen-to-phosphorus ratio |
| `p_to_k` | P ÷ K | Phosphorus-to-potassium ratio |
| `zone` | Based on rainfall | Agro-climatic zone label |

### Rainfall Zone Labels

| Zone | Rainfall | Typical crops |
|------|---------|--------------|
| `arid` | < 250 mm | Drought-resistant crops |
| `semi_arid` | 250 – 749 mm | Millets, cotton |
| `sub_humid` | 750 – 1,499 mm | Wheat, maize |
| `humid` | ≥ 1,500 mm | Rice, jute, coconut |

---

## 7. Model Accuracy & Performance

### Overall Results

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **98.86%** |
| Macro Avg Precision | 0.99 |
| Macro Avg Recall | 0.99 |
| Macro Avg F1-Score | 0.99 |
| Test set size | 440 samples (20% of 2,200) |
| Training time | ~5–10 seconds |

### Per-Crop Performance (selected)

| Crop | Precision | Recall | F1-Score |
|------|-----------|--------|----------|
| apple | 1.00 | 1.00 | 1.00 |
| banana | 1.00 | 1.00 | 1.00 |
| blackgram | 0.91 | 1.00 | 0.95 |
| chickpea | 1.00 | 1.00 | 1.00 |
| coconut | 1.00 | 1.00 | 1.00 |
| coffee | 1.00 | 1.00 | 1.00 |
| cotton | 0.94 | 1.00 | 0.97 |
| grapes | 1.00 | 1.00 | 1.00 |
| jute | 0.96 | 0.96 | 0.96 |
| maize | 1.00 | 0.95 | 0.98 |
| mango | 1.00 | 1.00 | 1.00 |
| rice | 0.95 | 0.95 | 0.95 |
| watermelon | 1.00 | 1.00 | 1.00 |
| wheat | 1.00 | 1.00 | 1.00 |

The model achieves near-perfect scores across all 22 crops. The slight drops in blackgram, cotton, jute, and rice are due to overlapping soil/climate profiles between similar crops.

### Why Such High Accuracy?

1. **Perfectly balanced dataset** — 100 samples per class, no bias
2. **Clean, well-curated data** — no missing values, no noise
3. **XGBoost's strength** — handles non-linear feature interactions well
4. **Distinct crop profiles** — most crops have clearly different NPK/climate requirements

---

## 8. Supported Crops (22)

| # | Crop | Typical Zone | Key Requirement |
|---|------|-------------|----------------|
| 1 | Apple | Sub-humid / Humid | Low temperature (< 20°C) |
| 2 | Banana | Humid | High humidity, high rainfall |
| 3 | Blackgram | Semi-arid | Moderate N, low rainfall |
| 4 | Chickpea | Semi-arid | Low N, low rainfall |
| 5 | Coconut | Humid | High humidity, coastal |
| 6 | Coffee | Humid | High rainfall, acidic soil |
| 7 | Cotton | Semi-arid | High K, moderate rainfall |
| 8 | Grapes | Arid / Semi-arid | Low rainfall, high temp |
| 9 | Jute | Humid | High N, very high rainfall |
| 10 | Kidney Beans | Sub-humid | Moderate NPK |
| 11 | Lentil | Semi-arid | Low N, low rainfall |
| 12 | Maize | Sub-humid | High N, moderate rainfall |
| 13 | Mango | Semi-arid / Sub-humid | High temp, moderate rainfall |
| 14 | Mothbeans | Arid | Very low rainfall |
| 15 | Mungbean | Semi-arid | Low N, low rainfall |
| 16 | Muskmelon | Arid / Semi-arid | Low rainfall, high temp |
| 17 | Orange | Sub-humid | Moderate NPK, mild temp |
| 18 | Papaya | Humid | High temp, high humidity |
| 19 | Pigeonpeas | Semi-arid | Low N, moderate rainfall |
| 20 | Pomegranate | Arid / Semi-arid | Very low rainfall |
| 21 | Rice | Humid | High N, very high rainfall |
| 22 | Watermelon | Arid / Semi-arid | Low rainfall, high temp |

---

## 9. Backend Services

### Crop AI Service (`crop_ai/api.py`) — Port 8000

The original ML inference service. Accepts 7 soil/climate parameters and returns ranked crop recommendations.

**Endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service health + model load status |
| POST | `/predict` | Top-3 crop recommendations |
| POST | `/predict/all` | All 22 crops ranked by confidence |

### District Service (`backend/main.py`) — Port 8001

New service added in the district-soil-crop-recommendation feature. Acts as the single backend origin for the web app.

**Endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service health |
| GET | `/states` | All 32 states (sorted) |
| GET | `/districts?state=` | Districts for a state (sorted) |
| GET | `/district-data/{code}` | Soil + optional live weather for a district |
| POST | `/predict` | Proxy to Crop AI Service |

**Services inside `backend/`:**

| Service | File | Responsibility |
|---------|------|---------------|
| Soil Service | `backend/services/soil_service.py` | Loads and queries `district_soil_lookup.csv` |
| Weather Service | `backend/services/weather_service.py` | OpenWeatherMap fetch + IMD fallback |
| Model Service | `backend/services/model_service.py` | Proxies predictions to port 8000 |

---

## 10. Web Application

Built with **Next.js 14 (App Router)** and **Tailwind CSS**. Mobile-first design.

### User Flow

```
1. Open app at localhost:3000
2. Select State from dropdown  →  districts load automatically
3. Select District             →  soil fields auto-fill from database
                                   + live weather fetched (if location allowed)
4. Review auto-filled values   →  edit any field if needed
                                   (auto-filled fields show green tint + "auto" badge)
5. See Data Confidence Badge   →  shows reliability of soil data
6. Click "Predict Best Crops"  →  top 3 crops shown with confidence bars
```

### Components

| Component | File | Purpose |
|-----------|------|---------|
| `DistrictSelector` | `components/DistrictSelector.tsx` | State/district dropdowns, geolocation |
| `DataConfidenceBadge` | `components/DataConfidenceBadge.tsx` | Shows soil data reliability |
| `SoilForm` | `components/SoilForm.tsx` | 7-field input form with auto-fill + validation |
| `WeatherCard` | `components/WeatherCard.tsx` | City search or GPS weather lookup |
| `CropResults` | `components/CropResults.tsx` | Top-3 results with animated confidence bars |

### Auto-fill Behaviour

When a district is selected:
- `nitrogen`, `phosphorus`, `potassium`, `ph` → filled from district soil database
- `temperature`, `humidity`, `rainfall` → filled from live OpenWeatherMap data (if geolocation allowed)
- All auto-filled fields show a **green background tint** and an **"auto" badge**
- Editing any field removes the tint and badge — the user's value is used instead
- All validation rules (range checks) apply equally to auto-filled and manually entered values

### Next.js API Routes (proxy layer)

| Route | Proxies to |
|-------|-----------|
| `GET /api/states` | `DISTRICT_SERVICE_URL/states` |
| `GET /api/districts` | `DISTRICT_SERVICE_URL/districts` |
| `GET /api/district-data/[code]` | `DISTRICT_SERVICE_URL/district-data/{code}` |
| `GET /api/weather` | OpenWeatherMap (direct, key stays server-side) |
| `POST /api/predict` | `DISTRICT_SERVICE_URL/predict` |

---

## 11. API Reference

### District Service — `GET /district-data/{district_code}`

Returns soil data for a district, optionally enriched with live weather.

**Path param:** `district_code` (integer)  
**Query params:** `lat` (float, optional), `lon` (float, optional)

**Response (soil only, no lat/lon):**
```json
{
  "nitrogen": 44.62,
  "phosphorus": 66.02,
  "potassium": 61.33,
  "ph": 7.01,
  "data_confidence": "very_high",
  "total_soil_samples": 65068
}
```

**Response (with lat/lon, live weather):**
```json
{
  "nitrogen": 44.62,
  "phosphorus": 66.02,
  "potassium": 61.33,
  "ph": 7.01,
  "data_confidence": "very_high",
  "total_soil_samples": 65068,
  "temperature": 28.5,
  "humidity": 72.0,
  "rainfall": 3.2,
  "rainfall_source": "live"
}
```

**Response (weather failed):**
```json
{
  "nitrogen": 44.62,
  "phosphorus": 66.02,
  "potassium": 61.33,
  "ph": 7.01,
  "data_confidence": "very_high",
  "total_soil_samples": 65068,
  "weather_error": "OpenWeatherMap returned HTTP 401"
}
```

### Crop AI Service — `POST /predict`

**Request:**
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

**Response:**
```json
{
  "top_crop": "rice",
  "recommendations": [
    { "rank": 1, "crop": "rice",   "confidence": 0.9712, "confidence_pct": "97.1%" },
    { "rank": 2, "crop": "maize",  "confidence": 0.0182, "confidence_pct": "1.8%"  },
    { "rank": 3, "crop": "jute",   "confidence": 0.0061, "confidence_pct": "0.6%"  }
  ]
}
```

**Input validation ranges:**

| Field | Min | Max | Unit |
|-------|-----|-----|------|
| nitrogen | 0 | 140 | kg/ha |
| phosphorus | 0 | 145 | kg/ha |
| potassium | 0 | 205 | kg/ha |
| temperature | 0 | 50 | °C |
| humidity | 0 | 100 | % |
| rainfall | 0 | 3,000 | mm |
| ph | 0 | 14 | — |

---

## 12. Running the Project

Open **3 separate terminals** from the project root (`farmBackend/`).

### Step 1 — Install dependencies (once)

```powershell
# Python dependencies
py -m pip install -r requirements.txt
py -m pip install -r backend/requirements.txt

# Node.js dependencies
cd khetai-web
npm install
cd ..
```

### Step 2 — Set up environment files

```powershell
# Copy backend env template
copy backend\.env.example backend\.env
# Edit backend\.env and add your OPENWEATHER_KEY
```

`khetai-web/.env.local` is already configured:
```
OPENWEATHER_KEY=<your_key>
CROP_AI_URL=http://localhost:8000
DISTRICT_SERVICE_URL=http://localhost:8001
```

### Step 3 — Start all three services

**Terminal 1 — Crop AI model service:**
```powershell
py -m uvicorn crop_ai.api:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 — District backend service:**
```powershell
py -m uvicorn backend.main:app --host 0.0.0.0 --port 8001 --reload
```

**Terminal 3 — Next.js web app:**
```powershell
cd khetai-web
npm run dev
```

**Open:** `http://localhost:3000`

### Quick Health Checks

```powershell
# Crop AI service
curl http://localhost:8000/health

# District service
curl http://localhost:8001/health

# States list
curl http://localhost:8001/states
```

### Train the Model (if needed)

```powershell
# Requires Kaggle API credentials in ~/.kaggle/kaggle.json
py main.py --train
```

---

## 13. Running Tests

### Backend Python Tests

```powershell
# All unit tests (50 tests)
py -m pytest tests/unit/ -v

# Specific service tests
py -m pytest tests/unit/test_soil_service.py -v      # 17 tests
py -m pytest tests/unit/test_weather_service.py -v   # 19 tests
py -m pytest tests/unit/test_model_service.py -v     # 14 tests

# Property-based tests (hypothesis)
py -m pytest tests/property/ -v

# All tests
py -m pytest tests/ -v
```

### Frontend JavaScript Tests

```powershell
cd khetai-web

# All tests (22 tests)
npx jest --run

# Specific component tests
npx jest --testPathPattern=DistrictSelector   # 4 tests
npx jest --testPathPattern=SoilForm           # 7 tests
npx jest --testPathPattern=DataConfidenceBadge # 8 tests (+ 3 label tests)
```

### Test Summary

| Suite | Tests | Coverage |
|-------|-------|---------|
| `test_soil_service.py` | 17 | State/district lookup, error paths |
| `test_weather_service.py` | 19 | Weather fetch, IMD fallback, error paths |
| `test_model_service.py` | 14 | Prediction proxy, error paths |
| `DistrictSelector.test.tsx` | 4 | Dropdown population, callbacks, error display |
| `SoilForm.test.tsx` | 7 | Auto-fill, visual distinction, validation |
| `DataConfidenceBadge.test.tsx` | 8+ | Styling, tooltip, labels |
| **Total** | **~70** | |

---

## 14. Project File Structure

```
farmBackend/
│
├── crop_ai/                          # ML package + Crop AI FastAPI service
│   ├── api.py                        # FastAPI app (port 8000)
│   ├── config.py                     # Paths, hyperparameters, constants
│   ├── train.py                      # XGBoost training pipeline
│   ├── inference.py                  # Artifact loading + prediction
│   ├── feature_engineering.py        # NPK ratios + rainfall zones
│   ├── data_cleaning.py              # Column normalization + imputation
│   ├── data_loader.py                # CSV loader helpers
│   ├── data_download.py              # Kaggle dataset downloader
│   ├── merge_pipeline.py             # Multi-source dataset merge
│   ├── data/
│   │   ├── raw/                      # Downloaded Kaggle CSVs
│   │   └── processed/Final_Dataset.csv
│   └── models/
│       ├── model.pkl                 # Trained XGBClassifier
│       ├── scaler.pkl                # Fitted StandardScaler
│       ├── encoder.pkl               # Fitted LabelEncoder
│       ├── feature_cols.pkl          # Feature column order
│       └── feature_importance.png   # Top-15 importance chart
│
├── backend/                          # District Service (port 8001)
│   ├── main.py                       # FastAPI app
│   ├── __init__.py
│   ├── .env.example                  # Environment variable template
│   ├── requirements.txt              # Pinned Python dependencies
│   ├── schemas/
│   │   └── models.py                 # Pydantic v2 schemas
│   └── services/
│       ├── soil_service.py           # district_soil_lookup.csv queries
│       ├── weather_service.py        # OpenWeatherMap + IMD fallback
│       └── model_service.py          # Proxy to Crop AI Service
│
├── khetai-web/                       # Next.js web app (port 3000)
│   ├── app/
│   │   ├── page.tsx                  # Main page
│   │   ├── layout.tsx
│   │   ├── globals.css
│   │   └── api/
│   │       ├── states/route.ts
│   │       ├── districts/route.ts
│   │       ├── district-data/[district_code]/route.ts
│   │       ├── weather/route.ts
│   │       └── predict/route.ts
│   ├── components/
│   │   ├── DistrictSelector.tsx      # State/district dropdowns
│   │   ├── DataConfidenceBadge.tsx   # Soil data reliability badge
│   │   ├── SoilForm.tsx              # 7-field form with auto-fill
│   │   ├── WeatherCard.tsx           # Weather lookup
│   │   └── CropResults.tsx           # Top-3 results display
│   ├── __tests__/
│   │   ├── DistrictSelector.test.tsx
│   │   ├── SoilForm.test.tsx
│   │   └── DataConfidenceBadge.test.tsx
│   ├── .env.local                    # API keys + service URLs
│   └── package.json
│
├── tests/                            # Python test suite
│   ├── unit/                         # Unit tests (50 tests)
│   ├── property/                     # Hypothesis property tests
│   └── integration/                  # End-to-end tests
│
├── district_soil_lookup.csv          # 738 districts, 50.7M samples
├── imd_rainfall_lookup.csv           # IMD historical rainfall fallback
├── main.py                           # CLI entry point (train/predict)
├── requirements.txt                  # Python dependencies
└── docs/
    ├── MODEL.md                      # Model + Web MVP docs
    ├── README.md                     # Full system docs
    └── KHETAI_DOCUMENTATION.md      # ← this file
```

---

## 15. Environment Variables

### `khetai-web/.env.local`

| Variable | Example | Description |
|----------|---------|-------------|
| `OPENWEATHER_KEY` | `d02b6f45...` | OpenWeatherMap API key |
| `CROP_AI_URL` | `http://localhost:8000` | Crop AI service URL |
| `DISTRICT_SERVICE_URL` | `http://localhost:8001` | District service URL |

### `backend/.env`

| Variable | Example | Description |
|----------|---------|-------------|
| `OPENWEATHER_KEY` | `d02b6f45...` | OpenWeatherMap API key |
| `CROP_AI_URL` | `http://localhost:8000` | Crop AI service URL |
| `SOIL_LOOKUP_PATH` | `district_soil_lookup.csv` | Path to soil CSV |
| `IMD_LOOKUP_PATH` | `imd_rainfall_lookup.csv` | Path to IMD rainfall CSV |

### Getting an OpenWeatherMap API Key

1. Go to [openweathermap.org](https://openweathermap.org/api)
2. Sign up for a free account
3. Go to **API Keys** in your profile
4. Copy the default key (or create a new one)
5. Free tier allows 1,000 calls/day — sufficient for development

---

*Documentation generated for KhetAI v1.0 — District Soil & Crop Recommendation Feature*
