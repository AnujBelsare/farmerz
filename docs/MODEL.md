# KhetAI — Model, Dataset & Web MVP Documentation

---

## 1. Dataset

### Primary Dataset: Smart Crop Recommendation
- **Source:** [karimipavan/smart-crop-recommendation](https://www.kaggle.com/datasets/karimipavan/smart-crop-recommendation) (Kaggle)
- **File:** `Crop_recommendation.csv`
- **Size:** 2,200 rows × 8 columns
- **License:** Public / Kaggle

### Features

| Column | Description | Unit | Range |
|--------|-------------|------|-------|
| `N` | Nitrogen content in soil | kg/ha | 0 – 140 |
| `P` | Phosphorus content in soil | kg/ha | 0 – 145 |
| `K` | Potassium content in soil | kg/ha | 0 – 205 |
| `temperature` | Average temperature | °C | 0 – 50 |
| `humidity` | Relative humidity | % | 0 – 100 |
| `ph` | Soil pH | — | 0 – 14 |
| `rainfall` | Annual rainfall | mm | 0 – 3000 |
| `label` | Target crop class | — | 22 classes |

### Target Classes (22 crops)

apple, banana, blackgram, chickpea, coconut, coffee, cotton, grapes, jute, kidneybeans, lentil, maize, mango, mothbeans, mungbean, muskmelon, orange, papaya, pigeonpeas, pomegranate, rice, watermelon

### Class Distribution
- Perfectly balanced: **100 samples per crop**
- No missing values
- No duplicates

### Why only this dataset?
Five Kaggle datasets were downloaded during the pipeline. Only `karimipavan/smart-crop-recommendation` has the correct structure (soil + climate → crop label). The other datasets (FAO, ICRISAT, mandi prices, drought data) contain yield/production/price data without matching crop recommendation labels. Mixing them caused class overlap and dropped accuracy to ~24%. Training on the clean dataset alone gives 98.86%.

---

## 2. Model

### Algorithm
**XGBoost Classifier** (`XGBClassifier`) — gradient boosted decision trees with multi-class softmax probability output.

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| `n_estimators` | 300 |
| `max_depth` | 6 |
| `learning_rate` | 0.1 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `eval_metric` | mlogloss |
| `random_state` | 42 |

### Preprocessing
- **Feature scaling:** `StandardScaler` (zero mean, unit variance) — fitted on training set only
- **Label encoding:** `LabelEncoder` — maps 22 crop names to integers 0–21

### Input Features (7)
After column renaming (N→nitrogen, P→phosphorus, K→potassium, label→crop):

```
nitrogen, phosphorus, potassium, temperature, humidity, rainfall, ph
```

### Saved Artifacts (`crop_ai/models/`)

| File | Contents |
|------|---------|
| `model.pkl` | Trained XGBClassifier |
| `scaler.pkl` | Fitted StandardScaler |
| `encoder.pkl` | Fitted LabelEncoder |
| `feature_cols.pkl` | Ordered list of 7 feature names |
| `feature_importance.png` | Top-15 feature importance chart |

---

## 3. Training

### Pipeline

```
Download (Kaggle API via kagglehub)
    ↓
Load CSV (auto-resolve directory → first CSV file)
    ↓
Rename columns (N→nitrogen, P→phosphorus, K→potassium, label→crop)
    ↓
Select 7 features + crop, drop NaN rows
    ↓
Train/Test split (80/20, seed=42)
    ↓
Fit StandardScaler on X_train
    ↓
Fit LabelEncoder on y_train
    ↓
Train XGBClassifier (300 trees, depth 6)
    ↓
Evaluate on X_test
    ↓
Save artifacts to crop_ai/models/
```

### Results

| Metric | Value |
|--------|-------|
| Test Accuracy | **98.86%** |
| Macro Avg Precision | 0.99 |
| Macro Avg Recall | 0.99 |
| Macro Avg F1 | 0.99 |
| Test set size | 440 samples |

### Per-class Performance (selected)

| Crop | Precision | Recall | F1 |
|------|-----------|--------|----|
| apple | 1.00 | 1.00 | 1.00 |
| banana | 1.00 | 1.00 | 1.00 |
| blackgram | 0.91 | 1.00 | 0.95 |
| chickpea | 1.00 | 1.00 | 1.00 |
| cotton | 0.94 | 1.00 | 0.97 |
| jute | 0.96 | 0.96 | 0.96 |
| maize | 1.00 | 0.95 | 0.98 |
| rice | 0.95 | 0.95 | 0.95 |
| watermelon | 1.00 | 1.00 | 1.00 |

### How to Train

```bash
# From project root
py main.py --train
```

Requires `~/.kaggle/kaggle.json` with valid Kaggle API credentials.

### How to Run the Model Server

```bash
py -m uvicorn crop_ai.api:app --reload --port 8000
```

Interactive API docs: `http://localhost:8000/docs`

---

## 4. Web MVP

### Overview
A mobile-first web application built with **Next.js 14 + Tailwind CSS** that lets farmers get crop recommendations by entering soil parameters and optionally fetching live weather data.

### Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Next.js 14 (App Router), React 18, Tailwind CSS |
| API Routes | Next.js API Routes (no separate backend) |
| ML Backend | FastAPI + XGBoost (Python) |
| Weather | OpenWeatherMap API (proxied server-side) |
| Styling | Tailwind CSS with custom green palette |

### Features

- **Weather lookup** — search by city name or auto-detect via GPS
- **Auto-fill** — temperature and humidity auto-populate from weather data
- **Soil form** — input 7 parameters with validation and range hints
- **Crop prediction** — top 3 crops with confidence scores and animated bars
- **No login required** — fully public MVP

### Project Structure

```
khetai-web/
├── app/
│   ├── page.tsx              # Main page (weather + form + results)
│   ├── layout.tsx            # Root layout
│   ├── globals.css           # Tailwind + custom styles
│   └── api/
│       ├── weather/route.ts  # Proxies OpenWeatherMap (keeps API key server-side)
│       └── predict/route.ts  # Proxies FastAPI /predict
├── components/
│   ├── WeatherCard.tsx       # City search + geolocation + weather display
│   ├── SoilForm.tsx          # 7-field soil input form with validation
│   └── CropResults.tsx       # Top-3 results with confidence bars
└── .env.local                # OPENWEATHER_KEY + CROP_AI_URL
```

### API Routes

#### `GET /api/weather`
Proxies OpenWeatherMap. API key stays server-side.

| Param | Type | Description |
|-------|------|-------------|
| `city` | string | City name |
| `lat` | number | Latitude (alternative to city) |
| `lon` | number | Longitude (alternative to city) |

**Response:**
```json
{
  "city": "Mumbai",
  "temp": 32,
  "humidity": 78,
  "description": "scattered clouds",
  "icon": "03d"
}
```

#### `POST /api/predict`
Validates input and proxies to FastAPI.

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

### Environment Variables

```env
# khetai-web/.env.local
OPENWEATHER_KEY=your_openweather_api_key
CROP_AI_URL=http://localhost:8000
```

### Running the Web MVP

```bash
# Terminal 1 — ML model server
cd C:\Users\think\Desktop\farmBackend
py -m uvicorn crop_ai.api:app --reload --port 8000

# Terminal 2 — Next.js web app
cd khetai-web
npm run dev
```

Open `http://localhost:3000`

### Color Palette

| Name | Hex | Usage |
|------|-----|-------|
| primary | `#2D6A4F` | Buttons, headers, confidence bars |
| secondary | `#52B788` | Gradients, accents |
| accent | `#B7E4C7` | Backgrounds |
| soil | `#8B5E3C` | Soil-related UI hints |
| sky | `#90E0EF` | Weather card backgrounds |
