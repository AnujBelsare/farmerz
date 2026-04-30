# KhetAI — Full Documentation

> AI-powered crop recommendation system for Indian farmers.  
> Stack: React Native (Expo) · Node.js/Express · FastAPI · XGBoost · MongoDB

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [ML Model (crop_ai)](#3-ml-model-crop_ai)
   - 3.1 [Architecture](#31-architecture)
   - 3.2 [Data Pipeline](#32-data-pipeline)
   - 3.3 [Feature Engineering](#33-feature-engineering)
   - 3.4 [Training](#34-training)
   - 3.5 [Inference](#35-inference)
   - 3.6 [FastAPI Service](#36-fastapi-service)
   - 3.7 [Running the Model Server](#37-running-the-model-server)
4. [Node.js Backend (khetai/backend)](#4-nodejs-backend-khetaibackend)
   - 4.1 [Architecture](#41-architecture)
   - 4.2 [Environment Variables](#42-environment-variables)
   - 4.3 [Auth API](#43-auth-api)
   - 4.4 [Crop API](#44-crop-api)
   - 4.5 [Weather API](#45-weather-api)
   - 4.6 [News API](#46-news-api)
   - 4.7 [Security](#47-security)
   - 4.8 [Running the Backend](#48-running-the-backend)
5. [Mobile App (khetai/)](#5-mobile-app-khetai)
6. [End-to-End Request Flow](#6-end-to-end-request-flow)
7. [Error Reference](#7-error-reference)

---

## 1. Project Overview

KhetAI helps farmers decide which crop to grow by analysing soil nutrients, climate data, and historical agricultural records. A farmer enters 7 soil/climate parameters and receives ranked crop recommendations with confidence scores.

```
Farmer → React Native App → Node.js Backend → FastAPI (XGBoost) → Recommendations
                                           ↘ OpenWeather API
                                           ↘ GNews API
                                           ↘ MongoDB (history)
```

---

## 2. Repository Structure

```
/
├── crop_ai/                  # Python ML package + FastAPI service
│   ├── api.py                # FastAPI app (entry point)
│   ├── config.py             # Paths, hyperparameters, constants
│   ├── data_download.py      # Kaggle dataset downloader
│   ├── data_cleaning.py      # Column normalisation + imputation
│   ├── merge_pipeline.py     # Multi-source dataset merge
│   ├── feature_engineering.py# NPK ratios + rainfall zone labels
│   ├── train.py              # XGBoost training + artifact saving
│   ├── inference.py          # Artifact loading + prediction
│   ├── data_loader.py        # CSV/Parquet loader helpers
│   ├── data/
│   │   ├── raw/              # Downloaded Kaggle CSVs
│   │   └── processed/        # Final_Dataset.csv
│   └── models/               # Saved .pkl artifacts
│       ├── model.pkl
│       ├── scaler.pkl
│       ├── encoder.pkl
│       ├── feature_cols.pkl
│       └── feature_importance.png
│
├── khetai/
│   ├── backend/              # Node.js + Express + TypeScript
│   │   ├── src/
│   │   │   ├── index.ts
│   │   │   ├── config/       # DB connection
│   │   │   ├── controllers/  # Business logic
│   │   │   ├── middleware/   # auth, errorHandler
│   │   │   ├── models/       # Mongoose schemas
│   │   │   └── routes/       # Express routers
│   │   ├── .env.example
│   │   └── package.json
│   │
│   └── (app source)          # Expo React Native app
│
├── main.py                   # CLI entry point (train / serve)
├── requirements.txt
└── docs/
    └── README.md             # ← you are here
```

---

## 3. ML Model (crop_ai)

### 3.1 Architecture

The model is an **XGBoost multi-class classifier** that predicts the best crop from 22 possible classes (rice, wheat, maize, cotton, etc.).

| Component | Detail |
|-----------|--------|
| Algorithm | XGBClassifier (multi:softprob) |
| Features | 13 numeric features (see §3.3) |
| Target | Crop label (22 classes) |
| Preprocessing | StandardScaler |
| Label encoding | sklearn LabelEncoder |
| Eval metric | mlogloss |
| Train/test split | 80 / 20 (seed = 42) |

### 3.2 Data Pipeline

Five Kaggle datasets are downloaded and merged into a single `Final_Dataset.csv`:

| Dataset | Content |
|---------|---------|
| `karimipavan/smart-crop-recommendation` | Core NPK + climate + crop labels |
| `ankanhore545/district-wise-major-crops-production-in-india` | District-level yield data |
| `sujaldhanwani/fao-crop-dataset` | FAO global crop statistics |
| `arjunyadav99/indian-agricultural-mandi-prices-20232025` | Market price data |
| `kevinmathewsgeorge/india-drought-analysis-data-2000-2023` | Drought / rainfall history |

**Pipeline steps:**

```
Download (Kaggle API)
    ↓
DataCleaner.clean()       — normalise columns, impute missing values
    ↓
MergePipeline.merge()     — outer join on district/state, concat smart-crop
    ↓
FeatureEngineer.engineer()— add derived features
    ↓
Trainer.train()           — fit model, save artifacts
```

### 3.3 Feature Engineering

**Input features used at inference time (7):**

| Feature | Unit | Range |
|---------|------|-------|
| `nitrogen` | kg/ha | 0 – 140 |
| `phosphorus` | kg/ha | 0 – 145 |
| `potassium` | kg/ha | 0 – 205 |
| `temperature` | °C | 0 – 50 |
| `humidity` | % | 0 – 100 |
| `rainfall` | mm/year | 0 – 3000 |
| `ph` | — | 0 – 14 |

**Derived features added during training (6 extra):**

| Feature | Formula |
|---------|---------|
| `npk_sum` | N + P + K |
| `n_to_p` | N / P (NaN when P = 0) |
| `p_to_k` | P / K (NaN when K = 0) |
| `irrigation_ratio` | from ICRISAT merge |
| `yield_rice` | from ICRISAT merge |
| `yield_wheat` | from ICRISAT merge |

**Rainfall zone labels** (used as a categorical feature during training):

| Zone | Rainfall |
|------|---------|
| `arid` | < 250 mm |
| `semi_arid` | 250 – 750 mm |
| `sub_humid` | 750 – 1500 mm |
| `humid` | ≥ 1500 mm |

### 3.4 Training

Run training from the project root:

```bash
# Install dependencies
pip install -r requirements.txt

# Download datasets (requires Kaggle API credentials in ~/.kaggle/kaggle.json)
python main.py download

# Train the model
python main.py train
```

Artifacts are saved to `crop_ai/models/`:
- `model.pkl` — trained XGBClassifier
- `scaler.pkl` — fitted StandardScaler
- `encoder.pkl` — fitted LabelEncoder
- `feature_cols.pkl` — ordered list of feature column names
- `feature_importance.png` — top-15 feature importance chart

Training logs accuracy and a full per-class classification report. A warning is emitted if accuracy drops below 0.70.

### 3.5 Inference

The `InferenceEngine` class handles lazy artifact loading and prediction:

```python
from crop_ai.inference import InferenceEngine

engine = InferenceEngine()
results = engine.predict({
    "nitrogen": 90,
    "phosphorus": 42,
    "potassium": 43,
    "temperature": 20.87,
    "humidity": 82.0,
    "rainfall": 202.93,
    "ph": 6.5,
})
# [{"crop": "rice", "confidence": 0.87}, {"crop": "maize", "confidence": 0.08}, ...]
```

Returns top-3 crops sorted by confidence descending. Missing extended features (e.g. `irrigation_ratio`) default to `0.0`.

### 3.6 FastAPI Service

Base URL: `http://localhost:8000`

Interactive docs: `http://localhost:8000/docs`

#### `GET /health`

Returns API health and model load status.

**Response 200:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "version": "1.0.0"
}
```

---

#### `POST /predict`

Returns the **top 3** crop recommendations.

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

**Response 200:**
```json
{
  "top_crop": "rice",
  "recommendations": [
    { "rank": 1, "crop": "rice",   "confidence": 0.8712, "confidence_pct": "87.1%" },
    { "rank": 2, "crop": "maize",  "confidence": 0.0821, "confidence_pct": "8.2%"  },
    { "rank": 3, "crop": "cotton", "confidence": 0.0312, "confidence_pct": "3.1%"  }
  ]
}
```

**Error responses:**

| Status | Reason |
|--------|--------|
| 422 | Validation error — field out of range |
| 503 | Model artifacts not found (run training first) |
| 500 | Internal server error |

---

#### `POST /predict/all`

Returns all crops ranked by confidence — useful for displaying a full probability distribution.

**Request body:** same as `/predict`

**Response 200:**
```json
{
  "input_summary": { "nitrogen": 90.0, "ph": 6.5, "..." : "..." },
  "crops": [
    { "rank": 1, "crop": "rice",   "confidence": 0.8712, "confidence_pct": "87.1%" },
    { "rank": 2, "crop": "maize",  "confidence": 0.0821, "confidence_pct": "8.2%"  },
    ...
  ]
}
```

### 3.7 Running the Model Server

```bash
# Development
uvicorn crop_ai.api:app --reload --port 8000

# Production
uvicorn crop_ai.api:app --host 0.0.0.0 --port 8000 --workers 2
```

The model artifacts are loaded once at startup via the FastAPI lifespan hook. If artifacts are missing, the server starts anyway and loads them lazily on the first request.

---

## 4. Node.js Backend (khetai/backend)

### 4.1 Architecture

```
Express App (TypeScript)
├── Helmet + CORS + Morgan
├── express-rate-limit (per-route)
├── express-validator (input validation)
├── JWT middleware (requireAuth)
│
├── /api/auth     → authController    → MongoDB (User)
├── /api/crop     → cropController    → FastAPI /predict + MongoDB (Prediction)
├── /api/weather  → weatherController → OpenWeather API (10-min cache)
├── /api/news     → newsController    → GNews API (30-min cache)
└── /api/health   → inline handler
```

**Tech stack:**

| Package | Purpose |
|---------|---------|
| Express 5 | HTTP framework |
| Mongoose 8 | MongoDB ODM |
| bcryptjs (12 rounds) | Password hashing |
| jsonwebtoken | Access (15 min) + Refresh (7 days) tokens |
| axios | Proxy requests to FastAPI |
| node-cache | In-memory TTL cache for weather/news |
| helmet | Security headers |
| express-rate-limit | Brute-force protection |
| express-validator | Request body validation |

### 4.2 Environment Variables

Copy `.env.example` to `.env` and fill in your values:

```env
PORT=3001
MONGODB_URI=mongodb+srv://<user>:<pass>@cluster.mongodb.net/khetai
JWT_SECRET=super_secret_key_min_32_chars_here
JWT_REFRESH_SECRET=another_secret_key_min_32_chars_here
CROP_AI_URL=http://localhost:8000
OPENWEATHER_KEY=your_openweather_key
GNEWS_KEY=your_gnews_key
NODE_ENV=development
```

| Variable | Required | Description |
|----------|----------|-------------|
| `PORT` | No | Server port (default 3001) |
| `MONGODB_URI` | Yes | MongoDB connection string |
| `JWT_SECRET` | Yes | Access token signing secret (≥ 32 chars) |
| `JWT_REFRESH_SECRET` | Yes | Refresh token signing secret (≥ 32 chars) |
| `CROP_AI_URL` | Yes | Base URL of the FastAPI model server |
| `OPENWEATHER_KEY` | Yes | OpenWeatherMap API key |
| `GNEWS_KEY` | Yes | GNews API key |
| `NODE_ENV` | No | `development` or `production` |

### 4.3 Auth API

Base path: `/api/auth`  
Rate limit: 10 requests / 15 min per IP

---

#### `POST /api/auth/register`

Create a new user account.

**Request:**
```json
{
  "name": "Ramesh Kumar",
  "email": "ramesh@example.com",
  "phone": "9876543210",
  "password": "secret123"
}
```

Either `email` or `phone` is required (or both). Password must be ≥ 8 characters and contain at least one digit.

**Response 201:**
```json
{
  "user": { "_id": "...", "name": "Ramesh Kumar", "email": "ramesh@example.com" },
  "accessToken": "<jwt>",
  "refreshToken": "<jwt>"
}
```

---

#### `POST /api/auth/login`

**Request:**
```json
{
  "identifier": "ramesh@example.com",
  "password": "secret123"
}
```

`identifier` can be email or phone number.

**Response 200:** same shape as register.

---

#### `POST /api/auth/refresh`

Exchange a valid refresh token for a new access token.

**Request:**
```json
{ "refreshToken": "<jwt>" }
```

**Response 200:**
```json
{ "accessToken": "<new_jwt>" }
```

---

#### `POST /api/auth/logout`  🔒

Invalidates the current refresh token.

**Headers:** `Authorization: Bearer <accessToken>`

**Response 200:**
```json
{ "message": "Logged out" }
```

---

#### `GET /api/auth/me`  🔒

Returns the authenticated user's profile.

**Response 200:**
```json
{
  "_id": "...",
  "name": "Ramesh Kumar",
  "email": "ramesh@example.com",
  "phone": "9876543210",
  "createdAt": "2025-01-01T00:00:00.000Z"
}
```

🔒 = requires `Authorization: Bearer <accessToken>` header

---

### 4.4 Crop API

Base path: `/api/crop`  
All routes require authentication.  
Predict rate limit: 30 requests / 60 sec per IP.

---

#### `POST /api/crop/predict`  🔒

Proxies the request to FastAPI, saves the result to MongoDB, and returns recommendations.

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

**Validation ranges:**

| Field | Min | Max |
|-------|-----|-----|
| nitrogen | 0 | 140 |
| phosphorus | 0 | 145 |
| potassium | 0 | 205 |
| temperature | 0 | 50 |
| humidity | 0 | 100 |
| rainfall | 0 | 3000 |
| ph | 0 | 14 |

**Response 200:**
```json
{
  "top_crop": "rice",
  "recommendations": [
    { "rank": 1, "crop": "rice",  "confidence": 0.87, "confidence_pct": "87.1%" },
    { "rank": 2, "crop": "maize", "confidence": 0.08, "confidence_pct": "8.2%"  },
    { "rank": 3, "crop": "cotton","confidence": 0.03, "confidence_pct": "3.1%"  }
  ]
}
```

---

#### `GET /api/crop/history`  🔒

Returns paginated prediction history for the authenticated user.

**Query params:**

| Param | Default | Description |
|-------|---------|-------------|
| `page` | 1 | Page number |
| `limit` | 10 | Results per page |

**Response 200:**
```json
{
  "predictions": [ { "..." : "..." } ],
  "total": 42,
  "page": 1,
  "pages": 5
}
```

---

#### `DELETE /api/crop/history/:id`  🔒

Delete a specific prediction record by its MongoDB `_id`.

**Response 200:**
```json
{ "message": "Deleted" }
```

---

### 4.5 Weather API

Base path: `/api/weather`  
All routes require authentication.  
Responses are cached for **10 minutes** per location.

---

#### `GET /api/weather/current`  🔒

**Query params:** `lat` (required), `lon` (required)

**Response 200:** OpenWeatherMap current weather object (temperature, humidity, wind, description, icon).

---

#### `GET /api/weather/forecast`  🔒

**Query params:** `lat` (required), `lon` (required)

**Response 200:** 5-day / 3-hour forecast list from OpenWeatherMap.

---

### 4.6 News API

Base path: `/api/news`  
Requires authentication.  
Responses are cached for **30 minutes**.

---

#### `GET /api/news/agri`  🔒

Returns latest Indian agriculture news from GNews.

**Response 200:**
```json
{
  "articles": [
    {
      "title": "...",
      "description": "...",
      "url": "...",
      "image": "...",
      "publishedAt": "..."
    }
  ]
}
```

---

### 4.7 Security

| Measure | Detail |
|---------|--------|
| Helmet | Sets 11 security-related HTTP headers |
| CORS | Wildcard in dev; `ALLOWED_ORIGIN` env var in production |
| bcrypt | 12 salt rounds for password hashing |
| JWT access token | 15-minute expiry |
| JWT refresh token | 7-day expiry, stored in DB, invalidated on logout |
| Rate limiting | Auth: 10 req/15 min · Predict: 30 req/min |
| Input validation | express-validator on all POST bodies |
| Error handler | Centralised — never leaks stack traces in production |

### 4.8 Running the Backend

```bash
cd khetai/backend

# Install dependencies
npm install

# Set up environment
cp .env.example .env
# Edit .env with your secrets

# Development (hot reload)
npm run dev

# Production build
npm run build
npm start
```

The server connects to MongoDB on startup and exits with code 1 if the connection fails.

---

## 5. Mobile App (khetai/)

```bash
cd khetai
npm install
npx expo start
```

Scan the QR code with Expo Go (iOS/Android) or press `w` for web.

Set the backend URL in `khetai/.env`:
```env
EXPO_PUBLIC_API_URL=http://<your-local-ip>:3001
```

---

## 6. End-to-End Request Flow

```
1. User opens app → auth guard checks Zustand store for accessToken
2. If no token → redirect to Welcome/Login screen
3. Login → POST /api/auth/login → receive accessToken + refreshToken
4. Axios interceptor attaches Bearer token to every request
5. On 401 → interceptor calls POST /api/auth/refresh → retries original request
6. Predict screen → POST /api/crop/predict
   a. Backend validates input with express-validator
   b. Backend proxies to FastAPI POST /predict
   c. FastAPI runs XGBoost inference → returns top-3 crops
   d. Backend saves result to MongoDB Prediction collection
   e. Response returned to app → CropResultCard renders animated confidence bars
7. Home screen → GET /api/weather/current (cached 10 min)
8. News tab → GET /api/news/agri (cached 30 min)
```

---

## 7. Error Reference

### FastAPI errors

| Code | Meaning |
|------|---------|
| 422 | Input field out of valid range |
| 503 | Model artifacts missing — run `python main.py train` |
| 500 | Unexpected inference error |

### Node.js backend errors

| Code | Meaning |
|------|---------|
| 400 | Validation failed (check `errors` array in response) |
| 401 | Missing or expired access token |
| 403 | Forbidden (e.g. deleting another user's record) |
| 404 | Resource not found |
| 429 | Rate limit exceeded |
| 503 | FastAPI model server unreachable |
| 500 | Internal server error |

All error responses follow this shape:
```json
{
  "detail": "Human-readable message",
  "code": "ERROR_CODE"
}
```
