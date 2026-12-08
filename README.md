<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/FastAPI-0.100+-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/XGBoost-2.0+-FF6600?style=for-the-badge&logo=xgboost&logoColor=white" alt="XGBoost"/>
  <img src="https://img.shields.io/badge/Prophet-Meta-0467DF?style=for-the-badge&logo=meta&logoColor=white" alt="Prophet"/>
</p>

<h1 align="center">📈 Deligo Demand Prediction Server</h1>

<p align="center">
  <strong>An AI-powered microservice that forecasts product demand using XGBoost and Meta Prophet, enabling sellers to make data-driven inventory decisions.</strong>
</p>

---

> **New:** the service now also exposes its forecasts over **MCP (Model Context Protocol)** at `/mcp`, so LLM agents (the Deligo chatbot, desktop AI assistants, the MCP Inspector) can ask about demand directly. REST and MCP share one forecasting core, and both are authenticated. See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the architecture, auth model, MCP tools and an end-to-end example.

---

## 🌟 Overview

The Demand Prediction Server is a standalone Python microservice that sits alongside the main Deligo Next.js application. It connects directly to the shared MongoDB database, ingests historical order data, and uses machine learning to forecast future product demand at a per-product, per-day granularity.

### Key Capabilities

| Capability | Description |
|-----------|-------------|
| **Per-Product Forecasting** | Generates N-day demand predictions for any individual product using XGBoost |
| **Stock Shortage Alerts** | Compares predicted demand against current inventory to flag shortfall risks |
| **Historical Analysis** | Returns up to 90 days of historical demand data alongside predictions for chart visualization |
| **In-Memory Caching** | Caches the full demand dataset in memory with a 5-minute TTL to avoid repeated MongoDB queries |
| **Parallel Processing** | The Next.js API layer fetches forecasts for multiple products concurrently via `Promise.all()` |

### How It Integrates with Deligo

```
┌─────────────────────────────┐
│    Seller Analytics Page    │    (Next.js Frontend)
│  /seller/analytics          │
└─────────────┬───────────────┘
              │ fetch()
              ▼
┌─────────────────────────────┐
│  /api/seller/demand         │    (Next.js API Route)
│  route.ts                   │    — Auth, seller ownership checks
└─────────────┬───────────────┘
              │ fetch()
              ▼
┌─────────────────────────────┐
│  Demand Prediction Server   │    (This microservice)
│  FastAPI on port 8004       │
│  ┌───────────────────────┐  │
│  │  XGBoost ML Model     │  │
│  │  In-Memory Cache      │  │
│  │  Feature Engineering  │  │
│  └───────────────────────┘  │
└─────────────┬───────────────┘
              │ PyMongo
              ▼
┌─────────────────────────────┐
│       MongoDB Atlas         │    (Shared database)
│  orders, products           │
└─────────────────────────────┘
```

---

## 🏗️ Architecture

### Dual-Model Training Strategy

The training pipeline (`train.py`) trains **two** models, each serving a different purpose:

| Model | Algorithm | Purpose | Granularity |
|-------|-----------|---------|-------------|
| **Prophet** (Baseline) | Meta Prophet | Captures global seasonality patterns (weekly, yearly) as a performance baseline | Aggregated across all products |
| **XGBoost** (Production) | XGBoost Regressor | Per-product demand regression using engineered features — this is what the API serves | Per-product, per-day |

### Why XGBoost Over Prophet for Production?

- **Scalability**: Prophet requires training a separate model per product (N models for N products). XGBoost trains a single model across all products using product-agnostic features.
- **Speed**: XGBoost inference takes ~1ms per prediction. Prophet requires MCMC sampling.
- **Feature Flexibility**: XGBoost can incorporate lag features, rolling statistics, and calendar features in a tabular format.

---

## 🔬 ML Pipeline

### 1. Data Pipeline (`core/data.py`)

```
MongoDB (orders collection)
        │
        ▼
  Extract order items
  (date, product_id, quantity)
        │
        ▼
  Aggregate: GROUP BY (product_id, date) → SUM(quantity)
        │
        ▼
  Reindex to continuous date range
  (fill missing dates with 0 demand)
        │
        ▼
  Output: DataFrame [product_id, date, quantity]
  ~80,000+ rows (110 products × 730 days)
```

**Key Design Decisions:**
- Orders with `status = "cancelled"` are excluded
- Missing dates are filled with `quantity = 0` to represent zero-demand days (critical for time-series features)
- The date range spans from the earliest order to the latest, ensuring full coverage

### 2. Feature Engineering (`core/features.py`)

The following features are computed **per-product** from the raw daily demand:

| Feature | Type | Description |
|---------|------|-------------|
| `day_of_week` | Calendar | 0 (Monday) to 6 (Sunday) |
| `day_of_month` | Calendar | 1 to 31 |
| `month` | Calendar | 1 to 12 |
| `is_weekend` | Calendar | Binary flag for Saturday/Sunday |
| `lag_1` | Time-Series Lag | Demand from 1 day ago |
| `lag_7` | Time-Series Lag | Demand from 7 days ago (weekly cycle) |
| `lag_14` | Time-Series Lag | Demand from 14 days ago (bi-weekly) |
| `lag_30` | Time-Series Lag | Demand from 30 days ago (monthly) |
| `rolling_mean_7` | Rolling Statistic | 7-day rolling average (computed on `lag_1` to prevent data leakage) |
| `rolling_mean_30` | Rolling Statistic | 30-day rolling average |
| `rolling_std_7` | Rolling Statistic | 7-day rolling standard deviation (captures demand volatility) |

**Data Leakage Prevention**: All rolling statistics are computed on `lag_1` (yesterday's demand), not on the current day's demand. This ensures the model never sees future information during training.

### 3. Model Training (`train.py`)

```
Featured DataFrame (80,000+ rows)
        │
        ├── Train Set: All data before (max_date - 30 days)
        └── Test Set:  Last 30 days
                │
                ▼
        XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8
        )
                │
                ▼
        Evaluate: MAPE, RMSE, MAE
                │
                ▼
        Save: models/xgboost_demand.json
```

### 4. Inference (Iterative Multi-Step Forecasting)

For N-day forecasts, the server uses **autoregressive prediction**:

```
Day 1: Use real historical data → Predict demand for tomorrow
Day 2: Append Day 1 prediction to history → Predict Day 2
Day 3: Append Day 2 prediction to history → Predict Day 3
  ...
Day N: Append Day N-1 prediction → Predict Day N
```

This approach ensures that lag features (like `lag_1`) incorporate previously predicted values, making multi-day forecasts realistic rather than naively repeating Day 1's prediction.

---

## 📡 API Reference

### Base URL: `http://localhost:8004`

### `GET /api/forecast/{product_id}`

Generate a demand forecast for a specific product.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `product_id` | Path (string) | Required | MongoDB ObjectId of the product |
| `days` | Query (int) | `7` | Number of days to forecast (1–30) |

**Response:**

```json
{
  "product_id": "6921b30e08f9798abdeb71c2",
  "forecast_days": 7,
  "history": [
    { "date": "2026-05-20", "historical_demand": 5 },
    { "date": "2026-05-21", "historical_demand": 3 },
    { "date": "2026-05-22", "historical_demand": 8 }
  ],
  "forecasts": [
    { "date": "2026-05-24", "predicted_demand": 6.42 },
    { "date": "2026-05-25", "predicted_demand": 4.18 },
    { "date": "2026-05-26", "predicted_demand": 7.91 }
  ],
  "total_predicted_demand": 18.51
}
```

| Status | Meaning |
|--------|---------|
| `200` | Success |
| `404` | No historical data found for this product |
| `503` | Model not loaded (run `train.py` first) |

---

### `GET /api/stock-alerts`

Find products where predicted demand exceeds current stock.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `days` | Query (int) | `7` | Forecast horizon for demand calculation |
| `seller_id` | Query (string) | `null` | Filter to a specific seller's products |

**Response:**

```json
{
  "alerts": [
    {
      "product_id": "694fa4e9e5bca7750c93a707",
      "name": "Ceramic Coffee Mug Set #62",
      "current_stock": 1,
      "predicted_demand_7d": 42.5,
      "shortfall": 41.5
    }
  ]
}
```

> **Note:** When `seller_id` is omitted, the endpoint samples 5 random products for performance reasons. When a `seller_id` is provided, all of that seller's products are evaluated.

---

### Authentication

When `DEMAND_SERVICE_KEY` is set, every `/api/*` call must send `X-Service-Key: <key>` (Deligo's `/api/seller/demand` route does this).

### `GET /api/model-info`

Model type, features, training date, metrics and the data range.

### `POST /mcp` (MCP, Streamable HTTP)

MCP endpoint with tools `forecast_product_demand`, `get_stock_alerts`, `top_demand_products`, `suggest_restock`, `compare_demand`; resources `demand://model/info`, `demand://products/{id}/history`; prompt `weekly_inventory_review`. Requires `Authorization: Bearer <jwt>` minted by Deligo's `GET /api/demand/mcp-token` (or `python auth.py --seller-id <id>` in development). Details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### `GET /docs`

FastAPI auto-generated interactive Swagger documentation.

---

## 🚀 Setup & Installation

### Prerequisites

- **Python** 3.10 or higher
- **MongoDB** with existing Deligo order data
- The main Deligo `.env.local` file (for `MONGODB_URI`)

### Quick Start

```bash
# 1. Navigate to the demand server directory

# 2. Create a Python virtual environment
python3 -m venv venv

# 3. Activate the virtual environment
source venv/bin/activate    # Linux/macOS
# venv\Scripts\activate     # Windows

# 4. Install dependencies (requirements-train.txt adds Prophet for the training baseline;
#    use requirements.txt alone to serve, or to train with --skip-prophet)
pip install -r requirements-train.txt

# 5. Train the ML model (first time only, or after new data)
python train.py

# 6. Start the server
python main.py
```

The server will start on `http://localhost:8004`.

### Docker

```bash
docker build -t deligo-demand .
docker run --env-file .env -p 8004:8004 -v demand_models:/app/models deligo-demand
docker run --rm --env-file .env -v demand_models:/app/models deligo-demand python train.py --skip-prophet
```

The image only has the serving dependencies, so train inside it with `--skip-prophet`.
The production stack (Caddy, all services, weekly retraining) is in the deligo repo under `deploy/`.

### Automated Start (via npm)

If you're running the full Deligo stack, the demand server is included in the unified startup:

```bash
# From the project root — starts ALL servers including demand
npm run dev

# Or start just the demand server
npm run dev:demand
```

---

## 🎓 Training the Model

### When to Retrain

You should retrain the model when:
- Significant new order data has been added (e.g., 500+ new orders)
- Product catalog has changed substantially
- Seasonal patterns have shifted

### Running Training

```bash
source venv/bin/activate
python train.py
```

### Expected Output

```
Starting ML Training Pipeline...
Connecting to MongoDB...
Fetching orders...
Loaded 9285 raw order line items.
Date range: 2024-05-23 to 2026-05-23
Data pipeline complete. Generated 80410 daily product records.

Training Prophet baseline on global aggregated demand...
--- Prophet Global Baseline Evaluation ---
MAPE: 0.4361
RMSE: 30.8323
MAE:  27.0532

Training XGBoost per-product model...
--- XGBoost Regressor Evaluation ---
RMSE: 1.4776
MAE:  0.6025

Model saved to demand-server/models/xgboost_demand.json
Pipeline finished successfully.
```

### Understanding the Metrics

| Metric | What It Measures | Our Score | Interpretation |
|--------|-----------------|-----------|----------------|
| **RMSE** | Root Mean Squared Error | 1.48 | On average, predictions are off by ~1.5 units |
| **MAE** | Mean Absolute Error | 0.60 | Median prediction error is less than 1 unit |
| **MAPE** | Mean Absolute % Error | High* | *Inflated because many products have 0 actual demand — dividing by 0 skews the metric |

---

## ⚙️ Configuration

All settings are environment variables (or `.env` here, or Deligo's `../.env.local`). See [`.env.example`](.env.example).

| Variable | Default | Description |
|----------|---------|-------------|
| `MONGODB_URI` | required | Shared Deligo MongoDB |
| `DEMAND_HOST` / `DEMAND_PORT` | `127.0.0.1` / `8004` | Bind address |
| `DEMAND_ALLOWED_ORIGINS` | `http://localhost:3000` | CORS origins |
| `DEMAND_SERVICE_KEY` | unset | Required `X-Service-Key` for `/api/*` |
| `DEMAND_JWT_SECRET` | unset | Verifies MCP tokens; `/mcp` is disabled without it |
| `DEMAND_ALLOW_INSECURE_MCP` | `0` | Local dev only: `/mcp` without tokens, caller is admin |
| `DEMAND_FORECAST_ANCHOR` | `data` | `data` = forecast from the day after the last order; `today` = from today |
| `DEMAND_CACHE_TTL` | `300` | Seconds between demand cache reloads |

---

## ⚡ Performance

### Caching Strategy

The server implements a **warm cache** architecture:

1. **On Startup**: The full demand dataset (~80K rows) is loaded from MongoDB into a Pandas DataFrame
2. **On Request**: Product history is filtered from the in-memory DataFrame (microseconds vs. ~2s for MongoDB query)
3. **Every 5 Minutes**: The cache is refreshed to pick up new orders

### Benchmarks

| Operation | Time |
|-----------|------|
| Single product forecast (7 days) | ~50ms |
| Single product forecast (14 days) | ~100ms |
| Stock alerts (all seller products, ~110) | ~10s |
| All-forecasts (top 20 products, parallel) | ~3-8s |

---

## 📂 File Structure

```
main.py              FastAPI app: REST router + MCP mounted at /mcp
auth.py              X-Service-Key check, JWT verification, dev token CLI
api/rest.py          /api/forecast, /api/stock-alerts, /api/model-info
api/mcp_server.py    MCP tools/resources/prompt (also: python -m api.mcp_server for stdio)
core/                config, data + cache, features, model, products, access rules, forecast logic
train.py             training pipeline (writes models/xgboost_demand.json + model_info.json)
tests/               pytest suite on synthetic data (no MongoDB needed)
docs/ARCHITECTURE.md how it all fits together
```

---

## 🐛 Troubleshooting

### Common Issues

| Issue | Cause | Solution |
|-------|-------|----------|
| `503: Model not trained/loaded` | No trained model exists at `models/xgboost_demand.json` | Run `python train.py` |
| `Address already in use` (port 8004) | Previous instance still running | Run `fuser -k 8004/tcp` then restart |
| `401: Missing or invalid X-Service-Key` | `DEMAND_SERVICE_KEY` differs between Deligo and this service | Use the same value in both |
| `/mcp` returns 503 | `DEMAND_JWT_SECRET` not set | Set it (same value in Deligo) |
| `404: No historical data found` | Product has no orders in the database | Ensure the product has at least one delivered/completed order |
| `TypeError: Invalid value for dtype 'int64'` | Float predictions being assigned to int column | Fixed — `quantity` column is now cast to `float64` before forecasting |
| Slow response times | Cache expired or first request after startup | Wait for cache warm-up (~5s on first request) |

### Health Check

```bash
# Verify the server is running
curl http://localhost:8004/health

# Test a forecast
curl -H "X-Service-Key: $DEMAND_SERVICE_KEY" http://localhost:8004/api/forecast/<product_id>?days=3

# Check stock alerts for a seller
curl -H "X-Service-Key: $DEMAND_SERVICE_KEY" "http://localhost:8004/api/stock-alerts?days=7&seller_id=<seller_profile_id>"
```

---

<p align="center">
  Built with ❤️ as part of the <a href="../README.md">Deligo E-Commerce Platform</a>
</p>
