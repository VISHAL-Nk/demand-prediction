# Deligo Demand Prediction: MCP redesign

This document covers what changed, how the service is put together now, how a forecast is made, and one request traced end to end.

## 1. What changed

| Area | Before | After |
| --- | --- | --- |
| Interfaces | REST only (`/api/forecast`, `/api/stock-alerts`) | REST (same paths, same JSON) **plus an MCP server at `/mcp`** with 5 tools, 2 resources and 1 prompt. Also runs over stdio for local MCP clients. |
| Code layout | Logic inside FastAPI handlers in `main.py` | `core/` holds plain functions shared by REST, MCP, training and tests. `api/` holds the two front doors. |
| Forecast speed | Rebuilt features over the product's whole history on every forecast day | Computes the next day's features from the last 30 values. The output is identical, which a test checks against the old algorithm. |
| Auth | None. CORS `*`, bound to `0.0.0.0` | REST needs `X-Service-Key`. MCP needs a Deligo-signed JWT, and sellers only see their own products. Binds to `127.0.0.1` by default, and CORS is limited to the Deligo origin. |
| Errors | `except: pass` in stock alerts | Errors are logged and returned (`errors`, `products_without_history`). MCP tools return clear messages. |
| Model metadata | None | `train.py` writes `models/model_info.json` (trained at, data range, RMSE/MAE). It is served at `/api/model-info` and `demand://model/info`. |
| Data freshness | Silent | Every forecast returns `forecast_start` and `data_last_date`. `DEMAND_FORECAST_ANCHOR=today` forecasts from today instead. |
| Mongo | New client per request | One shared client per process |
| Tests | None | 28 pytest tests on synthetic data, including real HTTP + JWT over MCP. No MongoDB needed. |
| Deligo | Called the service unauthenticated | Sends `X-Service-Key`, and adds `GET /api/demand/mcp-token` to mint MCP tokens. |

Unchanged: the data pipeline logic, the feature set, the XGBoost model and its hyperparameters, and the REST response fields the seller analytics page reads.

## 2. Current architecture

```
                         Browser (seller)
              /seller/analytics            chat / assistant UI
                    |                              |
                    v                              v
   +---------------- Deligo (Next.js) -------------------------------+
   | /api/seller/demand  -- session + ownership check                |
   | /api/demand/mcp-token -- session -> 15-min JWT (role, seller_id)|
   +--------|-----------------------------------------|--------------+
            | REST + X-Service-Key                    | JWT handed to an MCP client
            v                                         v      (Chatbot-server, seller
   +--------------- demand service (FastAPI :8004) --------+    assistant, desktop apps,  
   |  /api/*  (api/rest.py)        /mcp  (api/mcp_server.py) <-- MCP Inspector)
   |      require_service_key         DeligoTokenVerifier  |    Authorization: Bearer <jwt>
   |               \                    /                  |
   |                core.forecast.ForecastService          |
   |        DemandCache  |  DemandModel  |  ProductStore   |
   +-----------|-----------------|---------------|---------+
               v                 v               v
        Mongo `orders`   models/xgboost_     Mongo `products`
        (5-min cache)    demand.json
```

### Files

| Path | Role |
| --- | --- |
| `main.py` | Builds the FastAPI app: CORS, `/health`, REST router, and mounts MCP at `/mcp`. Starts the MCP session manager in the app lifespan. |
| `api/rest.py` | REST routes used by Deligo. Maps `NoHistory` to 404 and a missing model to 503. |
| `api/mcp_server.py` | MCP tools, resources and prompt. `python -m api.mcp_server` runs it over stdio. |
| `auth.py` | `X-Service-Key` check, JWT verification (`DeligoTokenVerifier`), `current_caller()`, and a dev token CLI. |
| `core/config.py` | All settings from env, `.env`, or `../.env.local`. |
| `core/data.py` | Orders to daily demand per product, plus `DemandCache` (TTL, pre-split per product). |
| `core/features.py` | `build_features` for training and `next_day_features` for inference, with the same 11 features. |
| `core/model.py` | Loads the XGBoost model and `model_info.json`. |
| `core/products.py` | Product name, stock, price and seller from Mongo. |
| `core/access.py` | `Caller` (role, seller_id) and the ownership and scope rules. |
| `core/forecast.py` | `forecast`, `product_outlook`, `stock_alerts`, `top_demand`, `suggest_restock`. |
| `train.py` | Training pipeline. `--skip-prophet` skips the baseline. Writes the model and model info. |

### MCP surface

| Kind | Name | Arguments | Returns |
| --- | --- | --- | --- |
| Tool | `forecast_product_demand` | `product_id`, `days`=7 | Name, stock, daily forecast, total, shortfall, projected stock-out date |
| Tool | `get_stock_alerts` | `days`=7, `min_shortfall`=0, `seller_id` (admins only) | Products whose forecast exceeds stock, worst first |
| Tool | `top_demand_products` | `days`=7, `limit`=10 | Products ranked by predicted demand |
| Tool | `suggest_restock` | `product_id`, `days`=14, `safety_stock_pct`=20 | Units to reorder to cover forecast plus safety stock |
| Tool | `compare_demand` | `product_ids[]` (max 10), `days`=7 | Side-by-side totals |
| Resource | `demand://model/info` | none | Model type, features, trained at, metrics, data range |
| Resource | `demand://products/{product_id}/history` | none | Last 90 days of actual daily units |
| Prompt | `weekly_inventory_review` | `days` | Instructions: alerts, then restock, then a summary table |

All tools are read-only (`readOnlyHint`). `days` is clamped to 1 to 30.

### Auth model

| Caller | How it authenticates | What it can see |
| --- | --- | --- |
| Deligo API routes, REST | `X-Service-Key: $DEMAND_SERVICE_KEY` | Everything. Deligo enforces ownership before calling, as before. |
| MCP client with a seller token | `Authorization: Bearer <jwt>` with `role=seller` and `seller_id` | Only that seller's products. `seller_id` arguments cannot widen it. |
| MCP client with an admin token | JWT with `role=admin` | All products. May pass `seller_id`. |
| stdio (`python -m api.mcp_server`) | Local process, trusted | Admin, or `--seller-id X` |
| No token | n/a | `401` on `/mcp`. `/mcp` returns `503` if `DEMAND_JWT_SECRET` is unset. |

JWT: HS256, `iss=deligo`, `aud=deligo-demand`, 15-minute `exp`, claims `sub`, `role`, `seller_id`. Deligo (`src/lib/demandToken.ts`) and the service (`auth.py`) share `DEMAND_JWT_SECRET`. The token is minted only server-side from the NextAuth session.

## 3. How it works

### Training (offline, `python train.py`)

1. **Load:** read non-cancelled `orders`, explode `items`, and sum quantity per product per day. Fill every missing day with 0 so each product has a continuous series.
2. **Features:** day of week, day of month, month, weekend flag; lags of 1, 7, 14 and 30 days; rolling mean over 7 and 30 days and rolling std over 7 days, all computed on `lag_1` so a row never sees its own day.
3. **Train:** one global `XGBRegressor` (200 trees, depth 6, learning rate 0.05) on all but the last 30 days, then evaluated on those 30 days (RMSE, MAE).
4. **Save:** `models/xgboost_demand.json` and `models/model_info.json`. Prophet on total demand is still trained as a baseline unless you pass `--skip-prophet`.

### Serving

1. **Startup:** load the model and warm `DemandCache`, which holds the full daily table plus a per-product split and reloads every 5 minutes.
2. **Forecast for N days:**
    1. Take the product's last 30 days of demand. If `DEMAND_FORECAST_ANCHOR=today`, first pad zeros up to yesterday.
    2. Build the next day's features, predict, and clip at 0.
    3. Append the prediction to the window and repeat. This autoregressive step lets lags use earlier predictions.
3. **Outlook:** add product name and stock, total demand, shortfall, and the first day cumulative demand passes stock (the projected stock-out).
4. **Restock:** reorder = ceil(total forecast x (1 + safety %) − stock), minimum 0.

### Running it

```bash
cp .env.example .env            # set MONGODB_URI, DEMAND_SERVICE_KEY, DEMAND_JWT_SECRET
pip install -r requirements.txt
python train.py                 # or: python train.py --skip-prophet
python main.py                  # REST on :8004/api, MCP on :8004/mcp

# Try MCP in the Inspector
python auth.py --seller-id <SellerProfile _id>    # prints a dev token
npx @modelcontextprotocol/inspector               # Streamable HTTP, URL http://localhost:8004/mcp,
                                                  # header Authorization: Bearer <token>

# Or use stdio (e.g. a desktop MCP client config: command "python", args ["-m","api.mcp_server"])
python -m api.mcp_server --seller-id <SellerProfile _id>

# Tests (no MongoDB needed)
pip install -r requirements-dev.txt && pytest
```

Deligo `.env.local` needs `DEMAND_SERVER_URL`, `DEMAND_SERVICE_KEY` and `DEMAND_JWT_SECRET`, with the same values as the demand service.

## 4. Example flow: "Will I run out of anything this week?"

A seller asks an MCP-enabled assistant, such as the Deligo chatbot once its RAG redesign adds an MCP client.

1. **Token.** The Deligo frontend, or the chatbot's backend acting for the signed-in user, calls `GET /api/demand/mcp-token`. Deligo checks the NextAuth session (role `seller`), looks up the SellerProfile, and returns a 15-minute token: `{"token": "eyJ...", "token_type": "Bearer", "expires_in": 900, "mcp_url": "http://localhost:8004/mcp"}`.
2. **Discover.** The MCP client connects to `/mcp` with `Authorization: Bearer eyJ...` and calls `tools/list`. It turns the 5 tool schemas into LLM function definitions.
3. **Model chooses a tool.** The LLM reads the question and the server instructions, then calls `get_stock_alerts {"days": 7}`.
4. **Auth.** `DeligoTokenVerifier` checks the signature, `iss`, `aud`, `exp` and role. `current_caller()` returns `Caller(role="seller", seller_id="64a...01")`. `scope_seller()` pins the call to that seller.
5. **Compute.** `ForecastService.stock_alerts` lists the seller's products from Mongo. It runs the 7-day forecast for each one from the cached history, and keeps those where forecast > stock (numbers here are illustrative):
   ```json
   {"alerts": [{"product_id": "6921b30e08f9798abdeb71c2", "name": "Ceramic Coffee Mug Set",
                "current_stock": 10, "predicted_demand": 44.6, "shortfall": 34.6}],
    "days": 7, "products_checked": 3, "products_without_history": 1, "errors": []}
   ```
6. **Follow-up tool.** The LLM calls `suggest_restock {"product_id": "6921b30e...c2", "days": 14}` and gets `recommended_reorder_units: 98` and `projected_stockout_date: "2026-04-30"`.
7. **Answer.** "Your Ceramic Coffee Mug Set will likely sell out around 30 April: 10 in stock against about 45 forecast this week. I'd reorder about 98 units to cover two weeks with a 20% buffer. Everything else looks fine."

If the same seller asks about another seller's product, step 4 rejects it and the tool returns `Access denied: This product belongs to another seller.` The model can relay that message.

## 5. Next steps (not in this change)

- **Chatbot-server as MCP client:** add a seller-inventory intent in the RAG redesign. Use `mcp.Client` against `/mcp` with the user's token, and pass tool schemas to OpenRouter tool-calling.
- **Deligo seller assistant** (`/api/seller-assistant`) is another natural client. It runs server-side, so it can call `mintDemandToken` directly.
- **Docker / another host:** set `DEMAND_HOST=0.0.0.0` and `DEMAND_PUBLIC_URL`. Check MCP DNS-rebinding protection (`transport_security`) for the new hostname.
