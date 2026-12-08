import datetime
import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error

from core.config import settings
from core.data import load_daily_demand
from core.features import FEATURES, build_features

MODELS_DIR = str(settings.models_dir)

def evaluate_metrics(y_true, y_pred, model_name="Model"):
    # Avoid division by zero in MAPE by adding a small epsilon
    y_true_safe = np.where(y_true == 0, 1e-6, y_true)
    mape = mean_absolute_percentage_error(y_true_safe, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    print(f"--- {model_name} Evaluation ---")
    print(f"MAPE: {mape:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}\n")
    return {"mape": float(mape), "rmse": float(rmse), "mae": float(mae)}

def train_prophet(df):
    """
    Train a Prophet model as a strong baseline for seasonality.
    Since Prophet trains per time-series, we will train a global model or evaluate on a sample.
    For simplicity in a unified catalog, we train one Prophet model per product or an aggregated one.
    Here we evaluate it on the global aggregated demand just as a baseline.
    """
    from prophet import Prophet  # heavy; only needed for the baseline
    import joblib

    print("Training Prophet baseline on global aggregated demand...")
    global_demand = df.groupby('date')['quantity'].sum().reset_index()
    global_demand.columns = ['ds', 'y']
    
    train_size = int(len(global_demand) * 0.9)
    train = global_demand.iloc[:train_size]
    test = global_demand.iloc[train_size:]
    
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
    model.fit(train)
    
    forecast = model.predict(test[['ds']])
    metrics = evaluate_metrics(test['y'].values, forecast['yhat'].values, "Prophet Global Baseline")
    
    # Save global prophet model (optional, we use XGBoost for per-product API)
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODELS_DIR, 'prophet_global.pkl'))
    return metrics

def train_xgboost(featured_df):
    """
    Train XGBoost regressor on engineered features.
    """
    print("Training XGBoost per-product model...")
    # Sort by date
    featured_df = featured_df.sort_values(by='date')
    
    # Train-test split (Last 30 days as test)
    split_date = featured_df['date'].max() - pd.Timedelta(days=30)
    
    train_df = featured_df[featured_df['date'] < split_date]
    test_df = featured_df[featured_df['date'] >= split_date]
    
    features = FEATURES

    X_train = train_df[features]
    y_train = train_df['target']
    
    X_test = test_df[features]
    y_test = test_df['target']
    
    model = xgb.XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50
    )
    
    y_pred = model.predict(X_test)
    y_pred = np.maximum(0, y_pred) # Demand cannot be negative
    
    metrics = evaluate_metrics(y_test.values, y_pred, "XGBoost Regressor")
    
    # Save the model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save_model(os.path.join(MODELS_DIR, 'xgboost_demand.json'))
    print(f"Model saved to {os.path.join(MODELS_DIR, 'xgboost_demand.json')}")
    return metrics, len(train_df), len(test_df), split_date


def write_model_info(raw_df, xgb_metrics, n_train, n_test, split_date, prophet_metrics=None):
    """Metadata served by GET /api/model-info and the MCP resource demand://model/info."""
    info = {
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "training_data_first_date": raw_df["date"].min().strftime("%Y-%m-%d"),
        "training_data_last_date": raw_df["date"].max().strftime("%Y-%m-%d"),
        "products": int(raw_df["product_id"].nunique()),
        "train_rows": int(n_train),
        "test_rows": int(n_test),
        "test_split_date": split_date.strftime("%Y-%m-%d"),
        "metrics": {"xgboost": xgb_metrics, "prophet_global_baseline": prophet_metrics},
    }
    with open(os.path.join(MODELS_DIR, "model_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"Model info saved to {os.path.join(MODELS_DIR, 'model_info.json')}")

if __name__ == "__main__":
    print("Starting ML Training Pipeline...")
    raw_df = load_daily_demand()
    if raw_df.empty:
        print("No data to train on. Exiting.")
        exit(0)
        
    prophet_metrics = None if "--skip-prophet" in sys.argv else train_prophet(raw_df)

    feat_df = build_features(raw_df)
    xgb_metrics, n_train, n_test, split_date = train_xgboost(feat_df)
    write_model_info(raw_df, xgb_metrics, n_train, n_test, split_date, prophet_metrics)
    print("Pipeline finished successfully.")
