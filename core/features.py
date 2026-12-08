"""Feature engineering shared by training and inference.

`build_features` is what training uses on the whole table. `next_day_features`
computes the same features for one future day straight from a product's
demand array, which is what makes multi-day forecasts fast.
"""
import numpy as np
import pandas as pd

FEATURES = [
    "day_of_week", "day_of_month", "month", "is_weekend",
    "lag_1", "lag_7", "lag_14", "lag_30",
    "rolling_mean_7", "rolling_mean_30", "rolling_std_7",
]
MAX_LOOKBACK = 30  # the longest lag / window above


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """[product_id, date, quantity] with continuous dates per product -> features + target."""
    df = df.sort_values(by=["product_id", "date"]).copy()
    df["target"] = df["quantity"]

    df["day_of_week"] = df["date"].dt.day_of_week
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    g = df.groupby("product_id")["quantity"]
    for lag in (1, 7, 14, 30):
        df[f"lag_{lag}"] = g.shift(lag)

    # Rolling stats use lag_1 so a row never sees its own day's demand.
    lag1 = df.groupby("product_id")["lag_1"]
    df["rolling_mean_7"] = lag1.transform(lambda x: x.rolling(7, min_periods=1).mean())
    df["rolling_mean_30"] = lag1.transform(lambda x: x.rolling(30, min_periods=1).mean())
    df["rolling_std_7"] = lag1.transform(lambda x: x.rolling(7, min_periods=1).std().fillna(0))

    return df.dropna().reset_index(drop=True)


def next_day_features(history: np.ndarray, date: pd.Timestamp) -> dict:
    """Features for `date`, given daily demand up to the day before it.

    Matches `build_features` for any row with at least 30 days of history.
    """
    if len(history) < MAX_LOOKBACK:
        history = np.concatenate([np.zeros(MAX_LOOKBACK - len(history)), history])
    last7 = history[-7:]
    dow = date.day_of_week
    return {
        "day_of_week": dow,
        "day_of_month": date.day,
        "month": date.month,
        "is_weekend": int(dow in (5, 6)),
        "lag_1": history[-1],
        "lag_7": history[-7],
        "lag_14": history[-14],
        "lag_30": history[-30],
        "rolling_mean_7": last7.mean(),
        "rolling_mean_30": history[-30:].mean(),
        "rolling_std_7": last7.std(ddof=1),
    }
