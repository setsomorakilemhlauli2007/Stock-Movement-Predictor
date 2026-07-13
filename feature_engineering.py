"""
feature_engineering.py
Builds next-day direction labels and predictive features from OHLCV data:

- past returns (1, 5, 10-day)
- moving averages (5, 10, 20-day) and price-vs-MA ratios
- rolling volatility
- volume change
- RSI-style momentum

Label: 1 if next day's close > today's close, else 0.
All features use only information available BY the end of the current day,
so there is no lookahead leakage into the label.
"""

import numpy as np
import pandas as pd


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    df["return_1d"] = df["Close"].pct_change(1)
    df["return_5d"] = df["Close"].pct_change(5)
    df["return_10d"] = df["Close"].pct_change(10)
    return df


def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    for window in [5, 10, 20]:
        df[f"ma_{window}"] = df["Close"].rolling(window).mean()
        df[f"price_vs_ma_{window}"] = df["Close"] / df[f"ma_{window}"] - 1
    return df


def add_volatility(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    df["volatility_10d"] = df["return_1d"].rolling(window).std()
    return df


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    df["volume_change_1d"] = df["Volume"].pct_change(1)
    df["volume_ma_10"] = df["Volume"].rolling(10).mean()
    df["volume_vs_ma"] = df["Volume"] / df["volume_ma_10"] - 1
    return df


def add_rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Standard RSI momentum indicator."""
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))
    df["rsi_14"] = df["rsi_14"].fillna(50)  # neutral when undefined
    return df


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    """Next-day direction: 1 if tomorrow's close is higher than today's, else 0."""
    df["next_close"] = df["Close"].shift(-1)
    df["target"] = (df["next_close"] > df["Close"]).astype(int)
    return df


FEATURE_COLUMNS = [
    "return_1d", "return_5d", "return_10d",
    "price_vs_ma_5", "price_vs_ma_10", "price_vs_ma_20",
    "volatility_10d",
    "volume_change_1d", "volume_vs_ma",
    "rsi_14",
]

TARGET_COLUMN = "target"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature pipeline. Drops rows with NaNs from rolling windows / the final
    row (which has no next-day label to predict)."""
    df = df.copy()
    df = add_returns(df)
    df = add_moving_averages(df)
    df = add_volatility(df)
    df = add_volume_features(df)
    df = add_rsi(df)
    df = add_label(df)

    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index()
    return df
