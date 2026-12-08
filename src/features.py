"""
Feature pipeline shared by training (src/main.py) and live trading (live_trade/).

Both sides call build_features on raw candles, so a feature can only differ between
them if the input candles differ. Raw candles are a DataFrame with open, high, low,
close, datetime (naive) and timestamp (seconds); extra columns such as volume are ignored.
"""

import numpy as np
import pandas as pd

from feature_engeneering import (
    add_advanced_divergence_features,
    process_episodes,
    remove_Non_stationary_columns,
)
from indicators import (
    calculate_atr_features,
    calculate_ema_features,
    calculate_multi_divergence_features,
    calculate_pivot_features,
    calculate_rsi_features,
)

PIVOT_ORDER = 5  # bars on each side of a pivot; also the number of past pivots compared
EPISODE_SPLIT = "12h"  # a gap longer than this starts a new episode
TIMEFRAME = "15min"


def load_metatrader_csv(path) -> pd.DataFrame:
    """Read a MetaTrader history export (date, time, OHLC, volume; no header) as raw candles."""
    raw = pd.read_csv(
        path, header=None, names=["date", "time", "open", "high", "low", "close", "volume"]
    )
    candles = raw[["open", "high", "low", "close"]].copy()
    candles["datetime"] = pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y.%m.%d %H:%M")
    candles["timestamp"] = (candles["datetime"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    return candles.sort_values("timestamp").reset_index(drop=True)


def add_candle_features(candles: pd.DataFrame) -> pd.DataFrame:
    """Candle shape and log returns; drops the first rows that lack a full return history."""
    df = candles[["open", "high", "low", "close", "datetime", "timestamp"]].copy()
    df["body"] = df["close"] - df["open"]
    df["range"] = df["high"] - df["low"]
    df["upper_shadow"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_shadow"] = df[["open", "close"]].min(axis=1) - df["low"]
    df["body_to_range_ratio"] = df["body"] / df["range"].replace(0, np.nan)
    for k in (1, 4, 12, 24):
        df[f"log_return_{k}"] = np.log(df["close"] / df["close"].shift(k))
    return df.dropna().reset_index(drop=True)


def build_features(candles: pd.DataFrame, episode_dir=None) -> pd.DataFrame:
    """
    All feature columns for every candle, plus the raw columns the labels and the
    backtest need. episode_dir, if given, receives one CSV per episode (debug output).
    """
    df = add_candle_features(candles)
    df = process_episodes(
        df, timeframe=TIMEFRAME, split_thresh=EPISODE_SPLIT, out_dir=episode_dir
    )
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")

    df = calculate_rsi_features(df, column="close", period=14)
    df = calculate_ema_features(df, column="close")
    df = calculate_atr_features(df)
    df = calculate_pivot_features(
        df,
        high_col="high",
        low_col="low",
        rsi_col="rsi_14",
        lookback=PIVOT_ORDER,
        order=PIVOT_ORDER,
    )
    df = calculate_multi_divergence_features(df, max_lookback_pivots=PIVOT_ORDER)
    df = add_advanced_divergence_features(df)
    return df


def model_feature_columns(features: pd.DataFrame) -> list[str]:
    """The columns the model is trained on, in training order."""
    drop = {"episode", "target_tbm"}
    return [c for c in remove_Non_stationary_columns(features).columns if c not in drop]


def to_model_input(features: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Select the model's columns in order and fill gaps with 0, as in training. Fails on a missing column."""
    missing = [c for c in columns if c not in features.columns]
    if missing:
        raise ValueError(f"Features missing for the model: {missing}")
    return features[columns].fillna(0)
