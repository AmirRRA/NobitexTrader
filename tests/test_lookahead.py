from pathlib import Path

import pytest
import numpy as np
import pandas as pd

from feature_engeneering import add_advanced_divergence_features
from indicators import (
    calculate_atr_features,
    calculate_ema_features,
    calculate_multi_divergence_features,
    calculate_pivot_features,
    calculate_rsi_features,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def make_prices(n=300, seed=42):
    """Synthetic random-walk candles with high >= close >= low."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 1, n)
    close = 100 + np.cumsum(steps)
    high = close + np.abs(rng.normal(0, 0.5, n))
    low = close - np.abs(rng.normal(0, 0.5, n))
    return pd.DataFrame({"close": close, "high": high, "low": low})


def pivots(df):
    return calculate_pivot_features(
        df, high_col="high", low_col="low", rsi_col="rsi_14", lookback=5, order=5
    )


def build_features(df):
    print("caculate Indicators...")
    df = calculate_rsi_features(df, column="close", period=14)
    df = calculate_ema_features(df, column="close")
    df = calculate_atr_features(df)
    df = calculate_pivot_features(
        df,
        high_col="high",
        low_col="low",
        rsi_col="rsi_14",
        lookback=5,
        order=5,
    )
    df = calculate_multi_divergence_features(df, max_lookback_pivots=5)
    df = add_advanced_divergence_features(df)
    return df


@pytest.mark.parametrize("t", [100, 150, 200, 250])
def test_pivot_features_do_not_change_when_future_is_added(t):
    df = calculate_rsi_features(make_prices())
    full = pivots(df).iloc[:t]
    cut = pivots(df.iloc[:t])
    pd.testing.assert_frame_equal(full, cut)

@pytest.mark.parametrize("t", [100, 150, 200, 250])
def test_all_features_do_not_change_when_future_is_added(t):
    df = make_prices()
    full = build_features(df).iloc[:t]
    cut = build_features(df.iloc[:t])
    pd.testing.assert_frame_equal(full, cut)