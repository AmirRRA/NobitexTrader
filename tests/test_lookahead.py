import numpy as np
import pandas as pd
import pytest

from indicators import calculate_pivot_features, calculate_rsi_features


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

@pytest.mark.parametrize("t", [100, 150, 200, 250])
def test_pivot_features_do_not_change_when_future_is_added(t):
    df = calculate_rsi_features(make_prices())
    full = pivots(df).iloc[:t]
    cut = pivots(df.iloc[:t])
    pd.testing.assert_frame_equal(full, cut)