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


def make_prices(n=300, seed=42):
    """Synthetic random-walk candles with high >= close >= low."""
    rng = np.random.default_rng(seed)
    open = np.zeros(n)
    open[0] = 100
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    open[1:] = close[:-1]
    top = np.maximum(open, close)
    bottom = np.minimum(open, close)
    high = top * (1+rng.normal(0, 0.5, n))
    low = bottom * (1+rng.normal(0, 0.5, n))
    datetime = pd.date_range("2026-01-01", periods=n, freq="15min")
    timestamp = (datetime - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    return pd.DataFrame(
        {
            "open": open,
            "close": close,
            "high": high,
            "low": low,
            "datetime": datetime,
            "timestamp": timestamp,
        }
    )


def indicator_chain(df):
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