import pandas as pd
import pytest

from indicators import (
    calculate_pivot_features,
    calculate_rsi_features,
)
from helpers import indicator_chain, make_prices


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

@pytest.mark.parametrize("t", [100, 150, 200, 250])
def test_all_features_do_not_change_when_future_is_added(t):
    df = make_prices()
    full = indicator_chain(df).iloc[:t]
    cut = indicator_chain(df.iloc[:t])
    pd.testing.assert_frame_equal(full, cut)