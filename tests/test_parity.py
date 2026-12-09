import pandas as pd
import pytest
from helpers import make_prices

from features import build_features, model_feature_columns, to_model_input


@pytest.mark.parametrize("w", [300, 500, 1000])
def test_of_window_parity_equality(w):
    """Test the remove of old candels"""
    df = make_prices(n=3000)
    full = build_features(df)
    cols = model_feature_columns(full)
    live = build_features(df.tail(w))
    backtest = to_model_input(full, cols).iloc[-1]
    livetest = to_model_input(live, cols).iloc[-1]
    diff = backtest.astype(float) - livetest.astype(float)
    print(diff[diff.abs() > 1e-9])
    pd.testing.assert_series_equal(backtest, livetest, atol=1e-4, check_names=False)
