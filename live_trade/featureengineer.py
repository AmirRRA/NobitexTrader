import pandas as pd
import joblib
import logging
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
from src.indicators import (  # noqa: E402
    calculate_rsi_features,
    calculate_ema_features,
    calculate_atr_features,
    calculate_pivot_features,
    calculate_multi_divergence_features,
)
from src.feature_engeneering import add_advanced_divergence_features  # noqa: E402

logger = logging.getLogger(__name__)


class FeatureEngineer:
    def __init__(
        self, LOOKBACK: int = 5, expected_features_path: str = "feature_columns.pkl"
    ):
        self.expected_features = joblib.load(expected_features_path)
        self.lookback = LOOKBACK

    def calculate_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculation of technical indicators.
        This section should be an exact copy of the training time codes (without the Target/Triple Barrier section).
        """
        df = calculate_rsi_features(df, column="close", period=14)
        df = calculate_ema_features(df, column="close")
        df = calculate_atr_features(df)
        df = calculate_pivot_features(
            df,
            high_col="high",
            low_col="low",
            rsi_col="rsi_14",
            lookback=self.lookback,
            order=self.lookback,
        )
        df = calculate_multi_divergence_features(df, max_lookback_pivots=self.lookback)
        df = add_advanced_divergence_features(df)

        return df

    def prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            logging.warning("The input data for the engineering feature is empty.")
            return pd.DataFrame()

        df = self.calculate_all_features(df)
        df = df.fillna(0)

        if df.empty:
            logging.warning(
                "After removing NaN values (due to the length of the indicator period), there is no data left. Increase the number of candles received from the API."
            )
            return pd.DataFrame()

        for col in self.expected_features:
            if col not in df.columns:
                df[col] = 0
                logging.debug(
                    f"Column {col} did not exist in the data and was filled with zeros."
                )

        return df[self.expected_features]
