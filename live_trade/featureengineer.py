import logging
import os
import sys

import joblib
import pandas as pd

# The training modules in src/ import each other as top-level modules.
SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
from features import build_features, to_model_input  # noqa: E402

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Live features from raw candles, through the same pipeline as training (src/features.py)."""

    def __init__(self, expected_features_path: str = "feature_columns.pkl"):
        self.expected_features = joblib.load(expected_features_path)

    def prepare_data(self, candles: pd.DataFrame) -> pd.DataFrame:
        if candles.empty:
            logger.warning("The input data for feature engineering is empty.")
            return pd.DataFrame()

        features = build_features(candles)
        return to_model_input(features, self.expected_features)
