"""
Data access for the RC3 replay (roadmap 6.6c): the model the paper bot actually ran,
the exact feature rows it was trained on, the raw candles, and the v0 live feature code.
Plumbing only; the replay itself lives in rc3_replay.py.

Files (all under data/, not in git):
    data/deployed/trading_model.pkl, data/deployed/feature_columns.pkl  (from the rar, 2026-05-10)
    data/final_dataset.csv          (from the rar: the deployed model's training matrix)
    data/MThistory_USDTIRT.csv      (from the rar: raw candles that final_dataset.csv was built from)
    data/USDTIRT/meta-trader/USDTIRT-15.csv
"""

import contextlib
import io
import tempfile
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from analysis.v0.datafetcher import DataFetcher
from analysis.v0.feature_engeneering import process_episodes
from analysis.v0.live_featureengineer import FeatureEngineer
from features import load_metatrader_csv

DATA = Path(__file__).resolve().parents[2] / "data"
DEPLOYED = DATA / "deployed"
TEST_FIRST_EPISODE = 7  # v0 main.py: CUT_EPISODE = 7, episodes 0-6 train, 7+ test
V0_WARMUP_ROWS = 250  # v0 main.py drops the first 250 rows before saving final_dataset.csv


def load_deployed_model():
    """(model, feature_columns) exactly as the paper bot loaded them."""
    model = joblib.load(DEPLOYED / "trading_model.pkl")
    columns = joblib.load(DEPLOYED / "feature_columns.pkl")
    return model, columns


def load_training_features() -> pd.DataFrame:
    """The deployed model's training matrix (final_dataset.csv) with a `datetime` column added.

    final_dataset.csv has no time column (v0 dropped it), so the times are rebuilt by
    re-running v0 process_episodes on the same raw file; episode numbers are checked to match.
    `datetime` is Tehran time, like the MetaTrader export. Columns: the 45 model features,
    `episode`, `target_tbm`, `datetime`.
    """
    features = pd.read_csv(DATA / "final_dataset.csv")
    raw = pd.read_csv(DATA / "MThistory_USDTIRT.csv")
    with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as tmp:
        episodes = process_episodes(raw, split_thresh="12h", out_dir=tmp)
    episodes = episodes.iloc[V0_WARMUP_ROWS:].reset_index(drop=True)
    if len(episodes) != len(features) or (episodes["episode"].values != features["episode"].values).any():
        raise ValueError("final_dataset.csv rows do not line up with MThistory_USDTIRT.csv")
    features["datetime"] = pd.to_datetime(episodes["datetime"]).values
    return features


def load_raw_candles() -> pd.DataFrame:
    """Raw 15m candles (open, high, low, close, datetime, timestamp), one row per traded candle.

    No filler rows for missing candles, like the Nobitex API response the bot received.
    `datetime` is Tehran time, the same clock the bot used.
    """
    return load_metatrader_csv(DATA / "USDTIRT" / "meta-trader" / "USDTIRT-15.csv")


@lru_cache(maxsize=1)
def _v0_engineer() -> FeatureEngineer:
    return FeatureEngineer(expected_features_path=str(DEPLOYED / "feature_columns.pkl"))


def v0_live_features(window: pd.DataFrame) -> pd.DataFrame:
    """What the paper bot fed its model for these candles (all rows, before its iloc[-2:-1]).

    Two v0 steps, as in the bot: DataFetcher._add_base_features (candle shape, z-score,
    slopes, log returns, then dropna) and FeatureEngineer.prepare_data. The dropna removes
    the first ~24 rows and every flat candle (high == low gives a NaN body_to_range_ratio),
    so the result can have fewer rows than the input. It is indexed by candle `datetime`
    so you can see which candle each row belongs to. The v0 code prints a line per call;
    that output is silenced.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        based = DataFetcher()._add_base_features(window.reset_index(drop=True).copy())
        features = _v0_engineer().prepare_data(based.copy())
    features.index = pd.DatetimeIndex(based["datetime"], name="datetime")
    return features
