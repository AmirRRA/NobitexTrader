"""
Data access for the RC3 replay (roadmap 6.6c): the model the paper bot actually ran,
the exact feature rows it was trained on, the raw candles, and the v0 live feature code.
Plumbing only; the replay itself lives in rc3_replay.py.

Files (all under data/, not in git):
    data/deployed/trading_model.pkl, data/deployed/feature_columns.pkl  (from the rar, 2026-05-10)
    data/final_dataset.csv          (from the rar: the deployed model's training matrix)
    data/MThistory_USDTIRT.csv      (from the rar: raw candles that final_dataset.csv was built from)
    data/USDTIRT/meta-trader/USDTIRT-15.csv
    data/rc3_live_features.csv      (written by replay_live_features, a cache; delete it to recompute)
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
from analysis.v0.indicators import calculate_atr_features
from analysis.v0.live_featureengineer import FeatureEngineer
from features import load_metatrader_csv

DATA = Path(__file__).resolve().parents[2] / "data"
DEPLOYED = DATA / "deployed"
TEST_FIRST_EPISODE = 7  # v0 main.py: CUT_EPISODE = 7, episodes 0-6 train, 7+ test
V0_WARMUP_ROWS = 250  # v0 main.py drops the first 250 rows before saving final_dataset.csv
LIVE_CACHE = DATA / "rc3_live_features.csv"


def load_deployed_model():
    """(model, feature_columns) exactly as the paper bot loaded them."""
    model = joblib.load(DEPLOYED / "trading_model.pkl")
    columns = joblib.load(DEPLOYED / "feature_columns.pkl")
    return model, columns


@lru_cache(maxsize=1)
def _v0_episodes() -> pd.DataFrame:
    """v0 process_episodes on MThistory_USDTIRT.csv, warmup dropped: one row per final_dataset.csv row."""
    raw = pd.read_csv(DATA / "MThistory_USDTIRT.csv")
    with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as tmp:
        episodes = process_episodes(raw, split_thresh="12h", out_dir=tmp)
        episodes = calculate_atr_features(episodes)  # atr_14 for the backtest barriers, as v0 main
    return episodes.iloc[V0_WARMUP_ROWS:].reset_index(drop=True)


def load_training_features() -> pd.DataFrame:
    """The deployed model's training matrix (final_dataset.csv) with a `datetime` column added.

    final_dataset.csv has no time column (v0 dropped it), so the times are rebuilt by
    re-running v0 process_episodes on the same raw file; episode numbers are checked to match.
    `datetime` is Tehran time, like the MetaTrader export. Columns: the 45 model features,
    `episode`, `target_tbm`, `datetime`.
    """
    features = pd.read_csv(DATA / "final_dataset.csv")
    episodes = _v0_episodes()
    if len(episodes) != len(features) or (episodes["episode"].values != features["episode"].values).any():
        raise ValueError("final_dataset.csv rows do not line up with MThistory_USDTIRT.csv")
    features["datetime"] = pd.to_datetime(episodes["datetime"]).values
    return features


def load_backtest_prices(test: pd.DataFrame) -> pd.DataFrame:
    """Prices for the backtest of the `test` rows, one row each, in the same order.

    Columns open, high, low, close, timestamp, atr_14 (what run_tbm_backtest_concurrent reads),
    built like v0 main.py's backtest_df. Filler rows for missing candles are included, as in v0.
    """
    episodes = _v0_episodes().loc[test.index]
    if (pd.to_datetime(episodes["datetime"]).values != test["datetime"].values).any():
        raise ValueError("backtest prices do not line up with the test rows")
    prices = episodes[["open", "high", "low", "close", "atr_14"]].reset_index(drop=True)
    # filler rows have no timestamp in v0; the backtest only uses it to stamp trades
    seconds = (test["datetime"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    prices["timestamp"] = seconds.to_numpy()
    return prices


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


def replay_live_features(test: pd.DataFrame, candles: pd.DataFrame, columns, window=300, limit=None):
    """The step 2 replay loop of rc3_replay.py, cached: the v0 live features of each test candle.

    Returns a DataFrame indexed by candle `datetime` with the model's columns, one row per
    replayed candle. The full run (limit=None) takes about 20 minutes and is saved to
    data/rc3_live_features.csv; later calls read that file. Delete it to recompute.
    """
    if limit is None and LIVE_CACHE.exists():
        print(f"Live features read from {LIVE_CACHE.name} (delete it to recompute)")
        return pd.read_csv(LIVE_CACHE, index_col="datetime", parse_dates=True)

    row_of = {t: i for i, t in enumerate(candles["datetime"])}
    times, rows = [], []
    skipped = {"filler": 0, "edge": 0, "dropped": 0}
    for t in test["datetime"].iloc[:limit]:
        i = row_of.get(t)
        if i is None:
            skipped["filler"] += 1
            continue
        if i < window - 2 or i + 1 >= len(candles):
            skipped["edge"] += 1
            continue
        live = v0_live_features(candles.iloc[i - (window - 2) : i + 2])
        if t not in live.index:
            skipped["dropped"] += 1
            continue
        times.append(t)
        rows.append(live.loc[t, columns])
        if len(times) % 1000 == 0:
            print(f"    replayed {len(times):,} candles ...")

    result = pd.DataFrame(rows)
    result.index = pd.DatetimeIndex(times, name="datetime")
    print(f"Replayed {len(result):,} candles, skipped {skipped}")
    if limit is None:
        result.to_csv(LIVE_CACHE)
    return result
