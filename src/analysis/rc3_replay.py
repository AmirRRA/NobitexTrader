"""
RC3 replay (roadmap 6.6c): the same model on the same test candles, fed two ways:
  (a) training features: the rows the model was trained/evaluated on (final_dataset.csv)
  (b) live features: what the paper bot's v0 code computed from its last 300 candles
Only the features differ, so any difference in predictions is the serving skew (RC3).

Run from the repo root:
    python src/analysis/rc3_replay.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from analysis.rc3_data import (  # noqa: E402
    TEST_FIRST_EPISODE,
    load_deployed_model,
    load_raw_candles,
    load_training_features,
    v0_live_features,
)

THRESHOLD = 0.65  # the paper bot's threshold (run A)
WINDOW = 300  # candles the bot fetched per cycle


def main():
    model, columns = load_deployed_model()
    training = load_training_features()
    test = training[training["episode"] >= TEST_FIRST_EPISODE]
    candles = load_raw_candles()
    print(
        f"Test rows: {len(test):,}  {test['datetime'].iloc[0]} .. {test['datetime'].iloc[-1]}"
    )
    print(f"Raw candles: {len(candles):,}")

    # Step 1: probabilities from the training features (a)
    X = test[columns]  # only the 45 model columns, in training order
    both = model.predict_proba(X)  # shape (10179, 2): [P(no profit), P(profit)] per row
    proba_train = both[:, 1]  # all rows, column 1 -> P(profit)

    is_signal = proba_train >= THRESHOLD  # one True/False per candle
    n_signals = is_signal.sum()  # True counts as 1, False as 0
    n_days = test["datetime"].dt.date.nunique()  # number of distinct calendar days

    print(f"\n(a) training features: {len(X):,} candles over {n_days} days")
    print(
        f"    P(profit): min {proba_train.min():.3f}  median {np.median(proba_train):.3f}  max {proba_train.max():.3f}"
    )
    print(
        f"    signals >= {THRESHOLD}: {n_signals:,}  ({n_signals / n_days:.1f} per day)"
    )

    # Step 2: probabilities from the live features (b), replaying the bot bar by bar
    LIMIT = None  # short check first (about 40 s); set to None for the full run (about 20 min)
    row_of = {
        t: i for i, t in enumerate(candles["datetime"])
    }  # candle time -> its row number in candles

    times, rows = [], []  # replayed candle times and their live feature rows
    skipped = {
        "filler": 0,
        "edge": 0,
        "dropped": 0,
    }  # why a test candle could not be replayed
    for t in test["datetime"].iloc[:LIMIT]:  # each test candle, in time order
        i = row_of.get(t)  # None: no real candle at t (training filled a gap)
        if i is None:
            skipped["filler"] += 1
            continue
        if i < WINDOW - 2 or i + 1 >= len(
            candles
        ):  # not enough history before t, or no next candle
            skipped["edge"] += 1
            continue
        window = candles.iloc[
            i - (WINDOW - 2) : i + 2
        ]  # 298 candles before t, t itself, and the next one
        live = v0_live_features(window)  # what the bot computed from this window
        if t not in live.index:  # the bot's dropna removed t (a flat candle)
            skipped["dropped"] += 1
            continue
        times.append(t)
        rows.append(live.loc[t, columns])  # the row of candle t only, 45 columns
        if len(times) % 500 == 0:
            print(f"    replayed {len(times):,} candles ...")

    live_features = pd.DataFrame(rows)  # one row per replayed candle
    proba_live = model.predict_proba(live_features)[:, 1]

    # Compare on exactly the same candles
    train_by_time = pd.Series(
        proba_train, index=test["datetime"].to_numpy()
    )  # (a) looked up by time
    proba_train_same = train_by_time.loc[
        times
    ].to_numpy()  # (a) on the replayed candles
    n_days_same = pd.Series(times).dt.date.nunique()

    print(
        f"\n(b) live features: {len(times):,} candles replayed over {n_days_same} days, skipped {skipped}"
    )
    for name, p in [("(a) training", proba_train_same), ("(b) live    ", proba_live)]:
        n = (p >= THRESHOLD).sum()
        print(
            f"    {name}: median P {np.median(p):.3f}, signals {n:,} ({n / n_days_same:.1f} per day)"
        )
    print(
        f"    mean |a - b| per candle: {np.abs(proba_train_same - proba_live).mean():.3f}"
    )


if __name__ == "__main__":
    main()
