"""
RC3, roadmap 6.6c step 5: were the signals worth anything?

Steps 2-4: the live bot gave 1.7 signals/day instead of 14.9 because of broken features.
But would the 14.9 have made money? Here both signal sets, (a) from the training features
and (b) from the live features, go through the backtest v0 used (triple barrier: TP 2 ATR,
SL 1 ATR, time stop 48 bars), without and with fees, and against random entries.

Run from the repo root (the random baseline takes a few minutes):
    python src/analysis/rc3_backtest.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from analysis.rc3_data import (  # noqa: E402
    TEST_FIRST_EPISODE,
    load_backtest_prices,
    load_deployed_model,
    load_raw_candles,
    load_training_features,
    replay_live_features,
)
from baseline import monte_carlo_baseline  # noqa: E402
from trade import run_tbm_backtest_concurrent  # noqa: E402

THRESHOLD = 0.65  # the paper bot's threshold (run A)
FEE_PER_SIDE = 0.0025  # Nobitex fee per side, trade.py's default
METRICS = ["total_trades", "win_rate_pct", "avg_return", "net_profit", "profit_factor"]


def backtest(prices, signals, fee):
    """The metrics dict of v0's backtest for one 0/1 signal array (one value per row of prices).

    run_tbm_backtest_concurrent's defaults are v0's settings (atr_14, TP 2, SL 1, 48 bars).
    """
    # TODO 3 (you): a copy of `prices` with `signals` in a "Signal" column; run
    # run_tbm_backtest_concurrent on it with fee_per_side=fee and verbose=False.
    # It returns (metrics, trades): return only metrics.
    ...


def main():
    model, columns = load_deployed_model()
    training = load_training_features()
    test = training[training["episode"] >= TEST_FIRST_EPISODE]
    live = replay_live_features(test, load_raw_candles(), columns)
    # row i of prices = test row i: open, high, low, close, timestamp, atr_14
    prices = load_backtest_prices(test)
    print(f"{len(test):,} test candles, {len(live):,} replayed\n")

    # P(profit) per candle: (a) one per test row, (b) one per replayed candle, keyed by time
    proba_a = model.predict_proba(test[columns])[:, 1]
    proba_live = pd.Series(model.predict_proba(live[columns])[:, 1], index=live.index)

    # TODO 1 (you): (a) signals: an int array of 0/1, one per test row (1 = P >= THRESHOLD)
    signals_a = ...

    # TODO 2 (you): (b) signals on the same test rows, in the same order. A test candle the
    # replay skipped has no live prediction: it gets no signal (0).
    signals_b = ...

    # TODO 4 (you): one table row per (signal set, fee): (a) and (b), each with fee 0
    # (gross) and FEE_PER_SIDE (net). Columns: "signals", "fee", then each name in METRICS
    # taken from backtest()'s dict. Print it like rc3_ablation.py does.
    ...

    # TODO 5 (you): random baseline for (a) and for (b). monte_carlo_baseline takes a frame
    # like the one in TODO 3 and shuffles its "Signal" column 100 times (same number of
    # trades, random candles, gross of fees). Print the dict it returns for each.
    ...


if __name__ == "__main__":
    main()
