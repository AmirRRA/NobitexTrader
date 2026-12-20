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
    df = prices.copy()
    df["Signal"] = signals
    metrics, _ = run_tbm_backtest_concurrent(df=df, signal_col="Signal", fee_per_side=fee, verbose=False)
    return metrics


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
    signals_a = (proba_a >= THRESHOLD).astype(int)

    # replay skipped has no live prediction: it gets no signal (0).
    proba_b = proba_live.reindex(test.datetime, fill_value=0).to_numpy()
    signals_b = (proba_b >= THRESHOLD).astype(int)
    print(signals_a.sum(), signals_b.sum())
    print(len(signals_a), len(signals_b))

    # (gross) and FEE_PER_SIDE (net). Columns: "signals", "fee", then each name in METRICS
    # taken from backtest()'s dict. Print it like rc3_ablation.py does.
    baskets = {"a": signals_a, "b": signals_b}
    rows = []
    for name, sig in baskets.items():   
        for fee in [0, FEE_PER_SIDE]:                
            metrics = backtest(prices, sig, fee)
            row = {"signals": name, "fee": fee}
            for key in METRICS:
                row[key] = metrics[key]
            rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # trades, random candles, gross of fees). Print the dict it returns for each.
    df_a = prices.copy()
    df_a["Signal"] = signals_a
    print("a", monte_carlo_baseline(df_a))

    df_b = prices.copy()
    df_b["Signal"] = signals_b
    print("b", monte_carlo_baseline(df_b))
    


if __name__ == "__main__":
    main()
