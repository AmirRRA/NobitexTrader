"""
Roadmap 6.2 / 6.5b: the walk-forward of label_walk_forward.py, judged by the backtest.

label_walk_forward.py compares win rates with a break-even win rate. That formula counts every
label 0 as a full stop loss, but a trade that runs out of time closes at the market price, often
near its entry. The wider the barriers, the more trades end that way, so its `profit` column is
too pessimistic. Here the same folds, models and picks go through the backtest, which closes a
timed-out trade at the market price. Two wider barriers are added, to see whether widening alone
pays the fee.

  random = average return per trade before fees when entering at every candle of the block
  model  = the same for the candles the model likes best
  edge   = model - random: what choosing the candles adds (the market's own trend cancels out)
  net    = average return per trade of the model after fees

All returns are in percent of the position. The test candles (episode >= CUT_EPISODE) are not used.

Run from the repo root (about a minute):
    python src/analysis/label_walk_forward_net.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from analysis.label_candidates import CANDIDATES, TOP_SHARE, load_pretest, separate_trades  # noqa: E402
from analysis.label_walk_forward import FIRST_PAST_SHARE, FOLDS, train_on_past  # noqa: E402
from feature_engeneering import remove_Non_stationary_columns  # noqa: E402
from trade import apply_triple_barrier, run_tbm_backtest_concurrent  # noqa: E402

FEE_PER_SIDE = 0.0025
WIDER = [(14.0, 192), (20.0, 192)]  # (take profit in ATR, horizon in candles)


def average_return(candles, signal, tp, horizon, fee_per_side):
    """Average return per trade in percent, entering after every candle where signal is 1."""
    candles = candles.assign(Signal=signal.reindex(candles.index, fill_value=0))
    metrics, trades = run_tbm_backtest_concurrent(
        candles, tp_mult=tp, sl_mult=tp / 2, max_bars=horizon, fee_per_side=fee_per_side, verbose=False
    )
    return 100 * metrics["avg_return"], (trades["Exit_Reason"] == "TimeStop").mean()


def main():
    prices = load_pretest()
    rows = []

    for tp, horizon in CANDIDATES + WIDER:
        prices = apply_triple_barrier(prices, vol_col="atr_14", tp_mult=tp, sl_mult=tp / 2, max_bars=horizon)
        data = remove_Non_stationary_columns(prices).fillna(0)
        data = data.iloc[: len(data) - horizon]
        X, y = data.drop(columns=["target_tbm", "episode"]), data["target_tbm"]

        first_past = int(len(data) * FIRST_PAST_SHARE)
        block = (len(data) - first_past) // FOLDS

        for fold in range(FOLDS):
            start = first_past + fold * block
            end = start + block

            model = train_on_past(X.iloc[: start - horizon], y.iloc[: start - horizon], horizon)
            proba = pd.Series(model.predict_proba(X.iloc[start:end])[:, 1], index=X.index[start:end])
            picked = (proba >= proba.quantile(1 - TOP_SHARE)).astype(int)
            every_candle = pd.Series(1, index=picked.index)

            # the block, plus the candles its last trades need to finish
            candles = prices.iloc[start : end + horizon + 1]
            random, _ = average_return(candles, every_candle, tp, horizon, fee_per_side=0)
            gross, timed_out = average_return(candles, picked, tp, horizon, fee_per_side=0)
            net, _ = average_return(candles, picked, tp, horizon, fee_per_side=FEE_PER_SIDE)

            rows.append(
                {
                    "tp_atr": tp,
                    "fold": fold,
                    "from": str(prices["datetime"].iloc[start])[:10],
                    "random": random,
                    "model": gross,
                    "edge": gross - random,
                    "net": net,
                    "timed_out": timed_out,
                    "separate": separate_trades(picked, horizon),
                }
            )

    table = pd.DataFrame(rows)
    print()
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    summary = table.groupby("tp_atr").agg(
        random=("random", "mean"),
        model=("model", "mean"),
        edge=("edge", "mean"),
        net=("net", "mean"),
        folds_with_edge=("edge", lambda s: int((s > 0).sum())),
        folds_with_net=("net", lambda s: int((s > 0).sum())),
        timed_out=("timed_out", "mean"),
        separate=("separate", "sum"),
    )
    print(f"\nAverage over {FOLDS} folds (percent per trade):")
    print(summary.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
