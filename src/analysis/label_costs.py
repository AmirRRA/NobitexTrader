"""
Roadmap 6.2 step 1: how many "profit" labels lose money after fees?

The label (trade.apply_triple_barrier) is 1 when the price reaches close + 2 ATR before
close - 1 ATR. The fee is 0.25% per side, a percentage of the price. So a label 1 on a
candle whose 2 ATR is smaller than the fees is a losing trade the model is taught to want.

Run from the repo root:
    python src/analysis/label_costs.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from features import build_features, load_metatrader_csv  # noqa: E402
from trade import apply_triple_barrier  # noqa: E402

DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "USDTIRT" / "meta-trader" / "USDTIRT-15.csv"
FEE_PER_SIDE = 0.0025
TP_MULT = 2.0


def main():
    # the current pipeline's features and labels, as in main.py
    df = build_features(load_metatrader_csv(DATA_FILE))
    df = apply_triple_barrier(df, vol_col="atr_14", tp_mult=TP_MULT, sl_mult=1.0, max_bars=48)
    print(f"{len(df):,} candles, {int(df['target_tbm'].sum()):,} with label 1\n")

    # The smallest price move that nets 0 after fees (you found about 0.00502 by trying).
    # net_return: (1 + move) * (1 - fee)^2 - 1 = 0   ->   move = 1 / (1 - fee)^2 - 1
    break_even = 1 / (1 - FEE_PER_SIDE) ** 2 - 1
    print(f"break-even move: {break_even:.5f}")

    # TODO 1 (you): the rows of df whose label (target_tbm) is 1.
    # A DataFrame with the same columns and fewer rows. Tool: a boolean mask, s[s >= 0.65].
    wins = ...

    # TODO 2 (you): for each of those rows, how far the take profit is above the close,
    # as a share of the close (0.004 = 0.4%). The take profit is close + TP_MULT * atr_14.
    # A Series, one value per row of wins.
    tp_move = ...

    # TODO 3 (you): the share of those rows whose tp_move is below break_even (a float 0..1).
    # Tool: a comparison gives True/False per row; .mean() of True/False = share of True.
    share_losing = ...

    print(f"label-1 rows that lose after fees: {share_losing:.1%}")
    print(f"take-profit move of label-1 rows: median {tp_move.median():.4f}, "
          f"10% below {tp_move.quantile(0.1):.4f}, 90% below {tp_move.quantile(0.9):.4f}")


if __name__ == "__main__":
    main()
