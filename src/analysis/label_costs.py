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

    # step 1: the three columns we need, first 5 candles
    print(df[["close", "atr_14", "target_tbm"]].head(), "\n")

    # step 2: True/False per candle: is its label 1?
    is_win = df["target_tbm"] == 1
    print(is_win.head(), "\n")

    # step 3: keep only the rows where is_win is True (the bracket filter)
    wins = df[is_win]
    print(len(df), len(wins), "\n")

    # step 4: take-profit distance as a share of the price, for each kept row
    tp_move = TP_MULT * wins["atr_14"] / wins["close"]
    print(tp_move.head(), "\n")

    # step 5: True/False per kept row: is the take profit too close to pay the fees?
    too_close = tp_move < break_even
    print(too_close.head(), "\n")

    # step 6: the share of True
    share_losing = too_close.mean()

    print(f"label-1 rows that lose after fees: {share_losing:.1%}")
    print(f"take-profit move of label-1 rows: median {tp_move.median():.4f}, "
          f"10% below {tp_move.quantile(0.1):.4f}, 90% below {tp_move.quantile(0.9):.4f}")


if __name__ == "__main__":
    main()
