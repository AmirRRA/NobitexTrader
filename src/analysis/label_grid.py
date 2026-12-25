"""
Roadmap 6.2 step 2: which label settings leave the model the smallest job?

For each (take profit in ATR, horizon in bars) the stop loss is half the take profit (gross 2 : 1).
  share = share of candles whose label is 1 (what a random entry wins)
  need  = win rate needed to break even after fees, at the median candle
  gap   = need - share: how many points of win rate the model must add by choosing candles

Only the pre-test candles (episode < CUT_EPISODE, train + validation) are used, so the
test period plays no part in choosing the label.

Run from the repo root:
    python src/analysis/label_grid.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from features import build_features, load_metatrader_csv  # noqa: E402
from trade import apply_triple_barrier  # noqa: E402, F401 (used once the TODO is filled)

DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "USDTIRT" / "meta-trader" / "USDTIRT-15.csv"
CUT_EPISODE = 7  # as main.py: episodes 7+ are the test set
WARMUP_ROWS = 250  # as main.py: the first rows have unfinished indicators
COST = 0.005  # round-trip fee, 0.25% per side

TP_MULTS = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
HORIZONS = [48, 96, 192, 384]  # 12 h, 24 h, 48 h, 96 h of 15-minute candles


def main():
    df = build_features(load_metatrader_csv(DATA_FILE))
    df = df.iloc[WARMUP_ROWS:]
    df = df[df["episode"] < CUT_EPISODE].copy()
    print(f"{len(df):,} pre-test candles\n")

    rows = []
    for tp in TP_MULTS:
        for bars in HORIZONS:
            # TODO (you): the two lines you wrote in the REPL loop
            df = apply_triple_barrier(df, vol_col="atr_14", tp_mult=tp, sl_mult=tp/2, max_bars=bars)
            share = df["target_tbm"].mean()  # the same expression you printed above
            tp_pct = (tp * df["atr_14"] / df["close"]).median()  # take profit as a share of price
            sl_pct = tp_pct / 2
            need = (sl_pct + COST) / (tp_pct + sl_pct)  # break-even win rate
            gap = need - share
            print(tp, bars, round(share, 3), round(need, 3), round(gap, 3))
            rows.append({"tp_atr": tp, "bars": bars, "tp_pct": tp_pct, "share": share, "need": need, "gap": gap})

    table = pd.DataFrame(rows).sort_values("gap")
    print("\nSmallest gap first:")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
