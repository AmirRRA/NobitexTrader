"""
Roadmap 6.2 / 6.5b: does the best label of label_candidates.py also win in other periods?

One validation period holds only about 25 separate trades, too few to choose a label. Walk-forward
uses several periods: the second half of the pre-test candles is cut into FOLDS blocks, and each
block is judged by a model that has seen only the candles before it.

  fold 0: [======= past =======][block]
  fold 1: [========== past ==========][block]
  fold 2: [============= past =============][block]

For each label and each fold:
  random, model, need = the three win rates of label_candidates.py
  skill  = how far the model is above random entry in the same block
  profit = how far the model is above the break-even win rate

Early stopping uses the end of the past, never the block that judges the model (label_candidates.py
used the same candles for both, so its numbers are slightly optimistic).
The test candles (episode >= CUT_EPISODE) are not used.

Run from the repo root:
    python src/analysis/label_walk_forward.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from analysis.label_candidates import (  # noqa: E402
    CANDIDATES,
    COST,
    TOP_SHARE,
    load_pretest,
    separate_trades,
    train_model,
)
from feature_engeneering import remove_Non_stationary_columns  # noqa: E402
from trade import apply_triple_barrier  # noqa: E402

FOLDS = 5
FIRST_PAST_SHARE = 0.5  # the first model learns from the first half
STOP_SHARE = 0.15  # the end of the past, used only for early stopping


def train_on_past(X_past, y_past, horizon):
    stop_start = int(len(X_past) * (1 - STOP_SHARE))
    return train_model(
        X_past.iloc[: stop_start - horizon],
        y_past.iloc[: stop_start - horizon],
        X_past.iloc[stop_start:],
        y_past.iloc[stop_start:],
    )


def break_even_win_rate(chosen, tp):
    tp_pct = (tp * chosen["atr_14"] / chosen["close"]).median()
    sl_pct = tp_pct / 2
    return (sl_pct + COST) / (tp_pct + sl_pct)


def main():
    prices = load_pretest()
    rows = []

    for tp, horizon in CANDIDATES:
        prices = apply_triple_barrier(prices, vol_col="atr_14", tp_mult=tp, sl_mult=tp / 2, max_bars=horizon)
        data = remove_Non_stationary_columns(prices).fillna(0)
        data = data.iloc[: len(data) - horizon]  # the last labels are unfinished: no candles after them
        X, y = data.drop(columns=["target_tbm", "episode"]), data["target_tbm"]

        first_past = int(len(data) * FIRST_PAST_SHARE)  # candles before block 0
        block = (len(data) - first_past) // FOLDS  # candles in each block

        for fold in range(FOLDS):
            # TODO 1 (you): where does this block start, and where does it end?
            val_start = first_past + fold * block
            val_end = val_start + block

            # TODO 2 (you): past = all candles before the block, minus the purge. val = the block.
            X_past, y_past =  X.iloc[: val_start - horizon], y.iloc[: val_start - horizon]
            X_val, y_val = X.iloc[val_start : val_end], y.iloc[val_start : val_end]

            model = train_on_past(X_past, y_past, horizon)
            proba = pd.Series(model.predict_proba(X_val)[:, 1], index=X_val.index)
            picked = proba >= proba.quantile(1 - TOP_SHARE)  # True on the candles the model likes best

            # TODO 3 (you): the two win rates, as in label_candidates.py
            random = y_val.mean()
            model_win = y_val[picked].mean()
            need = break_even_win_rate(prices.loc[picked.index[picked]], tp)

            # TODO 4 (you): distance of the model from random entry, and from break-even
            skill = model_win - random
            profit = model_win - need

            rows.append(
                {
                    "tp_atr": tp,
                    "fold": fold,
                    "from": str(prices["datetime"].iloc[val_start])[:10],
                    "random": random,
                    "model": model_win,
                    "need": need,
                    "skill": skill,
                    "profit": profit,
                    "separate": separate_trades(picked, horizon),
                }
            )

    table = pd.DataFrame(rows)
    print()
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    summary = table.groupby("tp_atr").agg(
        skill=("skill", "mean"),
        profit=("profit", "mean"),
        folds_with_skill=("skill", lambda s: int((s > 0).sum())),
        folds_with_profit=("profit", lambda s: int((s > 0).sum())),
        separate=("separate", "sum"),
    )
    print(f"\nAverage over {FOLDS} folds:")
    print(summary.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
