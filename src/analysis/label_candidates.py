"""
Roadmap 6.2 step 3: can the model close the gap for the finalist labels?

Finalists: the smallest gaps of label_grid.py at a horizon of 192 candles. 384 is out, because
validation holds only about 20 separate trades of that length. The stop loss is half the take profit.

For each finalist one model is trained on train and judged on validation:
  random = win rate of all validation candles (no skill, but the same market and the same trend)
  model  = win rate of the candles the model likes best (top TOP_SHARE by probability)
  need   = win rate that breaks even after fees, on those same candles

  model > random  -> the model has skill
  model > need    -> the skill also pays the fees

The model settings are the ones in main.py for every label, so only the label changes between rows.
The test candles (episode >= CUT_EPISODE) are not used.

Run from the repo root:
    python src/analysis/label_candidates.py
"""

import sys
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier, early_stopping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from feature_engeneering import remove_Non_stationary_columns  # noqa: E402
from features import build_features, load_metatrader_csv  # noqa: E402
from trade import apply_triple_barrier  # noqa: E402

DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "USDTIRT" / "meta-trader" / "USDTIRT-15.csv"
CUT_EPISODE = 7  # as main.py: episodes 7+ are the test set
WARMUP_ROWS = 250  # as main.py: the first rows have unfinished indicators
VAL_SHARE = 0.2  # as main.py: the last 20% of the pre-test candles
COST = 0.005  # round-trip fee, 0.25% per side
TOP_SHARE = 0.10  # the model "trades" the 10% of validation candles it likes best

CANDIDATES = [(6.0, 192), (8.0, 192), (10.0, 192)]  # (take profit in ATR, horizon in candles)

LGBM_PARAMS = {  # as main.py; tuned for the old label, re-tuned later for the finalists
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.06270655526709491,
    "num_leaves": 77,
    "max_depth": 10,
    "min_child_samples": 384,
    "subsample": 0.6113134952924906,
    "colsample_bytree": 0.9337838808862635,
    "reg_alpha": 5.0144779552362745e-05,
    "reg_lambda": 9.41349323545124e-05,
    "n_estimators": 1000,
    "random_state": 42,
    "verbosity": -1,
}


def load_pretest():
    df = build_features(load_metatrader_csv(DATA_FILE))
    df = df.iloc[WARMUP_ROWS:]
    return df[df["episode"] < CUT_EPISODE].reset_index(drop=True)


def train_model(X_train, y_train, X_val, y_val):
    weight = (y_train == 0).sum() / (y_train == 1).sum()  # label 1 is the rarer class
    model = LGBMClassifier(**LGBM_PARAMS, scale_pos_weight=weight)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[early_stopping(50, verbose=False)])
    return model


def separate_trades(picked, horizon):
    """How many of the picked candles fit one after the other, if each trade lasts `horizon` candles."""
    count, free_from = 0, 0
    for i, is_picked in enumerate(picked):
        if is_picked and i >= free_from:
            count += 1
            free_from = i + horizon
    return count


def main():
    prices = load_pretest()
    n_val = int(len(prices) * VAL_SHARE)
    rows = []

    for tp, horizon in CANDIDATES:
        # 1. Label every pre-test candle with this take profit and horizon
        prices = apply_triple_barrier(prices, vol_col="atr_14", tp_mult=tp, sl_mult=tp / 2, max_bars=horizon)

        # 2. Split in time order. The last `purge` candles before each boundary are dropped,
        #    because their labels look into the candles after the boundary.
        # TODO 1 (you): how many candles does a label of this row look ahead?
        purge = ...

        data = remove_Non_stationary_columns(prices).fillna(0)
        X, y = data.drop(columns=["target_tbm", "episode"]), data["target_tbm"]
        val_start = len(data) - n_val
        X_train, y_train = X.iloc[: val_start - purge], y.iloc[: val_start - purge]
        X_val, y_val = X.iloc[val_start : len(data) - purge], y.iloc[val_start : len(data) - purge]

        # 3. Train, then pick the validation candles with the highest probability of a win
        model = train_model(X_train, y_train, X_val, y_val)
        proba = pd.Series(model.predict_proba(X_val)[:, 1], index=X_val.index)
        picked = proba >= proba.quantile(1 - TOP_SHARE)  # True on the candles the model likes best

        # 4. Win rates. y_val holds 1 (win) or 0 for every validation candle.
        # TODO 2 (you): win rate of all validation candles
        random = ...
        # TODO 3 (you): win rate of only the picked candles (picked is a True / False mask)
        model_win = ...

        # 5. Break-even win rate on the picked candles, as in label_grid.py
        chosen = prices.loc[picked.index[picked]]
        tp_pct = (tp * chosen["atr_14"] / chosen["close"]).median()
        sl_pct = tp_pct / 2
        need = (sl_pct + COST) / (tp_pct + sl_pct)

        rows.append(
            {
                "tp_atr": tp,
                "bars": horizon,
                "random": random,
                "model": model_win,
                "need": need,
                "picked": int(picked.sum()),
                "separate": separate_trades(picked, horizon),
            }
        )

    print()
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
