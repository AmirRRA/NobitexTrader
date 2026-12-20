"""
RC3, roadmap 6.6c step 4: which group of broken features kills the signals?

Step 2: the same model on the same candles gives 14.9 signals/day with the training features
(a) and 1.7 with the live ones (b). Step 3 found four groups of live features that differ from
training. Here we start from the live features and put back the training values of one group
at a time. The group that brings the signals back is the one that broke the bot.

Run from the repo root (instant once data/rc3_live_features.csv exists):
    python src/analysis/rc3_ablation.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from analysis.rc3_data import (  # noqa: E402
    TEST_FIRST_EPISODE,
    load_deployed_model,
    load_raw_candles,
    load_training_features,
    replay_live_features,
)

THRESHOLD = 0.65  # the paper bot's threshold (run A)


def signals_per_day(model, features, columns, n_days):
    """Your step 1 code as a function: P(profit) for every candle, then signals per day."""
    proba = model.predict_proba(features[columns])[:, 1]
    return (proba >= THRESHOLD).sum() / n_days


def main():
    model, columns = load_deployed_model()
    training = load_training_features()
    test = training[training["episode"] >= TEST_FIRST_EPISODE]
    live = replay_live_features(test, load_raw_candles(), columns)
    train = test.set_index("datetime").loc[live.index, columns]
    n_days = pd.Series(live.index.date).nunique()

    groups = {
        "gap": ["candles_since_gap", "gap_distance_norm"],
        "calendar": ["hour", "day_of_week", "is_weekend"],
        "div_values": [
            "div_strength_ratio",
            "div_rsi_slope",
            "div_price_slope_atr_norm",
        ],
        "div_flags": [c for c in columns if "_div_lag_" in c],
    }
    # Each scenario: the columns that get their training value back. The first and the last
    # are sanity checks: they must reproduce step 2's (b) and (a).
    scenarios = {"none (live as run)": []}
    scenarios.update({f"fix {name}": cols for name, cols in groups.items()})
    scenarios["fix all four groups"] = [c for cols in groups.values() for c in cols]
    scenarios["all 45 (training)"] = list(columns)

    base = signals_per_day(model, live, columns, n_days)
    full = signals_per_day(model, train, columns, n_days)
    print(f"{n_days} days, live {base:.1f}/day, training {full:.1f}/day\n")

    rows = []
    for name, cols in scenarios.items():
        fixed = live.copy()
        fixed[cols] = train[cols]
        per_day = signals_per_day(model, fixed, columns, n_days)

        # (0 = no help, 1 = all the way back to the training count)
        recovered = (per_day - base) / (full - base)

        rows.append(
            {
                "scenario": name,
                "n_cols": len(cols),
                "per_day": per_day,
                "recovered": recovered,
            }
        )

    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # Step 4b: the other direction. Start from the training features (a) and break ONE group
    # at a time by putting back its live values. Which single breakage alone kills the signals?
    print("\nStep 4b: break one group at a time")
    rows = []
    names = []
    for name, cols in scenarios.items():
        names.append(name)
        fixed = train.copy()
        fixed[cols] = live[cols]
        per_day = signals_per_day(model, fixed, columns, n_days)

        #         (0 = still at the training count, 1 = all the way down to the live count)
        lost = (full - per_day) / (full - base) # ((full - base) - (per_day - base)) / (full - base)

        rows.append(
            {
                "scenario": name,
                "n_cols": len(cols),
                "per_day": per_day,
                "lost": lost,
            }
        )

    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(pd.Series(model.feature_importances_, index=columns).sort_values())

if __name__ == "__main__":
    main()