"""
RC3, roadmap 6.6c step 3: which features does the live bot compute differently from training?

Step 2 showed the same model on the same candles gives 14.9 signals/day with the training
features and 1.7 with the live ones. Here every one of the 45 columns is compared, candle by
candle, between (a) training and (b) live, to find which features cause it.

Run from the repo root (the first run replays the bot, about 20 min; later runs are instant):
    python src/analysis/rc3_features.py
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
    replay_live_features,
)


def main():
    _, columns = load_deployed_model()
    training = load_training_features()
    test = training[training["episode"] >= TEST_FIRST_EPISODE]
    # (b) live features, cached after the first run; (a) training features on the same candles
    live = replay_live_features(test, load_raw_candles(), columns)
    train = test.set_index("datetime").loc[live.index, columns]
    print(f"Comparing {len(live):,} candles x {len(columns)} features\n")

    rows = []
    for col in columns:
        # this feature, one number per candle: training version (a), live version (b)
        a = train[col].to_numpy()
        b = live[col].to_numpy()

        # TODO 1 (you): share of candles where a and b are equal (a float from 0 to 1)
        same = np.isclose(a, b).mean()

        # TODO 2 (you): correlation between a and b (1 = they move together, 0 = unrelated)
        corr = np.corrcoef(a, b)[0, 1]

        # TODO 3 (you): share of candles where the training value (a) is missing
        train_nan = pd.isna(a).mean()

        live_all_zero = bool((b == 0).all())
        rows.append(
            {"feature": col, "same": same, "corr": corr, "live_all_zero": live_all_zero, "train_nan": train_nan}
        )

    table = pd.DataFrame(rows).sort_values("same")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
