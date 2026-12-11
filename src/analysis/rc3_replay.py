"""
RC3 replay (roadmap 6.6c): the same model on the same test candles, fed two ways:
  (a) training features: the rows the model was trained/evaluated on (final_dataset.csv)
  (b) live features: what the paper bot's v0 code computed from its last 300 candles
Only the features differ, so any difference in predictions is the serving skew (RC3).

Run from the repo root:
    python src/analysis/rc3_replay.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from analysis.rc3_data import (  # noqa: E402
    TEST_FIRST_EPISODE,
    load_deployed_model,
    load_raw_candles,
    load_training_features,
    v0_live_features,
)

THRESHOLD = 0.65  # the paper bot's threshold (run A)
WINDOW = 300  # candles the bot fetched per cycle


def main():
    model, columns = load_deployed_model()
    training = load_training_features()
    test = training[training["episode"] >= TEST_FIRST_EPISODE]
    candles = load_raw_candles()
    print(f"Test rows: {len(test):,}  {test['datetime'].iloc[0]} .. {test['datetime'].iloc[-1]}")
    print(f"Raw candles: {len(candles):,}")

    # Step 1 (you): probabilities from the training features (a)

    # Step 2 (you): probabilities from the live features (b), replaying the bot bar by bar


if __name__ == "__main__":
    main()
