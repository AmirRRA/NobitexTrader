"""
Do the training data (MetaTrader export) and the live data (Nobitex candles) come from
the same market, and on what clock? (post-mortem RC3, roadmap 6.6b)

Method: correlate 15m log returns of the two sources over clock shifts of -8 h..+8 h.
Returns, not prices: two trending price series correlate at almost any shift, while
15m returns have almost no autocorrelation, so their correlation peaks only at the
true clock offset. At that offset, compare closes directly.

Run from the repo root:
    python src/analysis/align_sources.py [metatrader_csv] [nobitex_csv]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from features import load_metatrader_csv  # noqa: E402

METATRADER_CSV = "data/USDTIRT/meta-trader/USDTIRT-15.csv"
NOBITEX_CSV = "data/history_USDTIRT_15.csv"  # from the rar: data/history_USDTIRT_15.csv
STEP = pd.Timedelta("15min")
MAX_SHIFT_STEPS = 32  # 32 x 15 min = 8 h


def load_metatrader_close(path) -> pd.Series:
    """Close prices indexed by the export's own (naive) clock."""
    candles = load_metatrader_csv(path)
    return candles.set_index("datetime")["close"]


def load_nobitex_close(path) -> pd.Series:
    """Close prices indexed by UTC, taken from the unix `timestamp` column.

    The file also has `gregorian_date`, a local-time rendering of the same instant;
    the unix timestamp is the unambiguous one.
    """
    raw = pd.read_csv(path, encoding="utf-8-sig")
    index = pd.to_datetime(raw["timestamp"], unit="s")  # naive UTC
    return pd.Series(raw["close"].to_numpy(), index=index, name="close").sort_index()


def log_returns(close: pd.Series) -> pd.Series:
    """15m log returns; a return is kept only if the previous candle is exactly 15 min earlier."""
    returns = np.log(close).diff()
    contiguous = close.index.to_series().diff() == STEP
    return returns[contiguous]


def shift_table(mt_returns: pd.Series, nobitex_returns: pd.Series) -> pd.DataFrame:
    """Correlation for each shift; shift = hours to add to the Nobitex UTC clock to reach the export clock."""
    rows = []
    for k in range(-MAX_SHIFT_STEPS, MAX_SHIFT_STEPS + 1):
        shifted = nobitex_returns.shift(k, freq=STEP)
        common = mt_returns.index.intersection(shifted.index)
        rows.append(
            {
                "shift_h": k * STEP / pd.Timedelta("1h"),
                "overlap": len(common),
                "corr": mt_returns.corr(shifted),
            }
        )
    return pd.DataFrame(rows)


def main(metatrader_csv=METATRADER_CSV, nobitex_csv=NOBITEX_CSV):
    mt_close = load_metatrader_close(metatrader_csv)
    nb_close = load_nobitex_close(nobitex_csv)
    print(f"MetaTrader: {len(mt_close):,} candles, {mt_close.index[0]} .. {mt_close.index[-1]} (export clock)")
    print(f"Nobitex:    {len(nb_close):,} candles, {nb_close.index[0]} .. {nb_close.index[-1]} (UTC)")

    table = shift_table(log_returns(mt_close), log_returns(nb_close))
    best = table.loc[table["corr"].idxmax()]
    second = table.drop(index=table["corr"].idxmax())["corr"].abs().max()

    print("\nReturn correlation by shift (every 1 h, plus the best shift):")
    hourly = table[(table["shift_h"] % 1 == 0) | (table.index == best.name)]
    print(hourly.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\nBest shift: {best['shift_h']:+.2f} h, corr {best['corr']:.4f} over {int(best['overlap'])} returns")
    print(f"Largest |corr| at any other shift: {second:.4f}")

    shifted_close = nb_close.shift(int(round(best["shift_h"] * 4)), freq=STEP)
    joined = pd.concat({"mt": mt_close, "nobitex": shifted_close}, axis=1, join="inner")
    same = (joined["mt"] == joined["nobitex"]).mean()
    rel_diff = (joined["mt"] / joined["nobitex"] - 1).abs()
    print(f"\nCloses at the best shift: {len(joined)} common candles, {same:.2%} identical")
    print(f"|relative difference|: median {rel_diff.median():.5%}, max {rel_diff.max():.5%}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
