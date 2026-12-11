# Frozen copy of src/feature_engeneering.py at tag v0-as-run (the code the deployed model was trained with).
# Do not edit: src/analysis uses it to reproduce the paper bot.
from os import makedirs
from pathlib import Path

from numpy import tanh, nan
from pandas import DataFrame, Timedelta, concat, to_datetime, Series


def process_episodes(
    df: DataFrame, timeframe="15min", split_thresh="1D", out_dir="episodes"
) -> DataFrame:
    """
    Split data into episodes based on large gaps, resample to timeframe,
    forward-fill small gaps, and add time + gap tracking features.

    Parameters:
    -----------
    df : pd.DataFrame
        Must have 'datetime' column and OHLC columns
    timeframe : str
        Resampling frequency (e.g., "15min", "1H")
    split_thresh : str
        Threshold for splitting episodes (e.g., "1D")
    out_dir : str
        Directory to save episode CSVs

    Returns:
    --------
    pd.DataFrame
        Combined dataframe with all episodes
    """
    # Create output directory
    makedirs(out_dir, exist_ok=True)

    # Ensure datetime is parsed and sorted
    df = df.copy()
    df["datetime"] = to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    # Calculate time differences
    time_diffs = df["datetime"].diff()

    # Mark large gaps for episode splitting
    is_split = time_diffs > Timedelta(split_thresh)
    df["episode"] = is_split.cumsum()

    # Process each episode
    processed_episodes = []

    for ep_id, ep_group in df.groupby("episode"):
        # Set datetime as index for resampling
        ep_df = ep_group.set_index("datetime")

        # Resample to desired timeframe
        ep_df = ep_df.resample(timeframe).asfreq()

        # Track which rows were missing BEFORE filling
        was_missing = ep_df["close"].isna()

        # Forward-fill close prices for small gaps
        ep_df["close"] = ep_df["close"].ffill()

        # Fill OHLC from close where missing
        for col in ["open", "high", "low"]:
            ep_df[col] = ep_df[col].fillna(ep_df["close"])

        # Fill volume with 0
        if "volume" in ep_df.columns:
            ep_df["volume"] = ep_df["volume"].fillna(0)

        # Reset index to access datetime column
        ep_df = ep_df.reset_index()

        # Add gap tracking features (vectorized)
        ep_df["was_missing"] = was_missing.values

        # Calculate candles since last gap (vectorized approach)
        gap_mask = ep_df["was_missing"].astype(int)
        gap_cumsum = gap_mask.cumsum()
        ep_df["candles_since_gap"] = ep_df.groupby(gap_cumsum).cumcount()

        # Normalize gap distance with tanh
        ep_df["gap_distance_norm"] = tanh(ep_df["candles_since_gap"] / 100.0)

        # Add time features
        ep_df["hour"] = ep_df["datetime"].dt.hour
        ep_df["day_of_week"] = ep_df["datetime"].dt.dayofweek
        ep_df["is_weekend"] = (ep_df["day_of_week"] >= 5).astype(int)

        # Add episode column
        ep_df["episode"] = ep_id

        # Save episode
        ep_df.to_csv(f"{out_dir}/episode_{ep_id}.csv", index=False)
        processed_episodes.append(ep_df)

    # Combine all episodes
    result = concat(processed_episodes, ignore_index=True)
    return result


def save_final_output(df, output_dir="data", filename="final_dataset.csv"):
    """
    Save final processed dataframe to CSV, removing old output if exists.

    Args:
        df: Processed dataframe
        output_dir: Directory to save output (default: 'data')
        filename: Output filename (default: 'final_dataset.csv')
    """
    # Create output directory if not exists
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Full file path
    file_path = output_path / filename

    # Remove old file if exists
    if file_path.exists():
        file_path.unlink()

    # Save new file
    df.to_csv(file_path, index=False)
    print(f"📊 Number of candles: {len(df):,}")

    return file_path


def add_advanced_divergence_features(df: DataFrame) -> DataFrame:
    """
    This function adds advanced pivot and divergence-based features to the dataframe.
    This function should be called after identifying initial pivots and divergences.

    Added features:
    - candles_since_prev_low/high: Number of candles since the last pivot low/high.
    - div_price_slope: Slope of the divergence line on the price chart.
    - div_rsi_slope: Slope of the divergence line on the RSI chart.
    - div_strength_ratio: Ratio of the RSI slope to the price slope (a measure of the strength of the divergence).
    - pivot_prominence: The prominence or importance of a pivot relative to the long-term moving average.
    """
    print("Adding advanced pivot and divergence features...")

    df["candles_since_prev_low"] = (
        Series(df.index, index=df.index) - df["prev_pivot_low_idx"]
    )
    df["candles_since_prev_high"] = (
        Series(df.index, index=df.index) - df["prev_pivot_high_idx"]
    )

    df["div_price_slope"] = nan
    df["div_rsi_slope"] = nan
    df["div_strength_ratio"] = nan
    df["div_price_slope_atr_norm"] = nan

    bull_div_mask = (df["total_reg_bullish_divs"] > 0) | (
        df["total_hidden_bullish_divs"] > 0
    )
    bear_div_mask = (df["total_reg_bearish_divs"] > 0) | (
        df["total_hidden_bearish_divs"] > 0
    )

    if bull_div_mask.any():
        delta_t = (
            df.loc[bull_div_mask].index - df.loc[bull_div_mask, "prev_pivot_low_idx"]
        )
        delta_t = delta_t.replace(0, 1e-9)

        price_delta = (
            df.loc[bull_div_mask, "pivot_low_val"]
            - df.loc[bull_div_mask, "prev_pivot_low_val"]
        )
        rsi_delta = (
            df.loc[bull_div_mask, "pivot_rsi_low_val"]
            - df.loc[bull_div_mask, "prev_pivot_rsi_low_val"]
        )

        df.loc[bull_div_mask, "div_price_slope"] = price_delta / delta_t
        df.loc[bull_div_mask, "div_rsi_slope"] = rsi_delta / delta_t
        atr_current = df.loc[bull_div_mask, "atr_14"].replace(0, 1e-9)
        df.loc[bull_div_mask, "div_price_slope_atr_norm"] = price_delta / (
            atr_current * delta_t
        )

    if bear_div_mask.any():
        delta_t = (
            df.loc[bear_div_mask].index - df.loc[bear_div_mask, "prev_pivot_high_idx"]
        )
        delta_t = delta_t.replace(0, 1e-9)

        price_delta = (
            df.loc[bear_div_mask, "pivot_high_val"]
            - df.loc[bear_div_mask, "prev_pivot_high_val"]
        )
        rsi_delta = (
            df.loc[bear_div_mask, "pivot_rsi_high_val"]
            - df.loc[bear_div_mask, "prev_pivot_rsi_high_val"]
        )

        df.loc[bear_div_mask, "div_price_slope"] = price_delta / delta_t
        df.loc[bear_div_mask, "div_rsi_slope"] = rsi_delta / delta_t
        atr_current = df.loc[bear_div_mask, "atr_14"].replace(0, 1e-9)
        df.loc[bear_div_mask, "div_price_slope_atr_norm"] = price_delta / (
            atr_current * delta_t
        )

    price_slope_no_zero = df["div_price_slope"].replace(0, 1e-9)
    df["div_strength_ratio"] = df["div_rsi_slope"] / price_slope_no_zero

    # --- 3. Pivot's Prominence Feature ---
    df["pivot_prominence"] = nan
    high_pivots = df["is_pivot_high"]
    low_pivots = df["is_pivot_low"]

    df.loc[high_pivots, "pivot_prominence"] = (
        df.loc[high_pivots, "pivot_high_val"] - df.loc[high_pivots, "ema_200"]
    ) / df.loc[high_pivots, "ema_200"]

    df.loc[low_pivots, "pivot_prominence"] = (
        df.loc[low_pivots, "pivot_low_val"] - df.loc[low_pivots, "ema_200"]
    ) / df.loc[low_pivots, "ema_200"]

    print("Advanced features added successfully.")
    return df


def fix_data_leakage(df: DataFrame, right_bars: int):
    """
    Shifting forward-looking features to prevent data leaks.
    """
    columns_to_shift = [
        "is_pivot_high",
        "pivot_high_val",
        "is_pivot_low",
        "pivot_low_val",
        "is_pivot_rsi_high",
        "pivot_rsi_high_val",
        "is_pivot_rsi_low",
        "pivot_rsi_low_val",
        "prev_pivot_low_idx",
        "prev_pivot_low_val",
        "prev_pivot_rsi_low_val",
        "prev_pivot_high_idx",
        "prev_pivot_high_val",
        "prev_pivot_rsi_high_val",
        "reg_bullish_div_lag_1",
        "hidden_bullish_div_lag_1",
        "reg_bearish_div_lag_1",
        "hidden_bearish_div_lag_1",
        "reg_bullish_div_lag_2",
        "hidden_bullish_div_lag_2",
        "reg_bearish_div_lag_2",
        "hidden_bearish_div_lag_2",
        "reg_bullish_div_lag_3",
        "hidden_bullish_div_lag_3",
        "reg_bearish_div_lag_3",
        "hidden_bearish_div_lag_3",
        "reg_bullish_div_lag_4",
        "hidden_bullish_div_lag_4",
        "reg_bearish_div_lag_4",
        "hidden_bearish_div_lag_4",
        "reg_bullish_div_lag_5",
        "hidden_bullish_div_lag_5",
        "reg_bearish_div_lag_5",
        "hidden_bearish_div_lag_5",
        "total_reg_bullish_divs",
        "total_hidden_bullish_divs",
        "total_reg_bearish_divs",
        "total_hidden_bearish_divs",
        "candles_since_prev_low",
        "candles_since_prev_high",
        "div_price_slope",
        "div_rsi_slope",
        "div_strength_ratio",
        "pivot_prominence",
    ]

    existing_cols_to_shift = [col for col in columns_to_shift if col in df.columns]
    df[existing_cols_to_shift] = df[existing_cols_to_shift].shift(right_bars)

    return df


def remove_Non_stationary_columns(df: DataFrame):
    columns_to_drop_from_features = [
        "datetime",
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "ema_9",
        "ema_21",
        "ema_50",
        "ema_200",
        "atr_14",
        "body",
        "range",
        "upper_shadow",
        "lower_shadow",
        "ema_9_minus_21",
        "div_price_slope",
        "pivot_high_val",
        "pivot_low_val",
        "pivot_rsi_high_val",
        "pivot_rsi_low_val",
        "prev_pivot_low_idx",
        "prev_pivot_high_idx",
        "prev_pivot_low_val",
        "prev_pivot_rsi_low_val",
        "prev_pivot_high_val",
        "prev_pivot_rsi_high_val",
        "is_pivot_high",
        "is_pivot_low",
        "is_pivot_rsi_high",
        "is_pivot_rsi_low",
        "total_reg_bullish_divs",
        "total_hidden_bullish_divs",
        "total_reg_bearish_divs",
        "total_hidden_bearish_divs",

        "candles_since_prev_low",
        "candles_since_prev_high",
        "pivot_prominence",
    ]

    cols_to_drop = [c for c in columns_to_drop_from_features if c in df.columns]

    return df.drop(columns=cols_to_drop)
