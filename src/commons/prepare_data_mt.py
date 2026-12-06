from pandas import read_csv, to_datetime
from numpy import log, nan, where


def prepare_raw_data(
    input_filepath: str, output_filepath: str, use_log_returns: bool = True
) -> None:
    """
    Prepare metatrader data with returns calculation

    Args:
        input_filepath: Path to raw MT data
        output_filepath: Path to save processed data
        use_log_returns: If True, use log returns; if False, use simple returns
    """
    print("Converting date and time...")
    col_names = ["date", "time", "open", "high", "low", "close", "volume"]
    df = read_csv(input_filepath, header=None, names=col_names)

    df["datetime_str"] = df["date"] + " " + df["time"]

    df["datetime"] = to_datetime(df["datetime_str"], format="%Y.%m.%d %H:%M")
    df["timestamp"] = df["datetime"].astype("int64") // 10**6
    df.drop(columns=["date", "time", "datetime_str"], inplace=True)

    df.sort_values(by="timestamp", ascending=True, inplace=True)
    df.reset_index(drop=True, inplace=True)

    # remove volume
    df.drop(columns=["volume"], inplace=True)

    # Add candle structure
    df["body"] = df["close"] - df["open"]
    df["range"] = df["high"] - df["low"]
    df["upper_shadow"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_shadow"] = df[["open", "close"]].min(axis=1) - df["low"]
    total_shadow = df["upper_shadow"] + df["lower_shadow"]
    df["shadow_imbalance"] = where(
        total_shadow == 0, 0, (df["upper_shadow"] - df["lower_shadow"]) / total_shadow
    )
    df["body_to_range_ratio"] = df["body"] / df["range"].replace(0, nan)
    rolling_mean_24 = df["close"].rolling(window=24).mean()
    rolling_std_24 = df["close"].rolling(window=24).std()
    df["zscore_price_24"] = (df["close"] - rolling_mean_24) / rolling_std_24
    df["price_slope_4"] = (df["close"] - df["close"].shift(4)) / 4
    df["price_slope_12"] = (df["close"] - df["close"].shift(12)) / 12
    df["curvature_price"] = df["close"].diff().diff()

    if use_log_returns:
        df["log_return_1"] = log(df["close"] / df["close"].shift(1))
        df["log_return_4"] = log(df["close"] / df["close"].shift(4))
        df["log_return_12"] = log(df["close"] / df["close"].shift(12))
        df["log_return_24"] = log(df["close"] / df["close"].shift(24))

    df = df.dropna()
    df.to_csv(output_filepath, index=False)
    return df
