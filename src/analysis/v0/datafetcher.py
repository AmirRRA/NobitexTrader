# Frozen copy of live_trade/datafetcher.py at tag v0-as-run (what the paper bot fetched and pre-processed).
# Do not edit: src/analysis uses _add_base_features to reproduce the paper bot. No network call is made here.
import time
import logging
import requests
from pandas import DataFrame, to_datetime, to_numeric
from numpy import nan, where, log

logger = logging.getLogger(__name__)


class DataFetcher:
    def __init__(self, symbol="USDTIRT", timeframe="15m"):
        self.symbol = symbol
        self.timeframe = timeframe.lower()
        self.base_url = "https://apiv2.nobitex.ir/market/udf/history"

        # Mapping standard timeframes to a format understandable to Nobitex
        self.resolution_map = {
            "1m": "1",
            "5m": "5",
            "15m": "15",
            "30m": "30",
            "1h": "60",
            "3h": "180",
            "4h": "240",
            "6h": "360",
            "12h": "720",
            "1d": "D",
            "2d": "2D",
            "3d": "3D",
        }

        if self.timeframe not in self.resolution_map:
            raise ValueError(
                f"Invalid timeframe! Supported timeframes are: {list(self.resolution_map.keys())}"
            )

        self.resolution = self.resolution_map[self.timeframe]

    def _add_base_features(
        self, df: DataFrame, use_log_returns: bool = True
    ) -> DataFrame:
        """
        محاسبه ویژگی‌های پایه (کندل، بازدهی و ...) روی دیتافریم
        """
        # در صورت نیاز به حذف volume (طبق کد اصلی شما):
        if "volume" in df.columns:
            df = df.drop(columns=["volume"])

        # Add candle structure
        df["body"] = df["close"] - df["open"]
        df["range"] = df["high"] - df["low"]
        df["upper_shadow"] = df["high"] - df[["open", "close"]].max(axis=1)
        df["lower_shadow"] = df[["open", "close"]].min(axis=1) - df["low"]

        total_shadow = df["upper_shadow"] + df["lower_shadow"]
        df["shadow_imbalance"] = where(
            total_shadow == 0,
            0,
            (df["upper_shadow"] - df["lower_shadow"]) / total_shadow,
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

        # ردیف‌های اول که به دلیل shift و rolling مقدار NaN گرفته‌اند را حذف می‌کنیم
        # چون در حالت لایو ۵۰۰ کندل می‌گیریم، حذف ۲۰-۳۰ کندل اول مشکلی برای کندل آخر (لایو) ایجاد نمی‌کند
        df = df.dropna().reset_index(drop=True)
        return df

    def fetch_recent_candles(self, limit=500) -> DataFrame:
        """
        Get recent candles from the Nobitex API using countback.
        Nobitex returns a maximum of 500 candles per request.
        """
        if limit > 500:
            logging.warning(
                "API limit is 500 candles per request. Capping limit to 500."
            )
            limit = 500

        to_timestamp = int(time.time())

        params = {
            "symbol": self.symbol,
            "resolution": self.resolution,
            "to": to_timestamp,
            "countback": limit,
        }

        try:
            logging.info(
                f"Fetching {limit} candles for {self.symbol} ({self.timeframe}) from Nobitex..."
            )
            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()

            if data.get("s") == "ok":
                df = DataFrame(
                    {
                        "timestamp": data["t"],
                        "open": data["o"],
                        "high": data["h"],
                        "low": data["l"],
                        "close": data["c"],
                        "volume": data["v"],
                    }
                )

                df["datetime"] = to_datetime(df["timestamp"], unit="s", utc=True)
                df["datetime"] = (
                    df["datetime"].dt.tz_convert("Asia/Tehran").dt.tz_localize(None)
                )

                numeric_cols = ["open", "high", "low", "close", "volume"]
                df[numeric_cols] = df[numeric_cols].apply(to_numeric)

                df = self._add_base_features(df)

                logging.info(f"Successfully fetched {len(df)} candles.")
                return df

            elif data.get("s") == "no_data":
                logging.warning(
                    f"No data available for {self.symbol} in the requested period."
                )
                return DataFrame()

            else:
                errmsg = data.get("errmsg", "Unknown error")
                logging.error(f"Nobitex API Error: {errmsg}")
                return DataFrame()

        except requests.exceptions.RequestException as e:
            logging.error(f"Network error while connecting to Nobitex: {e}")
            return DataFrame()


# Independent test code for DataFetcher
if __name__ == "__main__":
    fetcher = DataFetcher()
    df = fetcher.fetch_recent_candles(limit=10)

    if not df.empty:
        print("\nSample received dataframe:")
        print(df)
    else:
        print("\nData reception failed.")
