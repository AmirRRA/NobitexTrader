import time
import logging
import requests
from pandas import DataFrame, to_datetime, to_numeric

logger = logging.getLogger(__name__)

# Nobitex asks bots to identify themselves (apidocs.nobitex.ir, changelog Tir 1405)
HEADERS = {"User-Agent": "TraderBot/NobitexTrader-1.0"}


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
            response = requests.get(self.base_url, params=params, headers=HEADERS, timeout=10)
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
