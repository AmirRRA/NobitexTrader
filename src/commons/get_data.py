import requests
import pandas as pd
import jdatetime
import time
import sys
from pathlib import Path

# Setup setting
API_URL = "https://apiv2.nobitex.ir/market/udf/history"
SYMBOL = "USDTIRT"
RESOLUTION = "15"  # Time frame
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATA_DIR.mkdir(exist_ok=True)
# The file name carries the downloaded date range, so a new download never overwrites an older one
OUTPUT_PREFIX = f"history_{SYMBOL}_{RESOLUTION}"
# Nobitex asks bots to identify themselves (apidocs.nobitex.ir, changelog Tir 1405)
HEADERS = {"User-Agent": "TraderBot/NobitexTrader-1.0"}

all_rows: list = []
page = 1

# Send request to nobitex api
while True:
    params = {
        "symbol": SYMBOL,
        "resolution": RESOLUTION,
        "to": int(time.time()),
        "page": page,
    }

    try:
        response = requests.get(API_URL, params=params, headers=HEADERS, timeout=10)
        response.raise_for_status()  # Check error
        nobitex_data = response.json()

    except requests.exceptions.RequestException as e:
        print(f"Error communicating with Nobitex server: {e}")
        sys.exit()
    except ValueError:
        print("The response received from the server is not in valid JSON format.")
        sys.exit()

    if nobitex_data.get("s") != "ok" or not nobitex_data.get("t"):
        print("There is no other page to download. Processing...")
        break

    df = pd.DataFrame(
        {
            "timestamp": nobitex_data["t"],
            "open": nobitex_data["o"],
            "high": nobitex_data["h"],
            "low": nobitex_data["l"],
            "close": nobitex_data["c"],
            "volume": nobitex_data["v"],
        }
    )

    all_rows.append(df)
    print(f"Page {page} has been received and added.")
    page += 1
    time.sleep(0.1)

if all_rows:
    final_df = pd.concat(all_rows, ignore_index=True)
    final_df["gregorian_date"] = pd.to_datetime(final_df["timestamp"], unit="s")
    final_df["jalali_date"] = final_df["gregorian_date"].apply(
        lambda x: jdatetime.date.fromgregorian(date=x).strftime("%Y/%m/%d")
    )
    final_df = final_df[
        [
            "jalali_date",
            "gregorian_date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "timestamp",
        ]
    ]
    final_df.sort_values(by="timestamp", ascending=True, inplace=True)
    first_day = final_df["gregorian_date"].iloc[0].strftime("%Y%m%d")
    last_day = final_df["gregorian_date"].iloc[-1].strftime("%Y%m%d")
    OUTPUT_FILE = DATA_DIR / f"{OUTPUT_PREFIX}_{first_day}-{last_day}.csv"

    # Save data to csv
    try:
        final_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
        print(
            "\n The operation was successful. The data was saved to the following file:"
        )
        print(f"==> {OUTPUT_FILE}")
        print(f"Number of candles received: {len(final_df)}")

    except Exception as e:
        print(f"Error saving CSV file: {e}")

elif nobitex_data.get("s") == "error":
    error_message = nobitex_data.get("errmsg", "Unspecified error from Nobitex server")
    print(f"Error from Nobitex API: {error_message}")

else:
    print("The response received from the Nobitex server is not understandable.")
    print(nobitex_data)
