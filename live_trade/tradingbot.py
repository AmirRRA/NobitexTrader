import time
import joblib
import logging
from datetime import datetime
from datafetcher import DataFetcher
from featureengineer import FeatureEngineer
from src.indicators import calculate_atr_features
from wallet import PaperWallet
from pandas import to_datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s: %(message)s",
    handlers=[logging.FileHandler("paper_trading.log"), logging.StreamHandler()],
    encoding="utf-8",
)


class TradingBot:
    def __init__(
        self,
        symbol="BTCUSDT",
        timeframe="1h",
        model_path="trading_model.pkl",
        features_path="feature_columns.pkl",
        threshold=0.65,
    ):
        """
        Setting up the trading robot by connecting all modules.
        """
        logging.info("Initializing the robot...")

        try:
            self.model = joblib.load(model_path)
            logging.info("Model successfully loaded.")
        except Exception as e:
            logging.error(f"Error loading model: {e}")
            raise

        self.fetcher = DataFetcher(symbol=symbol, timeframe=timeframe)
        self.engineer = FeatureEngineer(expected_features_path=features_path)
        self.wallet = PaperWallet(fee_rate=0.0025, state_file="wallet.json")
        self.threshold = threshold

        logging.info("The robot is ready to work.")

    def run_cycle(self):
        """
        A complete transaction cycle: Data acquisition -> Feature engineering -> Prediction -> Transaction
        """
        logging.info("Starting new trading cycle...")
        # try:
        # ۱. دریافت داده‌های خام (شامل Open, High, Low, Close)
        raw_df = self.fetcher.fetch_recent_candles(limit=300)
        if raw_df is None or raw_df.empty:
            logging.warning("No data fetched.")
            return
        current_time = (
            to_datetime(raw_df.iloc[-1]["timestamp"], unit="s")
            .tz_localize("UTC")
            .tz_convert("Asia/Tehran")
        )
        current_price = raw_df.iloc[-1]["close"]
        # ۲. بررسی وضعیت پوزیشن فعلی برای خروج (TP / SL / Time Stop)
        open_positions = self.wallet.state.get("open_positions", [])
        # حلقه بررسی تمام پوزیشن‌های باز از آخر به اول
        for i in range(len(open_positions) - 1, -1, -1):
            pos = open_positions[i]
            entry_time = to_datetime(pos["entry_time"]).tz_localize('Asia/Tehran')
            # محاسبه تعداد کندل ۱۵ دقیقه‌ای گذشته
            candles_held = int((current_time - entry_time).total_seconds() / 900)
            if current_price >= pos["tp_price"]:
                self.wallet.execute_trade(
                    -1,
                    current_price=current_price,
                    exit_reason="TP",
                    position_index=i,
                )
            elif current_price <= pos["sl_price"]:
                self.wallet.execute_trade(
                    -1,
                    current_price=current_price,
                    exit_reason="SL",
                    position_index=i,
                )
            elif candles_held >= 48:
                self.wallet.execute_trade(
                    -1,
                    current_price=current_price,
                    exit_reason="Time Stop",
                    position_index=i,
                )
        # ۳. اگر پوزیشنی باز نیست یا هنوز شرط خروج نرسیده، پیش‌بینی مدل را برای ورود جدید چک کن
        # انجام Feature Engineering و پیش‌بینی
        features_df = self.engineer.prepare_data(raw_df).iloc[-2:-1]
        prediction = self.model.predict_proba(features_df)[:, 1]
        signals = (prediction >= self.threshold).astype(int)
        logging.info(f"Model Prediction: {prediction}, Current Price: {current_price}")
        if signals > 0:
            logging.info("Succesfully trade executed!")
            closed_atr = calculate_atr_features(raw_df).iloc[-2]["atr_14"]
            self.wallet.execute_trade(1, current_price=current_price, atr=closed_atr)

        # except Exception as e:
        #     logging.error(f"Error in run_cycle: {e}")

    def start(self, run_every_minutes=60):
        """
        Starting the robot and scheduling its execution.
        """
        print("Bot started. Waiting for the next 15-minute candle close...")

        while True:
            now = datetime.now()

            if now.minute % run_every_minutes == 0:
                # if now.second == 2:
                logging.info("Executing cycle...")
                self.run_cycle()

                time.sleep(60)

            time.sleep(1)


# Run bot
if __name__ == "__main__":
    try:
        bot = TradingBot(symbol="USDTIRT", timeframe="15m", threshold=0.65)

        bot.start(run_every_minutes=15)

    except KeyboardInterrupt:
        logging.info("The robot was stopped by the user.")
    except Exception as e:
        logging.critical(f"Critical error, bot stopped: {e}")
