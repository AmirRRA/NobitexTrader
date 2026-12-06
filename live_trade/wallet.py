import json
import logging
from os import path
from pandas import to_datetime
from datetime import datetime

logger = logging.getLogger(__name__)


class PaperWallet:
    def __init__(
        self,
        risk_percentage=1.0,
        initial_irt=40000000.0,
        fee_rate=0.0025,
        state_file="wallet.json",
    ):
        """
        Virtual wallet management for paper trading.
        """
        self.state_file = state_file
        self.fee_rate = fee_rate
        self.risk = risk_percentage
        self.state = {
            "IRT": initial_irt,
            "initial_capital": initial_irt,
            "history": [],
            "open_positions": [],
            "cumulative_stats": {
                "total_volume_irt": 0.0,
                "total_profit_loss": 0.0,
                "winning_trades": 0,
                "losing_trades": 0,
            },
        }
        self.state = self._load_state(initial_irt)

    def _load_state(self, initial_irt):
        """Load wallet status from file or create initial status"""
        default_state = {
            "IRT": initial_irt,
            "initial_capital": initial_irt,
            "history": [],
            "open_positions": [],
            "cumulative_stats": {
                "total_volume_irt": 0.0,
                "total_profit_loss": 0.0,
                "winning_trades": 0,
                "losing_trades": 0,
            },
        }

        if path.exists(self.state_file):
            try:
                with open(self.state_file, "r") as f:
                    loaded_state = json.load(f)

                    for key, value in loaded_state.items():
                        if (
                            key in default_state
                            and isinstance(default_state[key], dict)
                            and isinstance(value, dict)
                        ):
                            if key == "open_positions" and value:
                                for pos in value:
                                    # Convert entry_time from string back to Timestamp
                                    if "entry_time" in pos and isinstance(
                                        pos["entry_time"], str
                                    ):
                                        pos["entry_time"] = to_datetime(
                                            pos["entry_time"]
                                        )
                            default_state[key].update(value)
                        else:
                            default_state[key] = value

                    return default_state
            except json.JSONDecodeError:
                logging.warning("Wallet file is corrupt. Creating a new wallet.")

        return default_state

    def _save_state(self):
        """Save current wallet state to JSON file"""
        with open(self.state_file, "w") as f:
            json.dump(self.state, f, indent=4)

    def get_total_balance(self):
        """Calculate the total value of the wallet in IRT (cash + current asset value)"""
        return self.state["IRT"]

    def execute_trade(
        self,
        signal,
        current_price,
        timestamp=None,
        atr=0.0,
        tp_mult=2.0,
        sl_mult=1.0,
        exit_reason="Signal",
        position_index=None,
    ):
        timestamp_str = (
            timestamp.strftime("%Y-%m-%d %H:%M:%S")
            if timestamp
            else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

        if signal > 0:
            irt_to_spend = self.state["IRT"] * (self.risk / 100)
            fee = irt_to_spend * self.fee_rate
            amount_to_buy = (irt_to_spend - fee) / current_price
            net_spent_irt = irt_to_spend - fee
            got_asset = net_spent_irt / current_price

            if amount_to_buy > 0:
                self.state["IRT"] -= irt_to_spend

                new_position = {
                    "entry_price": current_price,
                    "entry_time": timestamp_str,
                    "tp_price": current_price + (atr * tp_mult),
                    "sl_price": current_price - (atr * sl_mult),
                    "amount": amount_to_buy,
                    "invested_irt": irt_to_spend,
                }
                self.state["open_positions"].append(new_position)

                record = {
                    "time": timestamp_str,
                    "type": "BUY",
                    "price": current_price,
                    "spent_irt": irt_to_spend,
                    "got_asset": got_asset,
                    "atr": atr,
                }
                self.state["history"].append(record)
                logging.info(
                    f"PAPER BUY: {amount_to_buy:.6f} ASSET at {current_price:,.0f} IRT. TP: {self.state['open_positions'][-1]['tp_price']:,.0f}, SL: {self.state['open_positions'][-1]['sl_price']:,.0f}"
                )
                self._save_state()

        elif signal < 0:
            if position_index is None:
                logging.error(
                    "PANIC: execute_trade called for SELL action without a `position_index`."
                )
                return

            if not (0 <= position_index < len(self.state["open_positions"])):
                logging.error(
                    f"PANIC: Invalid position_index '{position_index}' for open_positions list."
                )
                return

            pos_to_close = self.state["open_positions"].pop(position_index)

            amount_coin = pos_to_close["amount"]
            invested_irt = pos_to_close["invested_irt"]
            entry_price = pos_to_close["entry_price"]

            # ===== CALCULATIONS: محاسبه مقادیر مالی =====
            gross_revenue_irt = amount_coin * current_price
            sell_fee = (
                gross_revenue_irt * self.fee_rate
            )  # استفاده از fee_rate از کانفیگ
            net_revenue_irt = gross_revenue_irt - sell_fee

            # محاسبه سود/زیان خالص (بعد از کسر کارمزد فروش)
            pnl = net_revenue_irt - invested_irt
            # محاسبه درصد سود/زیان (بر اساس سرمایه اولیه همان پوزیشن)
            pnl_percent = (pnl / invested_irt) * 100

            # ===== STATE UPDATE: به‌روزرسانی وضعیت کیف پول =====
            self.state["IRT"] += net_revenue_irt  # فقط درآمد خالص به موجودی اضافه می‌شود

            # به‌روزرسانی آمارهای تجمعی
            self.state["cumulative_stats"]["total_volume_irt"] += (
                invested_irt + net_revenue_irt
            )
            self.state["cumulative_stats"]["total_profit_loss"] += pnl
            if pnl > 0:
                self.state["cumulative_stats"]["winning_trades"] += 1
            else:
                self.state["cumulative_stats"]["losing_trades"] += 1

            # ===== HISTORY & LOGGING: ثبت تاریخچه و لاگ =====
            record = {
                "time": timestamp_str,
                "type": "SELL",
                "reason": exit_reason,
                "entry_price": entry_price,  # IMPROVEMENT: قیمت ورود برای تحلیل بهتر ثبت می‌شود
                "exit_price": current_price,
                "amount": amount_coin,
                "invested_irt": invested_irt,
                "net_revenue_irt": net_revenue_irt,
                "pnl_irt": pnl,
                "pnl_percent": pnl_percent,  # IMPROVEMENT: درصد سود برای تحلیل بهتر ثبت می‌شود
            }
            self.state["history"].append(record)

            log_message = (
                f"ACTION: SELL | Reason: {exit_reason} | "
                f"Amount: {amount_coin:.6f} at {current_price:,.2f} | "
                f"PnL: {pnl:,.2f} IRT ({pnl_percent:.2f}%)"
            )
            logging.info(log_message)

            self._save_state()

    def generate_summary_report(self):
        """تولید گزارش تجمیعی در انتهای کار یا با درخواست کاربر"""
        stats = self.state["cumulative_stats"]
        total_balance = self.get_total_balance()
        net_profit = total_balance - self.state["initial_capital"]
        win_rate = (
            stats["winning_trades"]
            / max(1, (stats["winning_trades"] + stats["losing_trades"]))
        ) * 100

        report = (
            f"\n=== WALLET SUMMARY REPORT ===\n"
            f"Initial Capital:  {self.state['initial_capital']:,.0f} IRT\n"
            f"Current Balance:  {total_balance:,.0f} IRT\n"
            f"Net Profit (IRT): {net_profit:,.0f} IRT ({(net_profit / self.state['initial_capital']) * 100:.2f}%)\n"
            f"Win Rate:         {win_rate:.1f}%\n"
            f"Total Volume:     {stats['total_volume_irt']:,.0f} IRT\n"
            f"=============================\n"
        )
        logging.info(report)
        return report


# wallet.py

if __name__ == "__main__":
    # Initialize wallet with a starting balance
    wallet = PaperWallet(initial_irt=100000000, state_file="test_wallet_state.json")

    # --- Test Case: Buy two positions ---
    print("--- Testing BUY action (first position) ---")
    wallet.execute_trade(1, current_price=54000.0, atr=250.0)
    print("Wallet state after first buy:", wallet.state)

    print("\n--- Testing BUY action (second position) ---")
    wallet.execute_trade(1, current_price=54500.0, atr=260.0)
    print("Wallet state after second buy:", wallet.state)

    # --- Test Case: Sell the FIRST position (index 0) at a profit ---
    if wallet.state["open_positions"]:
        print("\n--- Testing SELL action (position at index 0) ---")
        wallet.execute_trade(
            -1, current_price=56000.0, exit_reason="TP", position_index=0
        )
        print("Wallet state after selling first position:", wallet.state)
    else:
        print("\n--- No open positions to test SELL action ---")

    # --- Test Case: Sell the REMAINING position (now at index 0) at a loss ---
    if wallet.state["open_positions"]:
        print("\n--- Testing SELL action (remaining position) ---")
        wallet.execute_trade(
            -1, current_price=52000.0, exit_reason="SL", position_index=0
        )
        print("Wallet state after selling remaining position:", wallet.state)
    else:
        print("\n--- No open positions to test SELL action ---")

    # --- Generate Final Report ---
    print("\n" + "=" * 50)
    print(wallet.generate_summary_report())
    print("=" * 50)
