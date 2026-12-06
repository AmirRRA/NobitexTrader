import numpy as np
import pandas as pd


def apply_triple_barrier(
    df,
    close_col="close",
    high_col="high",
    low_col="low",
    vol_col="atr",
    tp_mult=2.0,
    sl_mult=1.0,
    max_bars=15,
):
    """
    Implementing the Triple Barrier Method to create the target variable

    Parameters:
    df: main dataframe
    close_col: closing price column name
    high_col: highest price column name (to check exact take profit)
    low_col: lowest price column name (to check exact take loss)
    vol_col: oscillator column name (e.g. Average True Range)
    tp_mult: upper barrier
    sl_mult: lower barrier
    max_bars: vertical barrier (maximum number of forward bars to wait)

    Output:
    dataframe with new column 'target_tbm'
    """

    closes = df[close_col].values
    highs = df[high_col].values
    lows = df[low_col].values
    vols = df[vol_col].values

    n = len(df)
    labels = np.zeros(n)

    for i in range(n):
        if pd.isna(vols[i]) or pd.isna(closes[i]):
            labels[i] = np.nan
            continue

        upper_barrier = closes[i] + (tp_mult * vols[i])
        lower_barrier = closes[i] - (sl_mult * vols[i])

        end_idx = min(i + max_bars + 1, n)

        label = 0

        for j in range(i + 1, end_idx):
            hit_upper = highs[j] >= upper_barrier
            hit_lower = lows[j] <= lower_barrier

            # Exception: Hitting both barriers in one candle (candle with very strong swings)
            if hit_upper and hit_lower:
                label = 0
                break

            elif hit_upper:
                label = 1
                break

            elif hit_lower:
                label = 0
                break

        labels[i] = label

    df["target_tbm"] = labels
    return df


def run_tbm_backtest_concurrent(
    df,
    signal_col="Signal",
    vol_col="atr_14",
    tp_mult=2.0,
    sl_mult=1.0,
    max_bars=48,
    fee=0.0005,
    initial_capital=10000.0,
    position_size=1000.0,
):
    """
    TBM backtest execution with the ability to open multiple positions simultaneously.
    Each signal creates an independent position with its own TP, SL and Time Stop.
    Combined with advanced MT5-style reporting.
    """
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    vols = df[vol_col].values
    signals = df[signal_col].values
    dates = df["timestamp"].values

    n = len(df)
    active_trades = []
    closed_trades = []

    for i in range(n - 1):
        current_high = highs[i]
        current_low = lows[i]
        current_close = closes[i]
        current_date = dates[i]

        # 1. Check exits for all open positions
        remaining_trades = []
        for trade in active_trades:
            if current_low <= trade["lower_barrier"]:
                loss_pct = (trade["lower_barrier"] - trade["entry_price"]) / trade[
                    "entry_price"
                ] - fee
                trade.update(
                    {
                        "Exit Time": current_date,
                        "Type": "Loss",
                        "Return": loss_pct,
                        "Exit_Reason": "SL",
                    }
                )
                closed_trades.append(trade)

            elif current_high >= trade["upper_barrier"]:
                profit_pct = (trade["upper_barrier"] - trade["entry_price"]) / trade[
                    "entry_price"
                ] - fee
                trade.update(
                    {
                        "Exit Time": current_date,
                        "Type": "Win",
                        "Return": profit_pct,
                        "Exit_Reason": "TP",
                    }
                )
                closed_trades.append(trade)

            elif i >= trade["vertical_barrier_idx"]:
                return_pct = (current_close - trade["entry_price"]) / trade[
                    "entry_price"
                ] - fee
                trade_type = "Win" if return_pct > 0 else "Loss"
                trade.update(
                    {
                        "Exit Time": current_date,
                        "Type": trade_type,
                        "Return": return_pct,
                        "Exit_Reason": "Time_Stop",
                    }
                )
                closed_trades.append(trade)

            else:
                remaining_trades.append(trade)

        active_trades = remaining_trades

        # 2. Checking entry into a new position
        if signals[i] == 1 and not pd.isna(vols[i]):
            entry_idx = i + 1
            entry_price = opens[entry_idx]

            new_trade = {
                "Entry Time": dates[entry_idx],
                "entry_price": entry_price,
                "upper_barrier": entry_price + (tp_mult * vols[i]),
                "lower_barrier": entry_price - (sl_mult * vols[i]),
                "vertical_barrier_idx": entry_idx + max_bars - 1,
            }
            active_trades.append(new_trade)

    trades_df = pd.DataFrame(closed_trades)

    if trades_df.empty:
        print("No closed deals found.")
        return trades_df

    trades_df = trades_df.sort_values("Entry Time").reset_index(drop=True)

    # ---------------------------------------------------------
    # MT5 Advanced Metrics Calculation
    # ---------------------------------------------------------
    trades_df["PnL"] = trades_df["Return"] * position_size
    pnl = trades_df["PnL"].values

    total_trades = len(pnl)
    winning_trades = pnl[pnl > 0]
    losing_trades = pnl[pnl < 0]

    total_wins = len(winning_trades)
    total_losses = len(losing_trades)
    win_rate = (total_wins / total_trades) * 100 if total_trades > 0 else 0

    gross_profit = winning_trades.sum() if total_wins > 0 else 0.0
    gross_loss = abs(losing_trades.sum()) if total_losses > 0 else 0.0
    net_profit = gross_profit - gross_loss

    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.inf
    expected_payoff = net_profit / total_trades if total_trades > 0 else 0.0

    avg_win = winning_trades.mean() if total_wins > 0 else 0.0
    avg_loss = abs(losing_trades.mean()) if total_losses > 0 else 0.0
    risk_reward_ratio = (avg_win / avg_loss) if avg_loss > 0 else np.inf

    equity_curve = initial_capital + np.cumsum(pnl)
    equity_series = pd.Series(equity_curve)

    peak = equity_series.expanding(min_periods=1).max()
    drawdown = peak - equity_series
    drawdown_pct = (drawdown / peak) * 100

    max_drawdown_value = drawdown.max()
    max_drawdown_pct = drawdown_pct.max()

    is_win = (pnl > 0).astype(int)
    is_loss = (pnl < 0).astype(int)

    def get_max_streak(condition_array):
        streaks = []
        current_streak = 0
        for val in condition_array:
            if val == 1:
                current_streak += 1
            else:
                if current_streak > 0:
                    streaks.append(current_streak)
                current_streak = 0
        if current_streak > 0:
            streaks.append(current_streak)
        return max(streaks) if streaks else 0

    max_consecutive_wins = get_max_streak(is_win)
    max_consecutive_losses = get_max_streak(is_loss)

    recovery_factor = (
        (net_profit / max_drawdown_value) if max_drawdown_value > 0 else np.inf
    )
    total_return_sum_pct = trades_df["Return"].sum() * 10

    # ---------------------------------------------------------
    # Printing Report
    # ---------------------------------------------------------
    print("=" * 55)
    print("📊 Advanced Backtest Report (MT5 Style)")
    print("=" * 55)
    print(f"Initial Deposit:        {initial_capital:.2f}")
    print(
        f"Total Net Profit:       {net_profit:.2f} (Total Return: {total_return_sum_pct:.2f}%)"
    )
    print(f"Gross Profit:           {gross_profit:.2f}")
    print(f"Gross Loss:             {-gross_loss:.2f}")
    print(f"Profit Factor:          {profit_factor:.2f}")
    print(f"Expected Payoff:        {expected_payoff:.2f}")
    print(f"Recovery Factor:        {recovery_factor:.2f}")
    print("-" * 55)
    print(f"Total Trades:           {total_trades}")
    print(f"Win Rate:               {win_rate:.2f}%")
    print(f"Winning Trades:         {total_wins}")
    print(f"Losing Trades:          {total_losses}")
    print("-" * 55)
    print(f"Average Profit Trade:   {avg_win:.2f}")
    print(f"Average Loss Trade:     {-avg_loss:.2f}")
    print(f"Risk/Reward Ratio:      {risk_reward_ratio:.2f}")
    print(f"Max Consecutive Wins:   {max_consecutive_wins}")
    print(f"Max Consecutive Losses: {max_consecutive_losses}")
    print("-" * 55)
    print(f"Maximal Drawdown (Val): {max_drawdown_value:.2f}")
    print(f"Maximal Drawdown (%):   {max_drawdown_pct:.2f}%")
    print("=" * 55)

    exit_reasons = trades_df["Exit_Reason"].value_counts().to_dict()
    print("Exit Reasons Breakdown:")
    for reason, count in exit_reasons.items():
        print(f"  - {reason}: {count} trades")
    print("=" * 55)

    return trades_df
