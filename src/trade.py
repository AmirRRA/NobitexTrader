import numpy as np
import pandas as pd
from enum import StrEnum


class Reason(StrEnum):
    SL = "Stoploss"
    TP = "Takeprofit"
    TS = "TimeStop"


class Result(StrEnum):
    WIN = "Win"
    LOSS = "Loss"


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


def net_return(entry_price: float, exit_price: float, fee_per_side: float):
    """The commission is calculated once upon entering a position and once upon exiting it."""
    return (exit_price / entry_price) * (1 - fee_per_side) ** 2 - 1


def run_tbm_backtest_concurrent(
    df,
    signal_col="Signal",
    vol_col="atr_14",
    tp_mult=2.0,
    sl_mult=1.0,
    max_bars=48,
    fee_per_side=0.0025,
    initial_capital=10000.0,
    position_size=1000.0,
    verbose=True,
):
    """
    TBM backtest execution with the ability to open multiple positions simultaneously.
    Each signal creates an independent position with its own TP, SL and Time Stop.
    Combined with advanced MT5-style reporting.

    Returns (metrics, trades_df). metrics is a dict of the report values; returns
    are fractions of the position size (0.01 = 1%). verbose=False skips printing.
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
            exit_reason: Reason
            exit_price: float
            if current_low <= trade["lower_barrier"]:
                exit_reason = Reason.SL
                exit_price = trade["lower_barrier"]
            elif current_high >= trade["upper_barrier"]:
                exit_reason = Reason.TP
                exit_price = trade["upper_barrier"]
            elif i >= trade["vertical_barrier_idx"]:
                exit_reason = Reason.TS
                exit_price = current_close
            else:
                remaining_trades.append(trade)
                continue

            return_pct = net_return(trade["entry_price"], exit_price, fee_per_side)
            trade_type = Result.WIN if return_pct > 0 else Result.LOSS
            trade.update(
                {
                    "Exit Time": current_date,
                    "Type": trade_type,
                    "Return": return_pct,
                    "Exit_Reason": exit_reason,
                }
            )
            closed_trades.append(trade)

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
        if verbose:
            print("No closed deals found.")
        return {"total_trades": 0}, trades_df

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

    exit_reasons = {
        str(reason): int(count)
        for reason, count in trades_df["Exit_Reason"].value_counts().items()
    }

    metrics = {
        "initial_capital": initial_capital,
        "net_profit": net_profit,
        "total_return_pct": total_return_sum_pct,
        "gross_profit": gross_profit,
        "gross_loss": -gross_loss,
        "profit_factor": profit_factor,
        "expected_payoff": expected_payoff,
        "recovery_factor": recovery_factor,
        "total_trades": total_trades,
        "win_rate_pct": win_rate,
        "winning_trades": total_wins,
        "losing_trades": total_losses,
        "avg_return": trades_df["Return"].mean(),
        "avg_win": avg_win,
        "avg_loss": -avg_loss,
        "risk_reward_ratio": risk_reward_ratio,
        "max_consecutive_wins": max_consecutive_wins,
        "max_consecutive_losses": max_consecutive_losses,
        "max_drawdown": max_drawdown_value,
        "max_drawdown_pct": max_drawdown_pct,
        "exit_reasons": exit_reasons,
    }

    if verbose:
        print_backtest_report(metrics)

    return metrics, trades_df


def print_backtest_report(m):
    """Print the MT5-style report for a metrics dict from run_tbm_backtest_concurrent."""
    print("=" * 55)
    print("📊 Advanced Backtest Report (MT5 Style)")
    print("=" * 55)
    print(f"Initial Deposit:        {m['initial_capital']:.2f}")
    print(
        f"Total Net Profit:       {m['net_profit']:.2f} (Total Return: {m['total_return_pct']:.2f}%)"
    )
    print(f"Gross Profit:           {m['gross_profit']:.2f}")
    print(f"Gross Loss:             {m['gross_loss']:.2f}")
    print(f"Profit Factor:          {m['profit_factor']:.2f}")
    print(f"Expected Payoff:        {m['expected_payoff']:.2f}")
    print(f"Recovery Factor:        {m['recovery_factor']:.2f}")
    print("-" * 55)
    print(f"Total Trades:           {m['total_trades']}")
    print(f"Win Rate:               {m['win_rate_pct']:.2f}%")
    print(f"Winning Trades:         {m['winning_trades']}")
    print(f"Losing Trades:          {m['losing_trades']}")
    print("-" * 55)
    print(f"Average Profit Trade:   {m['avg_win']:.2f}")
    print(f"Average Loss Trade:     {m['avg_loss']:.2f}")
    print(f"Risk/Reward Ratio:      {m['risk_reward_ratio']:.2f}")
    print(f"Max Consecutive Wins:   {m['max_consecutive_wins']}")
    print(f"Max Consecutive Losses: {m['max_consecutive_losses']}")
    print("-" * 55)
    print(f"Maximal Drawdown (Val): {m['max_drawdown']:.2f}")
    print(f"Maximal Drawdown (%):   {m['max_drawdown_pct']:.2f}%")
    print("=" * 55)
    print("Exit Reasons Breakdown:")
    for reason, count in m["exit_reasons"].items():
        print(f"  - {reason}: {count} trades")
    print("=" * 55)
