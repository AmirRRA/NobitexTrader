from trade import run_tbm_backtest_concurrent
from numpy import random, array, mean, std


def random_signals(signals, seed):
    """0/1 array of length n_rows with n_signals ones at random rows (reproducible per seed)."""
    rng = random.default_rng(seed)
    signals = rng.permutation(signals.values)
    return signals


def monte_carlo_baseline(backtest_df, n_runs=100, **barriers):
    """Compare the model's average gross return per trade with random entries.

    barriers (tp_mult, sl_mult, max_bars) go to every backtest, so the model and the
    random entries trade with the same exits.
    """
    df = backtest_df.copy()

    # 1) the model itself, gross of fees
    model_metrics, _ = run_tbm_backtest_concurrent(
        df, signal_col="Signal", fee_per_side=0, verbose=False, **barriers
    )
    model_avg = model_metrics["avg_return"]

    # 2) n_runs dart throwers
    random_avgs = []
    for seed in range(n_runs):
        df["RandomSignal"] = random_signals(df["Signal"],seed)
        metrics, _ = run_tbm_backtest_concurrent(
            df, signal_col="RandomSignal", fee_per_side=0, verbose=False, **barriers
        )
        random_avgs.append(metrics["avg_return"])

    random_avgs = array(random_avgs)
    return {
        "model_avg_return": model_avg,
        "random_mean": mean(random_avgs),
        "random_std": std(random_avgs),
        "share_random_ge_model": (random_avgs >= model_avg).mean(),
    }
