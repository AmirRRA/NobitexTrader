from pathlib import Path
from time import sleep

import joblib
import pandas as pd
from numpy import isinf, number

from commons.prepare_data_mt import prepare_raw_data
from feature_engeneering import (
    add_advanced_divergence_features,
    process_episodes,
    remove_Non_stationary_columns,
    save_final_output,
)
from indicators import (
    calculate_atr_features,
    calculate_ema_features,
    calculate_multi_divergence_features,
    calculate_pivot_features,
    calculate_rsi_features,
)
from model import (  # , optimize_lgbm, analyze_feature_importance, walk_forward_validation
    train_and_evaluate_lgbm,
)
from trade import (
    apply_triple_barrier,
    run_tbm_backtest_concurrent,
)
from baseline import monte_carlo_baseline

# from visualizer import draw_on_chart

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
data_input: Path = DATA_DIR / "USDTIRT" / "meta-trader" / "USDTIRT-15.csv"
data_output: Path = DATA_DIR / "MThistory_USDTIRT.csv"
LOOKBACK: int = 5
CUT_EPISODE: int = 7
TARGET_COL: str = "target_tbm"
THRESHOLD: float = 0.65
MAX_BARS = 48


def main():
    if not Path(data_output).exists():
        prepare_raw_data(data_input, data_output)
        sleep(0.5)

    df = pd.read_csv(data_output)
    df = process_episodes(df, split_thresh="12h", out_dir=str(DATA_DIR / "episode"))
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")

    print("caculate Indicators...")
    df = calculate_rsi_features(df, column="close", period=14)
    df = calculate_ema_features(df, column="close")
    df = calculate_atr_features(df)
    df = calculate_pivot_features(
        df,
        high_col="high",
        low_col="low",
        rsi_col="rsi_14",
        lookback=LOOKBACK,
        order=LOOKBACK,
    )
    df = calculate_multi_divergence_features(df, max_lookback_pivots=LOOKBACK)
    df = add_advanced_divergence_features(df)
    backtest_df = df[df["episode"] >= CUT_EPISODE].copy()
    df = apply_triple_barrier(
        df, vol_col="atr_14", tp_mult=2.0, sl_mult=1.0, max_bars=MAX_BARS
    )  # 12h

    # print("Drawing on chart...")
    # plot_df = df.tail(1000)
    # draw_on_chart(plot_df, ["rsi_14"], 1)

    print("\nPreparing data for the model...")
    df = remove_Non_stationary_columns(df)
    df = df.iloc[250:].copy()
    save_final_output(df)
    df = df.fillna(0)
    print(df.keys())
    print("Nan total: ", df.isna().sum()[df.isna().sum() > 0])
    print("Infinite: ", isinf(df.select_dtypes(include=number)).sum().sum())

    # Display the distribution of the target variable
    target_distribution = df["target_tbm"].value_counts(normalize=True) * 100
    print("\nTarget Variable Distribution (%):")
    print(target_distribution)

    # Train / validation / test split in time order, with purge
    pretest = df[df["episode"] < CUT_EPISODE]
    n_val = int(len(pretest) * 0.2)

    # Purge: drop the last MAX_BARS rows before each boundary,
    # because their labels look into the next set.
    train_df = pretest.iloc[: len(pretest) - n_val - MAX_BARS]
    val_df = pretest.iloc[len(pretest) - n_val : len(pretest) - MAX_BARS]
    test_df = df[df["episode"] >= CUT_EPISODE]

    def features(part):
        return part.drop(columns=[TARGET_COL, "episode"])

    X_train, y_train = features(train_df), train_df[TARGET_COL]
    X_val, y_val = features(val_df), val_df[TARGET_COL]
    X_test, y_test = features(test_df), test_df[TARGET_COL]

    print("\nDimensions of the split data:")
    print(f"Train:      {X_train.shape}")
    print(f"Validation: {X_val.shape}")
    print(f"Test:       {X_test.shape}")

    # Model train and report
    print("\nSetting up LightGBM model...")
    # best_params = optimize_lgbm(
    #     X_train, y_train, X_val, y_val, scale_pos_weight=2.02, n_trials=100
    # )
    LGBM_PARAMS = {
        "objective": "binary",
        "scale_pos_weight": 2.02,
        "metric": "auc",
        "learning_rate": 0.06270655526709491,
        "num_leaves": 77,
        "max_depth": 10,
        "min_child_samples": 384,
        "subsample": 0.6113134952924906,
        "colsample_bytree": 0.9337838808862635,
        "reg_alpha": 5.0144779552362745e-05,
        "reg_lambda": 9.41349323545124e-05,
        "n_estimators": 1000,
        "verbosity": -1,
    }
    trained_model, evaluation_results = train_and_evaluate_lgbm(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        X_val=X_val,
        y_val=y_val,
        model_params=LGBM_PARAMS,
    )

    # Check Overfit
    # analyze_feature_importance(trained_model, X_train)

    # walk forwarding
    # walk_forward_validation(
    #     df=df,
    #     feature_cols=df.keys(),
    #     target_col=TARGET_COL,
    #     n_splits=10,
    #     lgb_params=LGBM_PARAMS,
    #     threshold=THRESHOLD,
    # )

    # Get backtest and report
    y_pred = trained_model.predict_proba(X_test)[:, 1]
    signals = (y_pred >= THRESHOLD).astype(int)
    backtest_df["Signal"] = signals
    run_tbm_backtest_concurrent(
        df=backtest_df,
        signal_col="Signal",
        vol_col="atr_14",
        tp_mult=2.0,
        sl_mult=1.0,
        max_bars=48,
    )

    baseline = monte_carlo_baseline(backtest_df)
    for key, value in baseline.items():
        print(f"{key}: {value:.5f}")
    buy_hold = backtest_df["close"].iloc[-1] / backtest_df["open"].iloc[0] - 1
    print(f"buy_and_hold_return: {buy_hold:.4f}")

    joblib.dump(trained_model, "trading_model.pkl")
    feature_columns = df.drop(columns=[TARGET_COL, "episode"]).columns.tolist()
    joblib.dump(feature_columns, "feature_columns.pkl")
    print("The model and feature structure were saved.")


if __name__ == "__main__":
    main()
