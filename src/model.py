import warnings
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import optuna
from lightgbm import (  # , log_evaluation
    Dataset,
    LGBMClassifier,
    early_stopping,
    plot_importance,
    train,
)
from numpy import arange, nan, nanmean
from pandas import DataFrame, Series, concat
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

warnings.filterwarnings("ignore")


def train_and_evaluate_lgbm(
    X_train: DataFrame,
    y_train: Series,
    X_test: DataFrame,
    y_test: Series,
    model_params: Dict[str, Any],
    X_val: DataFrame | None = None,
    y_val: Series | None = None,
) -> (LGBMClassifier, Dict[str, Any]):
    """
    Training and evaluating the LGBMClassifier model based on input data.

    Args:
        X_train (pd.DataFrame): Dataframe of training features.
        y_train (pd.Series): Training objective series.
        X_test (pd.DataFrame): Dataframe of test features.
        y_test (pd.Series): Test target series.
        model_params (Dict[str, Any]): Model hyperparameter dictionary.
        X_val, y_val: Validation set for early stopping and the threshold table.
            If omitted, the test set is used for both (the original behaviour,
            which leaks test information into model selection; see POSTMORTEM RC5).

    Returns:
        Tuple[lgb.LGBMClassifier, Dict[str, Any]]:
        - Trained model.
        - Dictionary containing evaluation results.
    """

    # caculate scale_pos_weight
    neg_count = y_train.value_counts().get(0, 0)
    pos_count = y_train.value_counts().get(1, 0)

    if pos_count == 0:
        scale_pos_weight_value = 1.0
    else:
        scale_pos_weight_value = neg_count / pos_count

    print(f"The calculated value for scale_pos_weight: {scale_pos_weight_value:.2f}")

    # Model definition and training
    params = model_params.copy()
    params["scale_pos_weight"] = scale_pos_weight_value

    model = LGBMClassifier(**params)

    selection_set = "validation set"
    if X_val is None or y_val is None:
        print("WARNING: no validation set; early stopping and thresholds use the test set.")
        X_val, y_val = X_test, y_test
        selection_set = "test set"

    print("Starting model training...")
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[early_stopping(stopping_rounds=50, verbose=True)],
    )
    print("Training is over.")

    print(f"\nThreshold Analysis Results ({selection_set}):")
    threshold_results = analyze_thresholds(model, X_val, y_val)
    print(threshold_results.to_string(index=False))

    # Forecasting and evaluation
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculation of criteria
    report = classification_report(
        y_test, y_pred, target_names=["Loss/Time", "Profit"], output_dict=True
    )
    auc_score = roc_auc_score(y_test, y_pred_proba)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Loss/Time", "Profit"]))
    print(f"\nROC-AUC Score: {auc_score:.4f}")

    # Display the confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Loss/Time", "Profit"]
    )
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.show()

    # Return results
    results = {
        "auc": auc_score,
        "classification_report": report,
        "confusion_matrix": cm,
        "predictions": y_pred,
        "probabilities": y_pred_proba,
    }

    return model, results


def optimize_lgbm(X_train, y_train, X_test, y_test, scale_pos_weight, n_trials=50):
    def objective(trial):
        # Define the parameter search space
        param = {
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "scale_pos_weight": scale_pos_weight,
            # Parameters to control tree complexity
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 100),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            # Minimum samples per leaf (prevents Overfit)
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 500),
            # Regularization parameters
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }

        callbacks = [early_stopping(stopping_rounds=50, verbose=False)]

        model = LGBMClassifier(**param)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            eval_metric="auc",
            callbacks=callbacks,
        )

        # Predicting probabilities and calculating AUC
        preds = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, preds)

        return auc

    # Execute the optimization process
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    print("\nBest Trial:")
    print("  AUC Value: ", study.best_trial.value)
    print("  Params: ")
    for key, value in study.best_trial.params.items():
        print(f"    {key}: {value}")

    return study.best_trial.params


def analyze_thresholds(model, X_test, y_test, thresholds=arange(0.5, 0.85, 0.05)):
    """
    Examining the model's performance at different decision-making thresholds
    """
    # Extract the probability of belonging to class 1 (Profit)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    results = []
    for thresh in thresholds:
        # Apply new threshold
        y_pred_custom = (y_pred_proba >= thresh).astype(int)

        # Calculation of criteria
        precision = precision_score(y_test, y_pred_custom, zero_division=0)
        recall = recall_score(y_test, y_pred_custom, zero_division=0)
        f1 = f1_score(y_test, y_pred_custom, zero_division=0)
        cm = confusion_matrix(y_test, y_pred_custom)

        # Extracting False Positives and True Positives
        fp = cm[0, 1]
        tp = cm[1, 1]

        results.append(
            {
                "Threshold": round(thresh, 2),
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1-Score": round(f1, 4),
                "True Positives": tp,
                "False Positives": fp,
                "Total Signals": tp + fp,
            }
        )

    results_df = DataFrame(results)
    return results_df


def analyze_feature_importance(model, X_train):
    """
    Plotting feature importance graphs for the LightGBM model
    """
    plt.rcParams.update({"font.size": 10})

    # 1. Plotting based on Gain metric (the most important metric for finding data leaks)
    plt.figure(figsize=(12, 6))
    ax1 = plt.subplot(1, 2, 1)
    plot_importance(
        model,
        max_num_features=20,
        importance_type="gain",
        ax=ax1,
        title="Feature Importance ($Gain$)",
    )

    # 2. Drawing based on Split criteria
    ax2 = plt.subplot(1, 2, 2)
    plot_importance(
        model,
        max_num_features=20,
        importance_type="split",
        ax=ax2,
        title="Feature Importance ($Split$)",
    )

    plt.tight_layout()
    plt.show()

    # Create a dataframe to examine the numbers more closely
    importance_df = DataFrame(
        {
            "Feature": X_train.columns,
            "Gain": model.booster_.feature_importance(importance_type="gain"),
            "Split": model.booster_.feature_importance(importance_type="split"),
        }
    ).sort_values(by="Gain", ascending=False)

    print("Top 10 Features by Gain:")
    print(importance_df.head(10))

    return importance_df


def walk_forward_validation(
    df: DataFrame,
    feature_cols: List[str],
    target_col: str,
    n_splits: int = 5,
    train_size_ratio: float = 0.7,
    threshold: float = 0.60,
    lgb_params: dict = None,
    expanding_window: bool = True,
) -> Tuple[DataFrame, list]:
    """
    Run Walk-Forward Validation on time series data.

    Parameters:
    - df: Original dataframe containing all data.
    - feature_cols: Exact list of feature column names (to avoid feature count error).
    - target_col: Target column name.
    - n_splits: Number of steps (Fold) for WFV.
    - train_size_ratio: Minimum ratio of training data to the first Fold.
    - threshold: Probability threshold for generating a positive signal.
    - lgb_params: Dictionary of LightGBM model parameters.
    - expanding_window: If True, the training window expands, if False, the rolling window is fixed length.

    Output:
    - results_df: Dataframe containing predictions, probabilities, and actual values ​​for all test periods.
    - fold_metrics: List of dictionaries containing information for each Fold.
    """
    if target_col in feature_cols:
        feature_cols = feature_cols.drop(target_col)

    df = df.sort_index()
    total_len = len(df)

    min_train_size = int(total_len * train_size_ratio)
    test_size = (total_len - min_train_size) // n_splits

    all_predictions = []
    fold_metrics = []

    for i in range(n_splits):
        if expanding_window:
            train_start = 0
        else:
            train_start = i * test_size

        train_end = min_train_size + (i * test_size)
        test_start = train_end

        test_end = test_start + test_size if i < n_splits - 1 else total_len

        train_data = df.iloc[train_start:train_end]
        test_data = df.iloc[test_start:test_end]

        X_train = train_data[feature_cols]
        y_train = train_data[target_col]
        X_test = test_data[feature_cols]
        y_test = test_data[target_col]

        train_dataset = Dataset(X_train, label=y_train)

        model = train(params=lgb_params, train_set=train_dataset, num_boost_round=100)

        y_pred_prob = model.predict(X_test)
        y_pred_signal = (y_pred_prob >= threshold).astype(int)

        fold_results = DataFrame(index=test_data.index)
        fold_results["actual"] = y_test
        fold_results["pred_prob"] = y_pred_prob
        fold_results["signal"] = y_pred_signal
        all_predictions.append(fold_results)

        # Model evaluation section
        acc = accuracy_score(y_test, y_pred_signal)
        prec = precision_score(y_test, y_pred_signal, zero_division=0)
        rec = recall_score(y_test, y_pred_signal, zero_division=0)
        f1 = f1_score(y_test, y_pred_signal, zero_division=0)

        try:
            auc = roc_auc_score(y_test, y_pred_prob)
        except ValueError:
            auc = nan

        fold_metrics.append(
            {
                "fold": i + 1,
                "train_start": train_data.index[0],
                "train_end": train_data.index[-1],
                "test_start": test_data.index[0],
                "test_end": test_data.index[-1],
                "train_size": len(train_data),
                "test_size": len(test_data),
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "auc": auc,
            }
        )

        print(
            f"Fold {i + 1}/{n_splits} | Train: {len(train_data)} samples | Test: {len(test_data)} samples"
        )
        print(f"   -> Accuracy:  {acc:.4f}")
        print(f"   -> Precision: {prec:.4f} (Success percentage of signals issued)")
        print(f"   -> Recall:    {rec:.4f} (Percentage of actual catch situations)")
        print(f"   -> F1-Score:  {f1:.4f}")
        print(f"   -> ROC-AUC:   {auc:.4f}")
        print("-" * 60)

    results_df = concat(all_predictions)

    print("\n" + "=" * 20 + " SUMMARY OF ALL FOLDS " + "=" * 20)
    avg_prec = nanmean([m["precision"] for m in fold_metrics])
    avg_rec = nanmean([m["recall"] for m in fold_metrics])
    avg_auc = nanmean([m["auc"] for m in fold_metrics])
    print(f"Average Precision: {avg_prec:.4f}")
    print(f"Average Recall:    {avg_rec:.4f}")
    print(f"Average ROC-AUC:   {avg_auc:.4f}")
    print("=" * 62)

    return results_df, fold_metrics
