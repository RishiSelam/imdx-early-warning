
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train.csv"
SPLIT_PATH = ROOT / "models" / "validation_indices.npz"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

TARGET = "failed"

NUMERIC_FEATURES = [
    "size_mb",
    "hour_of_day",
    "day_of_week",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "chunk_size_mb",
    "quota_warning",
]

CATEGORICAL_FEATURES = [
    "file_type",
    "protocol",
    "source",
    "region",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42

# Assignment failure-cost matrix
FALSE_NEGATIVE_COST = 20
FALSE_POSITIVE_COST = 2
ABSTAIN_COST = 4


def calculate_operational_cost(y_true, probabilities):
    """
    Apply three-way decisions:
    success, failure, or human review.

    The initial thresholds are chosen from the
    assignment's stated cost matrix.
    """
    predictions = []

    for probability in probabilities:
        success_cost = probability * FALSE_NEGATIVE_COST
        failure_cost = (1 - probability) * FALSE_POSITIVE_COST
        review_cost = ABSTAIN_COST

        costs = [success_cost, failure_cost, review_cost]
        predictions.append(int(np.argmin(costs)))

    predictions = np.array(predictions)

    actual = np.asarray(y_true)

    total_cost = 0

    for actual_value, prediction in zip(actual, predictions):
        if prediction == 0:
            if actual_value == 1:
                total_cost += FALSE_NEGATIVE_COST

        elif prediction == 1:
            if actual_value == 0:
                total_cost += FALSE_POSITIVE_COST

        else:
            total_cost += ABSTAIN_COST

    return predictions, int(total_cost)


def main():

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    if df.isnull().sum().sum() > 0:
        print("Warning: missing values detected.")

    if not set(FEATURES + [TARGET]).issubset(df.columns):
        raise ValueError("Required features or target missing.")

    X = df[FEATURES]
    y = df[TARGET]

    print("Loading saved chronological split...")

    splits = np.load(SPLIT_PATH)

    train_idx = splits["time_train"]
    valid_idx = splits["time_test"]

    X_train = X.iloc[train_idx]
    X_valid = X.iloc[valid_idx]

    y_train = y.iloc[train_idx]
    y_valid = y.iloc[valid_idx]

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_valid))

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    model = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])

    print("\nTraining XGBoost...")

    pipeline.fit(X_train, y_train)

    print("Generating validation probabilities...")

    probabilities = pipeline.predict_proba(X_valid)[:, 1]

    binary_predictions = (probabilities >= 0.5).astype(int)

    decisions, total_cost = calculate_operational_cost(
        y_valid,
        probabilities,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_valid,
        binary_predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "model": "XGBoost",
        "validation_strategy": "chronological",
        "features": FEATURES,
        "training_rows": int(len(X_train)),
        "validation_rows": int(len(X_valid)),
        "accuracy": float(accuracy_score(y_valid, binary_predictions)),
        "precision": float(precision_score(y_valid, binary_predictions, zero_division=0)),
        "recall": float(recall_score(y_valid, binary_predictions, zero_division=0)),
        "f1": float(f1_score(y_valid, binary_predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_valid, probabilities)),
        "pr_auc": float(average_precision_score(y_valid, probabilities)),
        "brier_score": float(brier_score_loss(y_valid, probabilities)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "three_way_operational_cost": total_cost,
        "three_way_average_cost": float(total_cost / len(y_valid)),
    }

    print("\n========== MODEL RESULTS ==========")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\n========== THREE-WAY DECISIONS ==========")
    print(pd.Series(decisions).value_counts().sort_index())

    print("\nSaving model...")

    joblib.dump(pipeline, MODEL_DIR / "xgboost_pipeline.joblib")

    predictions_df = pd.DataFrame({
        "actual": y_valid.to_numpy(),
        "probability": probabilities,
        "binary_prediction": binary_predictions,
        "decision": decisions,
    })

    predictions_df.to_csv(
        REPORT_DIR / "validation_predictions.csv",
        index=False,
    )

    with open(REPORT_DIR / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # Reliability diagram
    fraction_positive, mean_predicted = calibration_curve(
        y_valid,
        probabilities,
        n_bins=10,
        strategy="quantile",
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label="XGBoost",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed failure frequency")
    plt.title("XGBoost Reliability Diagram")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "reliability_plot.png",
        dpi=200,
    )

    plt.close()

    print("\nSaved:")
    print(MODEL_DIR / "xgboost_pipeline.joblib")
    print(REPORT_DIR / "model_metrics.json")
    print(REPORT_DIR / "validation_predictions.csv")
    print(REPORT_DIR / "reliability_plot.png")

    print("\nTraining pipeline completed.")


if __name__ == "__main__":
    main()
