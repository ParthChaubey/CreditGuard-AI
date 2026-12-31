
from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "credit_default_clean.csv"

ORIGINAL_MODEL_PATH = ROOT / "models" / "creditguard_model.joblib"
FAIRNESS_MODEL_PATH = ROOT / "models_fairness" / "creditguard_model.joblib"

ORIGINAL_METRICS_PATH = ROOT / "reports" / "metrics.json"
FAIRNESS_METRICS_PATH = ROOT / "reports_fairness" / "metrics.json"

OUTPUT_PATH = (
    ROOT / "reports_fairness" / "threshold_analysis.json"
)

RANDOM_STATE = 42

# Common thresholds plus each model's existing selected threshold.
COMMON_THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40]


def calculate_group_metrics(y, predictions, groups):
    results = {}

    for group in sorted(np.unique(groups)):
        mask = groups == group

        actual = np.asarray(y)[mask]
        predicted = np.asarray(predictions)[mask]

        tp = np.sum((actual == 1) & (predicted == 1))
        tn = np.sum((actual == 0) & (predicted == 0))
        fp = np.sum((actual == 0) & (predicted == 1))
        fn = np.sum((actual == 1) & (predicted == 0))

        results[str(group)] = {
            "sample_count": int(mask.sum()),
            "true_positive_rate": float(
                tp / (tp + fn)
            ) if tp + fn else 0.0,
            "false_positive_rate": float(
                fp / (fp + tn)
            ) if fp + tn else 0.0,
            "false_negative_rate": float(
                fn / (fn + tp)
            ) if fn + tp else 0.0,
            "selection_rate": float(predicted.mean()),
        }

    return results


def calculate_gaps(group_metrics):
    groups = sorted(group_metrics.keys())

    group1 = group_metrics[groups[0]]
    group2 = group_metrics[groups[1]]

    return {
        "tpr_gap_group1_minus_group2": (
            group1["true_positive_rate"]
            - group2["true_positive_rate"]
        ),
        "fpr_gap_group1_minus_group2": (
            group1["false_positive_rate"]
            - group2["false_positive_rate"]
        ),
        "selection_rate_gap_group1_minus_group2": (
            group1["selection_rate"]
            - group2["selection_rate"]
        )
    }


def evaluate_threshold(y, probabilities, groups, threshold):
    predictions = (probabilities >= threshold).astype(int)

    group_metrics = calculate_group_metrics(
        y, predictions, groups
    )

    return {
        "threshold": float(threshold),
        "overall": {
            "roc_auc": float(roc_auc_score(y, probabilities)),
            "precision": float(
                precision_score(y, predictions, zero_division=0)
            ),
            "recall": float(
                recall_score(y, predictions, zero_division=0)
            ),
            "f1": float(
                f1_score(y, predictions, zero_division=0)
            )
        },
        "groups": group_metrics,
        "fairness_gaps": calculate_gaps(group_metrics)
    }


def main():
    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    X = df.drop(
        columns=["default_next_month", "ID"],
        errors="ignore"
    )

    y = df["default_next_month"].astype(int)

    # Recreate the original test split.
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    groups = df.loc[X_test.index, "X2"].to_numpy()

    print("Loading model thresholds...")

    with open(ORIGINAL_METRICS_PATH, encoding="utf-8") as f:
        original_metrics = json.load(f)

    with open(FAIRNESS_METRICS_PATH, encoding="utf-8") as f:
        fairness_metrics = json.load(f)

    original_threshold = original_metrics["test_metrics"]["threshold"]
    fairness_threshold = fairness_metrics["test_metrics"]["threshold"]

    thresholds = sorted(set(
        COMMON_THRESHOLDS
        + [original_threshold, fairness_threshold]
    ))

    print("Loading original model...")

    original_model = joblib.load(ORIGINAL_MODEL_PATH)

    original_probabilities = (
        original_model.predict_proba(X_test)[:, 1]
    )

    del original_model

    print("Loading model without X2...")

    fairness_model = joblib.load(FAIRNESS_MODEL_PATH)

    X_test_without_x2 = X_test.drop(columns=["X2"])

    fairness_probabilities = (
        fairness_model.predict_proba(X_test_without_x2)[:, 1]
    )

    del fairness_model

    results = {
        "thresholds_tested": thresholds,
        "original_model_with_X2": {},
        "fairness_model_without_X2": {}
    }

    print("\nEvaluating thresholds...")

    for threshold in thresholds:

        results["original_model_with_X2"][str(round(threshold, 6))] = (
            evaluate_threshold(
                y_test,
                original_probabilities,
                groups,
                threshold
            )
        )

        results["fairness_model_without_X2"][str(round(threshold, 6))] = (
            evaluate_threshold(
                y_test,
                fairness_probabilities,
                groups,
                threshold
            )
        )

    OUTPUT_PATH.parent.mkdir(exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\nTHRESHOLD ANALYSIS COMPLETED")
    print(json.dumps(results, indent=4))
    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
