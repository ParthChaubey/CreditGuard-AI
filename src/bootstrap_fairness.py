
from pathlib import Path
import json
import gc

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "credit_default_clean.csv"
ORIGINAL_MODEL_PATH = ROOT / "models" / "creditguard_model.joblib"
FAIRNESS_MODEL_PATH = ROOT / "models_fairness" / "creditguard_model.joblib"

ORIGINAL_METRICS_PATH = ROOT / "reports" / "metrics.json"
FAIRNESS_METRICS_PATH = ROOT / "reports_fairness" / "metrics.json"

OUTPUT_PATH = ROOT / "reports_fairness" / "bootstrap_confidence_intervals.json"

RANDOM_STATE = 42
BOOTSTRAP_REPETITIONS = 2000


def calculate_rates(y, predictions):
    y = np.asarray(y)
    predictions = np.asarray(predictions)

    positive = y == 1
    negative = y == 0

    tp = np.sum((predictions == 1) & positive)
    fn = np.sum((predictions == 0) & positive)
    fp = np.sum((predictions == 1) & negative)
    tn = np.sum((predictions == 0) & negative)

    return {
        "tpr": tp / (tp + fn) if tp + fn else np.nan,
        "fpr": fp / (fp + tn) if fp + tn else np.nan,
    }


def bootstrap_analysis(y, predictions, groups):
    y = np.asarray(y)
    predictions = np.asarray(predictions)
    groups = np.asarray(groups)

    unique_groups = sorted(np.unique(groups))

    if len(unique_groups) != 2:
        raise ValueError("This analysis expects exactly two groups.")

    group_a, group_b = unique_groups

    # Preserve group and outcome proportions by resampling
    # separately within each group/outcome combination.
    strata = {}

    for group in unique_groups:
        for outcome in [0, 1]:
            indices = np.where((groups == group) & (y == outcome))[0]

            if len(indices) == 0:
                raise ValueError(
                    f"Empty bootstrap stratum: group={group}, outcome={outcome}"
                )

            strata[(group, outcome)] = indices

    rng = np.random.default_rng(RANDOM_STATE)

    bootstrap_values = {
        group: {"tpr": [], "fpr": []}
        for group in unique_groups
    }

    tpr_gaps = []
    fpr_gaps = []

    for _ in range(BOOTSTRAP_REPETITIONS):
        sampled_indices = []

        for indices in strata.values():
            sampled_indices.extend(
                rng.choice(indices, size=len(indices), replace=True)
            )

        sampled_indices = np.asarray(sampled_indices)

        sample_results = {}

        for group in unique_groups:
            mask = groups[sampled_indices] == group

            rates = calculate_rates(
                y[sampled_indices][mask],
                predictions[sampled_indices][mask]
            )

            sample_results[group] = rates

            bootstrap_values[group]["tpr"].append(rates["tpr"])
            bootstrap_values[group]["fpr"].append(rates["fpr"])

        tpr_gaps.append(
            sample_results[group_a]["tpr"] -
            sample_results[group_b]["tpr"]
        )

        fpr_gaps.append(
            sample_results[group_a]["fpr"] -
            sample_results[group_b]["fpr"]
        )

    def confidence_interval(values):
        values = np.asarray(values)
        return {
            "lower_95_percent": float(np.percentile(values, 2.5)),
            "upper_95_percent": float(np.percentile(values, 97.5))
        }

    group_results = {}

    for group in unique_groups:
        group_results[str(group)] = {
            metric: confidence_interval(
                bootstrap_values[group][metric]
            )
            for metric in ["tpr", "fpr"]
        }

    gap_results = {
        "tpr_gap_group1_minus_group2": {
            "observed": float(
                calculate_rates(y[groups == group_a],
                                predictions[groups == group_a])["tpr"]
                -
                calculate_rates(y[groups == group_b],
                                predictions[groups == group_b])["tpr"]
            ),
            **confidence_interval(tpr_gaps)
        },
        "fpr_gap_group1_minus_group2": {
            "observed": float(
                calculate_rates(y[groups == group_a],
                                predictions[groups == group_a])["fpr"]
                -
                calculate_rates(y[groups == group_b],
                                predictions[groups == group_b])["fpr"]
            ),
            **confidence_interval(fpr_gaps)
        }
    }

    return {
        "group_confidence_intervals": group_results,
        "gap_confidence_intervals": gap_results
    }


def main():
    print("Loading dataset and recreating test split...")

    df = pd.read_csv(DATA_PATH)

    X = df.drop(
        columns=["default_next_month", "ID"],
        errors="ignore"
    )
    y = df["default_next_month"].astype(int)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    groups = df.loc[X_test.index, "X2"].to_numpy()

    with open(ORIGINAL_METRICS_PATH, encoding="utf-8") as f:
        original_metrics = json.load(f)

    with open(FAIRNESS_METRICS_PATH, encoding="utf-8") as f:
        fairness_metrics = json.load(f)

    original_threshold = original_metrics["test_metrics"]["threshold"]
    fairness_threshold = fairness_metrics["test_metrics"]["threshold"]

    print("Predicting with original model...")

    original_model = joblib.load(ORIGINAL_MODEL_PATH)

    original_probabilities = original_model.predict_proba(X_test)[:, 1]
    original_predictions = (
        original_probabilities >= original_threshold
    ).astype(int)

    del original_model, original_probabilities
    gc.collect()

    print("Predicting with model excluding X2...")

    fairness_model = joblib.load(FAIRNESS_MODEL_PATH)

    X_test_without_x2 = X_test.drop(columns=["X2"])

    fairness_probabilities = fairness_model.predict_proba(
        X_test_without_x2
    )[:, 1]

    fairness_predictions = (
        fairness_probabilities >= fairness_threshold
    ).astype(int)

    del fairness_model, fairness_probabilities, X_test_without_x2
    gc.collect()

    print("Running bootstrap analysis...")

    original_results = bootstrap_analysis(
        y_test, original_predictions, groups
    )

    fairness_results = bootstrap_analysis(
        y_test, fairness_predictions, groups
    )

    results = {
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "confidence_level": 0.95,
        "resampling_method": "Stratified bootstrap by group and actual outcome",
        "original_model_with_X2": original_results,
        "fairness_model_without_X2": fairness_results
    }

    OUTPUT_PATH.parent.mkdir(exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\nBOOTSTRAP ANALYSIS COMPLETED")
    print(json.dumps(results, indent=4))
    print("\nSaved results to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
