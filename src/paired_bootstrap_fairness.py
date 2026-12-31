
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

OUTPUT_PATH = (
    ROOT / "reports_fairness" / "paired_bootstrap_fairness.json"
)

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


def calculate_gap(y, predictions, groups, metric):
    unique_groups = sorted(np.unique(groups))

    if len(unique_groups) != 2:
        raise ValueError("Exactly two groups are required.")

    group_a, group_b = unique_groups

    rates_a = calculate_rates(
        y[groups == group_a],
        predictions[groups == group_a]
    )

    rates_b = calculate_rates(
        y[groups == group_b],
        predictions[groups == group_b]
    )

    return rates_a[metric] - rates_b[metric]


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

    y_test = y_test.to_numpy()
    groups = df.loc[X_test.index, "X2"].to_numpy()

    print("Loading validation-selected thresholds...")

    with open(ORIGINAL_METRICS_PATH, encoding="utf-8") as f:
        original_metrics = json.load(f)

    with open(FAIRNESS_METRICS_PATH, encoding="utf-8") as f:
        fairness_metrics = json.load(f)

    original_threshold = original_metrics["test_metrics"]["threshold"]
    fairness_threshold = fairness_metrics["test_metrics"]["threshold"]

    print("Original model threshold:", original_threshold)
    print("Fairness model threshold:", fairness_threshold)

    print("Generating predictions from original model...")

    original_model = joblib.load(ORIGINAL_MODEL_PATH)

    original_probabilities = original_model.predict_proba(X_test)[:, 1]

    original_predictions = (
        original_probabilities >= original_threshold
    ).astype(int)

    del original_model, original_probabilities
    gc.collect()

    print("Generating predictions from model excluding X2...")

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

    print("Calculating observed fairness gaps...")

    observed_original_tpr = calculate_gap(
        y_test, original_predictions, groups, "tpr"
    )

    observed_fairness_tpr = calculate_gap(
        y_test, fairness_predictions, groups, "tpr"
    )

    observed_original_fpr = calculate_gap(
        y_test, original_predictions, groups, "fpr"
    )

    observed_fairness_fpr = calculate_gap(
        y_test, fairness_predictions, groups, "fpr"
    )

    # Negative difference means the absolute gap became smaller
    # only when the direction of the gap is unchanged.
    observed_tpr_difference = (
        observed_fairness_tpr - observed_original_tpr
    )

    observed_fpr_difference = (
        observed_fairness_fpr - observed_original_fpr
    )

    print("Preparing paired bootstrap strata...")

    unique_groups = sorted(np.unique(groups))
    strata = {}

    for group in unique_groups:
        for outcome in [0, 1]:
            indices = np.where(
                (groups == group) & (y_test == outcome)
            )[0]

            if len(indices) == 0:
                raise ValueError(
                    f"Empty stratum: group={group}, outcome={outcome}"
                )

            strata[(group, outcome)] = indices

    rng = np.random.default_rng(RANDOM_STATE)

    tpr_differences = []
    fpr_differences = []

    absolute_tpr_reductions = []
    absolute_fpr_reductions = []

    print("Running paired bootstrap...")

    for repetition in range(BOOTSTRAP_REPETITIONS):
        sampled_indices = []

        # Both models use the exact same sampled indices.
        for indices in strata.values():
            sampled_indices.extend(
                rng.choice(
                    indices,
                    size=len(indices),
                    replace=True
                )
            )

        sampled_indices = np.asarray(sampled_indices)

        sampled_y = y_test[sampled_indices]
        sampled_groups = groups[sampled_indices]

        sampled_original = original_predictions[sampled_indices]
        sampled_fairness = fairness_predictions[sampled_indices]

        original_tpr_gap = calculate_gap(
            sampled_y, sampled_original, sampled_groups, "tpr"
        )

        fairness_tpr_gap = calculate_gap(
            sampled_y, sampled_fairness, sampled_groups, "tpr"
        )

        original_fpr_gap = calculate_gap(
            sampled_y, sampled_original, sampled_groups, "fpr"
        )

        fairness_fpr_gap = calculate_gap(
            sampled_y, sampled_fairness, sampled_groups, "fpr"
        )

        tpr_differences.append(
            fairness_tpr_gap - original_tpr_gap
        )

        fpr_differences.append(
            fairness_fpr_gap - original_fpr_gap
        )

        absolute_tpr_reductions.append(
            abs(original_tpr_gap) - abs(fairness_tpr_gap)
        )

        absolute_fpr_reductions.append(
            abs(original_fpr_gap) - abs(fairness_fpr_gap)
        )

        if (repetition + 1) % 500 == 0:
            print(
                f"Completed {repetition + 1} / "
                f"{BOOTSTRAP_REPETITIONS} repetitions"
            )

    def confidence_interval(values):
        values = np.asarray(values)

        return {
            "lower_95_percent": float(
                np.percentile(values, 2.5)
            ),
            "upper_95_percent": float(
                np.percentile(values, 97.5)
            )
        }

    results = {
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "confidence_level": 0.95,
        "random_state": RANDOM_STATE,
        "resampling_method": (
            "Paired stratified bootstrap by group and actual outcome. "
            "The same sampled test observations are used for both models."
        ),
        "thresholds": {
            "original_model_with_X2": float(original_threshold),
            "fairness_model_without_X2": float(fairness_threshold)
        },
        "observed_gaps": {
            "tpr_gap_original": float(observed_original_tpr),
            "tpr_gap_without_X2": float(observed_fairness_tpr),
            "fpr_gap_original": float(observed_original_fpr),
            "fpr_gap_without_X2": float(observed_fairness_fpr)
        },
        "difference_in_gaps": {
            "tpr_gap_difference_without_X2_minus_original": {
                "observed": float(observed_tpr_difference),
                **confidence_interval(tpr_differences)
            },
            "fpr_gap_difference_without_X2_minus_original": {
                "observed": float(observed_fpr_difference),
                **confidence_interval(fpr_differences)
            }
        },
        "absolute_gap_reduction": {
            "tpr_absolute_gap_reduction": {
                "observed": float(
                    abs(observed_original_tpr)
                    - abs(observed_fairness_tpr)
                ),
                **confidence_interval(absolute_tpr_reductions)
            },
            "fpr_absolute_gap_reduction": {
                "observed": float(
                    abs(observed_original_fpr)
                    - abs(observed_fairness_fpr)
                ),
                **confidence_interval(absolute_fpr_reductions)
            }
        }
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\nPAIRED BOOTSTRAP ANALYSIS COMPLETED")
    print(json.dumps(results, indent=4))
    print("\nSaved results to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
