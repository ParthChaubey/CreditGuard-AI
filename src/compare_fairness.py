
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "credit_default_clean.csv"
ORIGINAL_MODEL_PATH = ROOT / "models" / "creditguard_model.joblib"
FAIRNESS_METRICS_PATH = ROOT / "reports_fairness" / "metrics.json"
ORIGINAL_METRICS_PATH = ROOT / "reports" / "metrics.json"


def calculate_group_metrics(y_true, predictions, sensitive):
    results = {}

    for group in sorted(sensitive.dropna().unique()):
        mask = (sensitive == group).to_numpy()

        actual = y_true.to_numpy()[mask]
        predicted = predictions[mask]

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        results[str(group)] = {
            "sample_count": int(mask.sum()),
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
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


def main():
    df = pd.read_csv(DATA_PATH)

    target = "default_next_month"

    # Reconstruct the original model's complete feature set.
    X = df.drop(columns=[target, "ID"], errors="ignore")
    y = df[target].astype(int)

    # Reproduce the same 80/20 test split.
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Keep the original SEX values for group evaluation.
    sensitive_test = df.loc[X_test.index, "X2"]

    # Load the original model and its previously selected threshold.
    original_model = joblib.load(ORIGINAL_MODEL_PATH)

    with open(ORIGINAL_METRICS_PATH, encoding="utf-8") as f:
        original_metrics = json.load(f)

    original_threshold = original_metrics["test_metrics"]["threshold"]

    # Predict using the original model.
    original_probability = original_model.predict_proba(X_test)[:, 1]
    original_predictions = (
        original_probability >= original_threshold
    ).astype(int)

    original_group_results = calculate_group_metrics(
        y_test,
        original_predictions,
        sensitive_test
    )

    # Load the already calculated fairness-model results.
    with open(FAIRNESS_METRICS_PATH, encoding="utf-8") as f:
        fairness_metrics = json.load(f)

    fairness_group_results = fairness_metrics["group_fairness"]

    comparison = {
        "original_model_with_X2": original_group_results,
        "fairness_model_without_X2": fairness_group_results
    }

    output_path = ROOT / "reports_fairness" / "group_fairness_comparison.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=4)

    print("\nORIGINAL MODEL — WITH X2")
    print(json.dumps(original_group_results, indent=4))

    print("\nFAIRNESS MODEL — WITHOUT X2")
    print(json.dumps(fairness_group_results, indent=4))

    print("\nComparison saved to:", output_path)


if __name__ == "__main__":
    main()
