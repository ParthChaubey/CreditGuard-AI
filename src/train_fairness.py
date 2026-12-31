"""Train and evaluate credit-default classifiers for the CreditGuard AI prototype.

Model selection is performed on a validation split. The test split is kept out of
model selection and is used only for the final evaluation/reporting step.
"""
from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import calibration_curve
from sklearn.calibration import CalibratedClassifierCV


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "credit_default_clean.csv"
MODEL_DIR = ROOT / "models_fairness"
REPORT_DIR = ROOT / "reports_fairness"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)
TARGET = "default_next_month"
RANDOM_STATE = 42


def make_one_hot_encoder():
    """Support both newer and older scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def choose_f1_threshold(y_true, probabilities):
    """Choose a classification threshold using validation data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    return float(thresholds[int(np.argmax(f1_values))])


def build_preprocessor(numeric_columns, categorical_columns):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder()),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns),
    ])


def save_evaluation_plots(y_true, probabilities, predictions):
    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#1E1E1E")
    ax.set_facecolor("#1E1E1E")
    ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix", color="white", fontsize=15, pad=15)
    ax.set_xlabel("Predicted", color="white")
    ax.set_ylabel("Actual", color="white")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels([0, 1], color="white")
    ax.set_yticklabels([0, 1], color="white")
    for spine in ax.spines.values():
        spine.set_color("#666666")
    for row in range(2):
        for col in range(2):
            ax.text(
                col, row, str(cm[row, col]), ha="center", va="center",
                color="white" if cm[row, col] > cm.max() / 2 else "#1E1E1E",
                fontsize=13,
            )
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150,
                facecolor=fig.get_facecolor())
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#1E1E1E")
    ax.set_facecolor("#1E1E1E")
    ax.plot(fpr, tpr, color="#60A5FA", linewidth=2.5, label="ROC Curve")
    ax.plot([0, 1], [0, 1], color="#F97316", linestyle="--",
            linewidth=1.5, label="Random Classifier")
    ax.set_title("ROC Curve", color="white", fontsize=15, pad=15)
    ax.set_xlabel("False Positive Rate", color="white")
    ax.set_ylabel("True Positive Rate", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#666666")
    ax.grid(True, linestyle="--", alpha=0.25, color="#666666")
    legend = ax.legend(facecolor="#252525", edgecolor="#666666")
    for item in legend.get_texts():
        item.set_color("white")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "roc_curve.png", dpi=150,
                facecolor=fig.get_facecolor())
    plt.close(fig)

    # Calibration plot: checks whether predicted probabilities match observed rates.
    observed_fraction, mean_predicted = calibration_curve(
        y_true, probabilities, n_bins=10, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#1E1E1E")
    ax.set_facecolor("#1E1E1E")
    ax.plot(mean_predicted, observed_fraction, marker="o", linewidth=2,
            color="#34D399", label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#F97316",
            label="Perfect calibration")
    ax.set_title("Probability Calibration", color="white", fontsize=15)
    ax.set_xlabel("Mean predicted probability", color="white")
    ax.set_ylabel("Observed default rate", color="white")
    ax.tick_params(colors="white")
    ax.grid(True, alpha=0.2)
    legend = ax.legend(facecolor="#252525", edgecolor="#666666")
    for item in legend.get_texts():
        item.set_color("white")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "calibration_curve.png", dpi=150,
                facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. First run: python -m src.data"
        )

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing from the dataset.")

    X = df.drop(columns=[TARGET, "ID", "X2"], errors="ignore")
    y = df[TARGET].astype(int)
    if y.nunique() != 2:
        raise ValueError("The target must contain exactly two classes (0 and 1).")

    categorical = [c for c in ["X2", "X3", "X4"] if c in X.columns]
    numeric = [c for c in X.columns if c not in categorical]
    preprocessor = build_preprocessor(numeric, categorical)

    # 60% training, 20% validation, 20% final test; all splits preserve class balance.
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25,
        random_state=RANDOM_STATE, stratify=y_train_full
    )

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=350, min_samples_leaf=3, max_features="sqrt",
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=350, min_samples_leaf=3, max_features="sqrt",
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.07, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=RANDOM_STATE
        ),
    }

    validation_results = []
    fitted_models = {}
    validation_thresholds = {}

    print("Training candidate models and comparing validation performance...")
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocess", clone(preprocessor)),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        val_probability = pipeline.predict_proba(X_val)[:, 1]
        threshold = choose_f1_threshold(y_val, val_probability)
        val_prediction = (val_probability >= threshold).astype(int)

        val_tn, val_fp, val_fn, val_tp = confusion_matrix(
            y_val, val_prediction, labels=[0, 1]
        ).ravel()
        row = {
            "model": name,
            "validation_roc_auc": float(roc_auc_score(y_val, val_probability)),
            "validation_average_precision": float(
                average_precision_score(y_val, val_probability)
            ),
            "validation_precision": float(
                precision_score(y_val, val_prediction, zero_division=0)
            ),
            "validation_recall": float(
                recall_score(y_val, val_prediction, zero_division=0)
            ),
            "validation_f1": float(f1_score(y_val, val_prediction, zero_division=0)),
            "true_positives": int(val_tp),
            "true_negatives": int(val_tn),
            "false_positives": int(val_fp),
            "false_negatives": int(val_fn),
            "threshold": threshold,
        }
        validation_results.append(row)
        fitted_models[name] = pipeline
        validation_thresholds[name] = threshold
        print(row)

    # Critical: select using validation ROC-AUC, never using test-set results.
    best_validation_row = max(
        validation_results, key=lambda item: item["validation_roc_auc"]
    )
    best_name = best_validation_row["model"]

    print("Calibrating selected model using 5-fold cross-validation...")

    calibrated_pipeline = CalibratedClassifierCV(
        estimator=clone(fitted_models[best_name]),
        method="sigmoid",
        cv=5
    )

    calibrated_pipeline.fit(X_train, y_train)

    best_pipeline = calibrated_pipeline

    # Select threshold using calibrated validation probabilities.
    val_probability = best_pipeline.predict_proba(X_val)[:, 1]
    best_threshold = choose_f1_threshold(y_val, val_probability)

    print(f"\nSelected using validation ROC-AUC: {best_name}")
    print(f"Validation-selected threshold: {best_threshold:.4f}")
    print("Evaluating the selected model on the untouched test split...")

    # The test split is used only after model and threshold selection are complete.
    test_probability = best_pipeline.predict_proba(X_test)[:, 1]
    test_prediction = (test_probability >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_prediction, labels=[0, 1]).ravel()

        # Group-level fairness evaluation using the original sensitive feature.
    # X2 is not used by the model; it is used only for evaluation.
    sensitive_test = df.loc[X_test.index, "X2"]

    group_fairness = {}

    for group in sorted(sensitive_test.dropna().unique()):
        mask = (sensitive_test == group).to_numpy()

        group_actual = y_test.to_numpy()[mask]
        group_predicted = test_prediction[mask]

        group_tn, group_fp, group_fn, group_tp = confusion_matrix(
            group_actual,
            group_predicted,
            labels=[0, 1]
        ).ravel()

        group_fairness[str(group)] = {
            "sample_count": int(mask.sum()),
            "true_positives": int(group_tp),
            "true_negatives": int(group_tn),
            "false_positives": int(group_fp),
            "false_negatives": int(group_fn),
            "true_positive_rate": float(
                group_tp / (group_tp + group_fn)
            ) if (group_tp + group_fn) else 0.0,
            "false_positive_rate": float(
                group_fp / (group_fp + group_tn)
            ) if (group_fp + group_tn) else 0.0,
            "false_negative_rate": float(
                group_fn / (group_fn + group_tp)
            ) if (group_fn + group_tp) else 0.0,
            "selection_rate": float(group_predicted.mean()),
        }

    print("\\nGroup-level fairness results:")
    print(json.dumps(group_fairness, indent=2))

    test_metrics = {
        "model": best_name,
        "roc_auc": float(roc_auc_score(y_test, test_probability)),
        "average_precision": float(average_precision_score(y_test, test_probability)),
        "precision": float(precision_score(y_test, test_prediction, zero_division=0)),
        "recall": float(recall_score(y_test, test_prediction, zero_division=0)),
        "f1": float(f1_score(y_test, test_prediction, zero_division=0)),
        "brier_score": float(brier_score_loss(y_test, test_probability)),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "threshold": best_threshold,
    }

    # Keep the existing dashboard's expected fields in `results`.
    # The selected model's row contains final test metrics; other rows contain
    # validation metrics and are clearly labelled as validation-only.
    dashboard_results = []
    for row in validation_results:
        if row["model"] == best_name:
            dashboard_results.append({**test_metrics, "evaluation_split": "test"})
        else:
            dashboard_results.append({
                "model": row["model"],
                "roc_auc": row["validation_roc_auc"],
                "average_precision": row["validation_average_precision"],
                "precision": row["validation_precision"],
                "recall": row["validation_recall"],
                "f1": row["validation_f1"],
                "true_positives": row["true_positives"],
                "true_negatives": row["true_negatives"],
                "false_positives": row["false_positives"],
                "false_negatives": row["false_negatives"],
                "threshold": row["threshold"],
                "evaluation_split": "validation",
            })
    dashboard_results.sort(key=lambda item: item["roc_auc"], reverse=True)

    joblib.dump(best_pipeline, MODEL_DIR / "creditguard_model.joblib")

    metrics_data = {
        "best_model": best_name,
        "best_threshold": best_threshold,
        "selection_metric": "validation_roc_auc",
        "test_metrics": test_metrics,
        "group_fairness": group_fairness,
        "results": dashboard_results,
    }

    # Permutation importance is computed on the held-out test data for interpretation.
    print("Calculating permutation feature importance...")
    importance = permutation_importance(
        best_pipeline, X_test, y_test, n_repeats=5,
        random_state=RANDOM_STATE, scoring="roc_auc", n_jobs=1
    )
    feature_importance = [
        {"feature": str(feature), "importance": float(score)}
        for feature, score in zip(X_test.columns, importance.importances_mean)
    ]
    feature_importance.sort(key=lambda item: item["importance"], reverse=True)
    metrics_data["feature_importance"] = feature_importance

    # SHAP KernelExplainer keeps explanations in original input-feature space.
    print("Generating SHAP explanations (this may take a few minutes)...")
    background_data = X_train.sample(n=min(30, len(X_train)), random_state=RANDOM_STATE)
    background_data.to_csv(MODEL_DIR / "shap_background.csv", index=False)
    explain_data = X_test.sample(n=min(10, len(X_test)), random_state=RANDOM_STATE)

    def predict_default_probability(data):
        input_data = pd.DataFrame(data, columns=X_test.columns)
        return best_pipeline.predict_proba(input_data)[:, 1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.KernelExplainer(predict_default_probability, background_data)
        shap_values = explainer.shap_values(explain_data, nsamples=100)

    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]

    if shap_values.ndim != 2 or shap_values.shape[1] != len(X_test.columns):
        raise ValueError(f"Unexpected SHAP output shape: {shap_values.shape}")

    shap_global_importance = [
        {"feature": str(feature), "importance": float(score)}
        for feature, score in zip(
            X_test.columns, np.mean(np.abs(shap_values), axis=0)
        )
    ]
    shap_global_importance.sort(
        key=lambda item: item["importance"], reverse=True
    )

    predicted_probabilities = predict_default_probability(explain_data)
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    shap_examples = []
    for i in range(len(explain_data)):
        contributions = [
            {"feature": str(feature), "shap_value": float(shap_values[i, j])}
            for j, feature in enumerate(X_test.columns)
        ]
        contributions.sort(
            key=lambda item: abs(item["shap_value"]), reverse=True
        )
        shap_examples.append({
            "applicant_number": i + 1,
            "predicted_default_probability": float(predicted_probabilities[i]),
            "base_value": base_value,
            "contributions": contributions,
        })

    metrics_data["shap_global_importance"] = shap_global_importance
    metrics_data["shap_examples"] = shap_examples
    (REPORT_DIR / "metrics.json").write_text(
        json.dumps(metrics_data, indent=4), encoding="utf-8"
    )

    (REPORT_DIR / "classification_report.txt").write_text(
        classification_report(y_test, test_prediction, zero_division=0),
        encoding="utf-8",
    )
    save_evaluation_plots(y_test, test_probability, test_prediction)

    print("\nTraining and evaluation completed.")
    print(f"Selected model: {best_name}")
    print(f"Validation-selected threshold: {best_threshold:.4f}")
    print(f"Final test ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"Final test average precision: {test_metrics['average_precision']:.4f}")
    print(f"Final test Brier score: {test_metrics['brier_score']:.4f}")
    print("Saved model: models/creditguard_model.joblib")
    print("Saved reports: reports/metrics.json and evaluation plots")


if __name__ == "__main__":
    main()
