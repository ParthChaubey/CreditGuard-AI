# CreditGuard AI — Credit Default Risk Prediction

An end-to-end educational machine-learning project for estimating credit default risk using the UCI Default of Credit Card Clients dataset.

CreditGuard AI includes data preparation, model comparison, probability calibration, threshold analysis, explainable AI, fairness evaluation and an interactive Streamlit dashboard.

> **Responsible-use disclaimer:** This is an educational research prototype, not a validated credit-scoring product. It must not be used for actual lending, credit eligibility, pricing, collections or other consequential decisions. The underlying dataset describes credit-card clients in Taiwan in 2005 and is not representative of current Indian borrowers.

## Features

- Automated UCI dataset download.
- Data cleaning and duplicate removal.
- Numerical and categorical preprocessing.
- Comparison of multiple machine-learning classifiers.
- Probability calibration using sigmoid calibration.
- Decision-threshold selection using validation data.
- Evaluation using ROC-AUC, average precision, precision, recall, F1 and Brier score.
- SHAP-based local and global explanations.
- Permutation feature importance.
- Confusion matrix, ROC and calibration visualizations.
- SQLite-based prediction history.
- PDF prediction reports.
- Separate fairness-oriented model excluding X2.
- Group-level fairness metrics and bootstrap confidence intervals.

## Project Screenshots

### CreditGuard AI Dashboard

![CreditGuard AI Dashboard](assets/Dashboard.png)

### Model Evaluation

**Confusion Matrix**

![Confusion Matrix](assets/confusion_matrix.png)

**ROC Curve**

![ROC Curve](assets/roc_curve.png)

**Calibration Curve**

![Calibration Curve](assets/calibration_curve.png)

## Model Performance

### Selected Model: HistGradientBoosting

The model was selected based on validation ROC-AUC and evaluated on a separate test set.

| Metric | Test Result |
|---|---:|
| ROC-AUC | 0.7736 |
| Average Precision | 0.5539 |
| Precision | 53.40% |
| Recall | 53.32% |
| F1-score | 0.5336 |
| Brier Score | 0.1360 |
| Decision Threshold | 0.2958 |

### Confusion Matrix Results

| Metric | Count |
|---|---:|
| True Positives | 707 |
| True Negatives | 4,050 |
| False Positives | 617 |
| False Negatives | 619 |

### Model Selection

Four classifiers were compared using validation ROC-AUC:

| Model | Validation ROC-AUC |
|---|---:|
| Logistic Regression | 0.7179 |
| Random Forest | 0.7822 |
| Extra Trees | 0.7809 |
| **HistGradientBoosting** | **0.7842** |

HistGradientBoosting was selected as the final model and evaluated once on the held-out test set.

## Fairness Analysis

A separate fairness-oriented model was trained without feature X2. Its performance and group-level fairness metrics were compared against the original model.

### Paired Bootstrap Comparison

- Bootstrap repetitions: 2,000
- Confidence level: 95%
- Resampling: Paired stratified bootstrap by group and actual outcome.
- Both models were evaluated on the same sampled test observations.

| Fairness Measure | Absolute Gap Reduction | 95% Confidence Interval |
|---|---:|---:|
| True Positive Rate (TPR) | -0.63 percentage points | -3.26 to +3.17 pp |
| False Positive Rate (FPR) | +0.67 percentage points | +0.13 to +1.23 pp |

### Interpretation

- The absolute FPR disparity decreased by approximately 0.67 percentage points. Its confidence interval excludes zero.
- The absolute TPR disparity reduction was not statistically clear because its confidence interval includes zero.
- Removing X2 therefore showed evidence of reduced FPR disparity, but did not establish an overall improvement in fairness.

**Methodological limitation:** The two models use separately selected decision thresholds. This comparison evaluates the complete model systems and does not isolate the causal effect of removing X2. The confidence intervals are conditional on the fitted models and selected thresholds.

## Project structure

```text
CreditGuard-AI/
├── app/
│   ├── database.py
│   └── streamlit_app.py
├── data/
│   └── .gitkeep
├── models/
│   ├── .gitkeep
│   └── shap_background.csv
├── models_fairness/
│   └── shap_background.csv
├── reports/
│   ├── metrics.json
│   ├── classification_report.txt
│   └── evaluation plots
├── reports_fairness/
│   ├── metrics.json
│   ├── group_fairness_comparison.json
│   ├── bootstrap_confidence_intervals.json
│   ├── paired_bootstrap_fairness.json
│   └── threshold_analysis.json
├── src/
│   ├── data.py
│   ├── clean_data.py
│   ├── train.py
│   ├── train_fairness.py
│   ├── compare_fairness.py
│   ├── bootstrap_fairness.py
│   ├── paired_bootstrap_fairness.py
│   └── threshold_analysis.py
├── requirements.txt
├── START_HERE.txt
└── README.md
```

Trained model binaries and downloaded dataset files are generated locally and are not included in the Git repository.

## Installation and setup

### 1. Clone the repository

Open PowerShell and run:

```powershell
git clone https://github.com/ParthChaubey/CreditGuard-AI.git
cd CreditGuard-AI
```
Open the cloned CreditGuard-AI folder in VS Code.

### Requirements

- Windows 10 or 11
- Python 3.11
- Git
- VS Code (recommended)

### 2. Create a virtual environment

Open the project directory in VS Code and run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download the dataset

```powershell
python -m src.data
```

### 5. Clean the dataset

```powershell
python -m src.clean_data
```

This removes exact duplicate rows and creates the cleaned dataset.

### 6. Train the primary model

```powershell
python -m src.train
```

This trains and compares candidate classifiers, selects the best candidate using validation ROC-AUC, calibrates probabilities and evaluates the final model on the held-out test set.

### 7. Train the fairness-oriented model

```powershell
python -m src.train_fairness
```

This trains a separate model excluding X2 from its input features.

### 8. Launch the dashboard

```powershell
python -m streamlit run app/streamlit_app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

## Dataset

**Default of Credit Card Clients Dataset**

Yeh, I-C. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository.

- Dataset ID: 350
- Records: 30,000
- Explanatory features: 23
- Target: Default payment next month

Dataset DOI: https://doi.org/10.24432/C55S3H

Dataset page: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## Machine-learning methodology

### Data preparation

- Remove the ID field from model inputs.
- Remove exact duplicate records.
- Use stratified training, validation and test partitions.
- Fit preprocessing transformations on training data.
- Median imputation and standardization for numerical variables.
- Most-frequent imputation and one-hot encoding for categorical variables.

### Model comparison

The candidate classifiers include:

- Logistic Regression
- Random Forest
- Extra Trees
- HistGradientBoosting

The selected model is determined using validation ROC-AUC.

### Calibration and threshold selection

The selected classifier uses sigmoid probability calibration with five-fold cross-validation on the training data.

The decision threshold is selected using validation predictions. Final test metrics are then calculated using the selected threshold.

### Explainable AI

The project uses:

- SHAP KernelExplainer for local explanations.
- SHAP feature importance for global interpretation.
- Permutation importance for additional feature-importance analysis.

### Fairness evaluation

A separate model excludes X2, the sex feature, from its input variables.

The project compares group-level true-positive rates, false-positive rates, false-negative rates and selection rates. Bootstrap methods are used to estimate uncertainty in fairness comparisons.

Removing a sensitive feature does not guarantee fairness because other features may act as proxies.

## Limitations

1. The dataset is historical and geographically limited to Taiwan.
2. The model is not validated on contemporary Indian credit applicants.
3. Predictive performance does not establish suitability for real lending decisions.
4. The model may produce false positives and false negatives.
5. Removing a sensitive attribute does not eliminate proxy discrimination.
6. Fairness results depend on the chosen metrics, thresholds and evaluation population.
7. Independent external validation and regulatory assessment would be necessary before any consequential application.

## Reproducibility

The raw and cleaned datasets, trained models and generated reports are produced locally through the documented scripts.

The repository excludes large model binaries, virtual environments, local prediction databases and downloaded dataset files.

## Project status

CreditGuard AI is an educational machine-learning and explainability project. Its purpose is to demonstrate an end-to-end predictive modelling workflow, not to provide production-ready credit decisions.