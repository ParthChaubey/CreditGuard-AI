from pathlib import Path
from io import BytesIO
from datetime import datetime
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import streamlit as st
from app.database import (
    initialize_database,
    save_prediction,
    get_recent_predictions,
    get_database_summary,
    get_prediction_details,
)
initialize_database()

# -----------------------------
# Project paths (supports app at project root or one folder below it)
# -----------------------------
APP_DIR = Path(__file__).resolve().parent
ROOT = next(
    (candidate for candidate in (APP_DIR, APP_DIR.parent) if (candidate / "models").exists() or (candidate / "reports").exists()),
    APP_DIR,
)
MODEL_PATH = ROOT / "models" / "creditguard_model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"

# If the app is run as a standalone file, allow a sibling metrics.json as fallback.
if not METRICS_PATH.exists() and (APP_DIR / "metrics.json").exists():
    METRICS_PATH = APP_DIR / "metrics.json"

st.set_page_config(
    page_title="CreditGuard AI | Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Design system
# -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --ink:#e8eef8; --muted:#91a0b7; --panel:#111d30; --line:#263750; --accent:#50d6bd; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background: radial-gradient(circle at 80% -10%, #173454 0, #0a1423 38%, #08111e 78%); color:var(--ink); }
    [data-testid="stHeader"] { background:rgba(8,17,30,.72); }
    [data-testid="stSidebar"] { background:#0b1727; border-right:1px solid #20324a; }
    [data-testid="stSidebar"] * { color:#dce6f4; }
    h1,h2,h3 { font-family:'Manrope',sans-serif; letter-spacing:-.035em; color:#f2f6fc; }
    h1 { font-size:2.25rem !important; font-weight:800 !important; }
    h2 { font-size:1.45rem !important; font-weight:750 !important; }
    h3 { font-size:1.05rem !important; font-weight:700 !important; }
    p, label, .stCaption { color:#aab8cb; }
    .hero { padding:1.35rem 1.5rem; border:1px solid #29415d; border-radius:18px; background:linear-gradient(115deg,rgba(24,49,77,.96),rgba(14,29,48,.94)); margin-bottom:1.1rem; }
    .eyebrow { color:#55d8c0; text-transform:uppercase; letter-spacing:.16em; font-size:.68rem; font-weight:800; }
    .hero-title { font-family:'Manrope',sans-serif; font-size:2rem; line-height:1.15; font-weight:800; color:#f4f8ff; margin:.35rem 0; }
    .hero-sub { color:#aabbd0; font-size:.92rem; max-width:760px; }
    .metric-card { background:linear-gradient(145deg,#14243a,#101c2e); border:1px solid #2a3d57; border-radius:15px; padding:1rem 1.1rem; min-height:112px; }
    .metric-label { color:#91a4bc; font-size:.76rem; font-weight:700; text-transform:uppercase; letter-spacing:.08em; }
    .metric-value { color:#f4f8ff; font-family:'Manrope',sans-serif; font-size:1.65rem; font-weight:800; margin-top:.35rem; }
    .metric-note { color:#8ea1b9; font-size:.76rem; margin-top:.15rem; }
    .section-kicker { color:#50d6bd; font-size:.7rem; text-transform:uppercase; letter-spacing:.14em; font-weight:800; margin-bottom:.15rem; }
    .risk-pill { display:inline-block; padding:.38rem .72rem; border-radius:999px; font-size:.78rem; font-weight:800; letter-spacing:.04em; }
    .risk-high { background:rgba(255,104,117,.13); color:#ff8d98; border:1px solid rgba(255,104,117,.35); }
    .risk-low { background:rgba(80,214,189,.12); color:#63e1c9; border:1px solid rgba(80,214,189,.35); }
    div.stButton > button[kind="primary"] { background:linear-gradient(90deg,#26bda8,#50d6bd); color:#06201d; border:0; border-radius:10px; font-weight:800; min-height:2.8rem; }
    div.stButton > button[kind="primary"]:hover { background:#72ead4; color:#06201d; }
    [data-testid="stMetric"] { background:#122239; border:1px solid #2a3d57; padding:14px 16px; border-radius:13px; }
    [data-testid="stDataFrame"] { border:1px solid #293c55; border-radius:12px; }
    .stProgress > div > div > div > div { background:#50d6bd; }
    hr { border-color:#263750; }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURE_NAMES = {
    "X1": "Credit Limit", "X2": "Recorded Sex Code", "X3": "Education Code",
    "X4": "Marital Status Code", "X5": "Age", "X6": "Recent Repayment Status",
    "X7": "Repayment Status · Month 2", "X8": "Repayment Status · Month 3",
    "X9": "Repayment Status · Month 4", "X10": "Repayment Status · Month 5",
    "X11": "Repayment Status · Month 6", "X12": "Bill Amount · Month 1",
    "X13": "Bill Amount · Month 2", "X14": "Bill Amount · Month 3",
    "X15": "Bill Amount · Month 4", "X16": "Bill Amount · Month 5",
    "X17": "Bill Amount · Month 6", "X18": "Payment Amount · Month 1",
    "X19": "Payment Amount · Month 2", "X20": "Payment Amount · Month 3",
    "X21": "Payment Amount · Month 4", "X22": "Payment Amount · Month 5",
    "X23": "Payment Amount · Month 6",
}


def load_json(path):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        st.error(f"Could not read {path.name}: {exc}")
        return {}


@st.cache_resource(show_spinner="Loading the trained model...")
def load_model(path_string, modified_time):
    return joblib.load(path_string)


metrics = load_json(METRICS_PATH)
model = None
model_error = None
if MODEL_PATH.exists():
    try:
        model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    except Exception as exc:
        model_error = str(exc)

# -----------------------------
# Header
# -----------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Credit risk intelligence · Research prototype</div>
      <div class="hero-title">CreditGuard <span style="color:#50d6bd">AI</span></div>
      <div class="hero-sub">A machine-learning interface for exploring credit-default probability, model performance and feature-level explanations.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if model is None:
    if model_error:
        st.error(f"The model file exists but could not be loaded: {model_error}")
    else:
        st.warning("Trained model not found. Expected: `models/creditguard_model.joblib` relative to the project root.")
if not metrics:
    st.warning(f"Metrics file not found or unreadable. Expected: `{METRICS_PATH}`")

st.info(
    "Research disclaimer: this is an educational prototype based on a historical Taiwan credit-card dataset (2005). "
    "It is not validated for current populations, other countries, or real lending decisions. Do not use it to approve, reject, price, or otherwise make decisions about real applicants."
)

# -----------------------------
# Sidebar: all original 23 input fields retained
# -----------------------------
with st.sidebar:
    st.markdown("### Applicant profile")
    st.caption("Enter the historical input variables used by the trained model.")
    with st.form("applicant_form"):
        st.markdown("**Credit and demographics**")
        limit_bal = st.number_input("Credit limit (NT dollars)", min_value=1000, max_value=1000000, value=100000, step=5000)
        sex = st.selectbox("Recorded sex", [1, 2], format_func=lambda x: {1: "Male (dataset code 1)", 2: "Female (dataset code 2)"}[x])
        education_labels = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other", 5: "Unknown (code 5)", 6: "Unknown (code 6)", 0: "Unspecified (code 0)"}
        education = st.selectbox("Education", [1, 2, 3, 4, 5, 6, 0], index=1, format_func=lambda x: education_labels[x])
        marriage_labels = {1: "Married", 2: "Single", 3: "Other", 0: "Unspecified (code 0)"}
        marriage = st.selectbox("Marital status", [1, 2, 3, 0], index=1, format_func=lambda x: marriage_labels[x])
        age = st.slider("Age", 21, 79, 30)
        st.markdown("**Repayment status history**")
        pay_labels = {-2: "No consumption", -1: "Paid duly", 0: "Revolving credit", **{i: f"Payment delay: {i} month(s)" for i in range(1, 10)}}
        pay_options = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        pay_0 = st.selectbox("Most recent month · PAY_0", pay_options, index=2, format_func=lambda x: f"{pay_labels[x]} (code {x})")
        pay_2 = st.selectbox("Previous month · PAY_2", pay_options, index=2, format_func=lambda x: f"{pay_labels[x]} (code {x})")
        pay_3 = st.selectbox("Three months ago · PAY_3", pay_options, index=2, format_func=lambda x: f"{pay_labels[x]} (code {x})")
        pay_4 = st.selectbox("Four months ago · PAY_4", pay_options, index=2, format_func=lambda x: f"{pay_labels[x]} (code {x})")
        pay_5 = st.selectbox("Five months ago · PAY_5", pay_options, index=2, format_func=lambda x: f"{pay_labels[x]} (code {x})")
        pay_6 = st.selectbox("Six months ago · PAY_6", pay_options, index=2, format_func=lambda x: f"{pay_labels[x]} (code {x})")
        st.markdown("**Bill amounts · NT dollars**")
        bill_1 = st.number_input("Latest bill", min_value=0, value=50000, step=1000)
        bill_2 = st.number_input("Previous bill", min_value=0, value=48000, step=1000)
        bill_3 = st.number_input("Bill · 3 months ago", min_value=0, value=45000, step=1000)
        bill_4 = st.number_input("Bill · 4 months ago", min_value=0, value=42000, step=1000)
        bill_5 = st.number_input("Bill · 5 months ago", min_value=0, value=40000, step=1000)
        bill_6 = st.number_input("Bill · 6 months ago", min_value=0, value=38000, step=1000)
        st.markdown("**Payment amounts · NT dollars**")
        pay_amt_1 = st.number_input("Latest payment", min_value=0, value=5000, step=500)
        pay_amt_2 = st.number_input("Previous payment", min_value=0, value=4500, step=500)
        pay_amt_3 = st.number_input("Payment · 3 months ago", min_value=0, value=4000, step=500)
        pay_amt_4 = st.number_input("Payment · 4 months ago", min_value=0, value=3500, step=500)
        pay_amt_5 = st.number_input("Payment · 5 months ago", min_value=0, value=3000, step=500)
        pay_amt_6 = st.number_input("Payment · 6 months ago", min_value=0, value=2500, step=500)
        submitted = st.form_submit_button("Run risk estimate", type="primary", use_container_width=True, disabled=model is None or not metrics)

    st.caption("All 23 model features are retained. Inputs are mapped to X1–X23 in the original training order.")

row = {
    "LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": education, "MARRIAGE": marriage, "AGE": age,
    "PAY_0": pay_0, "PAY_2": pay_2, "PAY_3": pay_3, "PAY_4": pay_4, "PAY_5": pay_5, "PAY_6": pay_6,
    "BILL_AMT1": bill_1, "BILL_AMT2": bill_2, "BILL_AMT3": bill_3, "BILL_AMT4": bill_4,
    "BILL_AMT5": bill_5, "BILL_AMT6": bill_6,
    "PAY_AMT1": pay_amt_1, "PAY_AMT2": pay_amt_2, "PAY_AMT3": pay_amt_3,
    "PAY_AMT4": pay_amt_4, "PAY_AMT5": pay_amt_5, "PAY_AMT6": pay_amt_6,
}
input_df = pd.DataFrame([row])
input_df.columns = [f"X{i}" for i in range(1, 24)]

if submitted and model is not None:
    try:
        probability = float(model.predict_proba(input_df)[0, 1])
        threshold = float(metrics.get("best_threshold", 0.5))
        prediction = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "probability": probability,
            "threshold": threshold,
            "classification": "Higher risk" if probability >= threshold else "Lower risk",
            "inputs": row.copy(),
        }
        # Calculate a live SHAP explanation for this exact applicant.
        # The background sample is created and saved by src/train.py.
        background_path = ROOT / "models" / "shap_background.csv"
        try:
            if not background_path.exists():
                raise FileNotFoundError(
                    "models/shap_background.csv was not found. Run: python -m src.train"
                )

            import shap

            background_df = pd.read_csv(background_path)

            if list(background_df.columns) != list(input_df.columns):
                raise ValueError(
                    "SHAP background columns do not match the app's X1-X23 input columns. "
                    "Check the training dataset feature names and order."
                )

            def predict_default_probability(data):
                batch = pd.DataFrame(data, columns=input_df.columns)
                return model.predict_proba(batch)[:, 1]

            explainer = shap.KernelExplainer(
                predict_default_probability,
                background_df
            )
            live_shap_values = explainer.shap_values(
                input_df,
                nsamples=100
            )

            if isinstance(live_shap_values, list):
                live_shap_values = live_shap_values[-1]

            live_shap_values = np.asarray(live_shap_values)
            if live_shap_values.ndim == 3:
                live_shap_values = live_shap_values[0, :, -1]
            elif live_shap_values.ndim == 2:
                live_shap_values = live_shap_values[0, :]

            if live_shap_values.ndim != 1 or len(live_shap_values) != len(input_df.columns):
                raise ValueError(
                    f"Unexpected SHAP output shape: {live_shap_values.shape}"
                )

            prediction["shap_contributions"] = [
                {"feature": feature, "shap_value": float(value)}
                for feature, value in zip(input_df.columns, live_shap_values)
            ]
            prediction["shap_base_value"] = float(
                np.asarray(explainer.expected_value).reshape(-1)[-1]
            )
        except Exception as shap_exc:
            prediction["shap_error"] = str(shap_exc)

        # Save prediction permanently in SQLite
        save_prediction(prediction)

        # Keep the latest prediction available for the current session
        st.session_state["last_prediction"] = prediction
    except Exception as exc:
        st.error(f"Prediction failed. Check that the model was trained with the same 23 input columns and order. Details: {exc}")

# -----------------------------
# Prediction result
# -----------------------------
result = st.session_state.get("last_prediction")
# Restore the latest prediction after an app restart
if result is None:
    saved_records = get_recent_predictions(limit=1)

    if saved_records:
        latest = get_prediction_details(saved_records[0]["id"])

        if latest:
            result = {
                "timestamp": latest["timestamp"],
                "probability": latest["default_probability"],
                "threshold": latest["decision_threshold"],
                "classification": latest["classification"],
                "inputs": latest["applicant_inputs"],
                "shap_contributions": latest["shap_contributions"],
            }

            st.session_state["last_prediction"] = result
if result:
    probability = result["probability"]
    threshold = result["threshold"]
    higher_risk = probability >= threshold
    st.markdown('<div class="section-kicker">Applicant assessment</div>', unsafe_allow_html=True)
    st.header("Risk estimate")
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated default probability", f"{probability:.1%}")
    c2.metric("Model classification", "Higher risk" if higher_risk else "Lower risk")
    c3.metric("Decision threshold", f"{threshold:.1%}")
    st.progress(max(0.0, min(1.0, probability)))
    st.markdown(
        f'<span class="risk-pill {"risk-high" if higher_risk else "risk-low"}">{"ABOVE THRESHOLD" if higher_risk else "BELOW THRESHOLD"}</span>',
        unsafe_allow_html=True,
    )
    st.caption("This label is the model's threshold-based classification, not a credit decision or a reliable assessment of an actual person.")
else:
    st.markdown('<div class="section-kicker">Live workspace</div>', unsafe_allow_html=True)
    st.header("Applicant risk assessment")
    st.write("Enter the applicant variables in the left panel and select **Run risk estimate** to generate a model prediction.")

# -----------------------------
# Live local sensitivity (not SHAP)
# -----------------------------
if result and model is not None:
    st.divider()
    st.markdown('<div class="section-kicker">Applicant-specific interpretation</div>', unsafe_allow_html=True)
    st.header("Which inputs move this estimate?")
    st.caption("One-feature-at-a-time sensitivity: each input is changed while all other inputs are held constant. This is a diagnostic, not SHAP, causality, or proof that changing a real person's attribute changes their true risk.")

    current = pd.DataFrame([result["inputs"]])
    current.columns = [f"X{i}" for i in range(1, 24)]
    current_probability = float(model.predict_proba(current)[0, 1])
    perturbations = {
        "X1": max(1000, int(result["inputs"]["LIMIT_BAL"] * 0.8)),
        "X5": max(21, min(79, int(result["inputs"]["AGE"]) - 5 if result["inputs"]["AGE"] > 25 else int(result["inputs"]["AGE"]) + 5)),
        "X6": -1 if result["inputs"]["PAY_0"] != -1 else 1,
        "X7": -1 if result["inputs"]["PAY_2"] != -1 else 1,
        "X8": -1 if result["inputs"]["PAY_3"] != -1 else 1,
        "X9": -1 if result["inputs"]["PAY_4"] != -1 else 1,
        "X10": -1 if result["inputs"]["PAY_5"] != -1 else 1,
        "X11": -1 if result["inputs"]["PAY_6"] != -1 else 1,
        "X12": int(result["inputs"]["BILL_AMT1"] * 0.8),
        "X13": int(result["inputs"]["BILL_AMT2"] * 0.8),
        "X14": int(result["inputs"]["BILL_AMT3"] * 0.8),
        "X15": int(result["inputs"]["BILL_AMT4"] * 0.8),
        "X16": int(result["inputs"]["BILL_AMT5"] * 0.8),
        "X17": int(result["inputs"]["BILL_AMT6"] * 0.8),
        "X18": int(result["inputs"]["PAY_AMT1"] * 1.2),
        "X19": int(result["inputs"]["PAY_AMT2"] * 1.2),
        "X20": int(result["inputs"]["PAY_AMT3"] * 1.2),
        "X21": int(result["inputs"]["PAY_AMT4"] * 1.2),
        "X22": int(result["inputs"]["PAY_AMT5"] * 1.2),
        "X23": int(result["inputs"]["PAY_AMT6"] * 1.2),
    }
    sensitivity_rows = []
    for feature, alternate_value in perturbations.items():
        changed = current.copy()
        changed.loc[0, feature] = alternate_value
        changed_probability = float(model.predict_proba(changed)[0, 1])
        sensitivity_rows.append({
            "Feature": FEATURE_NAMES.get(feature, feature),
            "Current value": current.loc[0, feature],
            "Test value": alternate_value,
            "Probability change (percentage points)": (changed_probability - current_probability) * 100,
        })
    sensitivity_df = pd.DataFrame(sensitivity_rows)
    sensitivity_df["Absolute change"] = sensitivity_df["Probability change (percentage points)"].abs()
    sensitivity_df = sensitivity_df.sort_values("Absolute change", ascending=False).head(10)
    st.dataframe(
        sensitivity_df.drop(columns=["Absolute change"]).style.format({"Probability change (percentage points)": "{:+.2f}"}),
        use_container_width=True,
        hide_index=True,
    )

# -----------------------------
# Live SHAP explanation for the current applicant
# -----------------------------
if result:
    st.divider()
    st.markdown('<div class="section-kicker">Live explainable AI</div>', unsafe_allow_html=True)
    st.header("Why did the model produce this estimate?")
    live_contributions = result.get("shap_contributions")

    if live_contributions:
        live_df = pd.DataFrame(live_contributions)
        live_df["label"] = live_df["feature"].map(FEATURE_NAMES).fillna(live_df["feature"])
        live_df["absolute_impact"] = live_df["shap_value"].abs()
        live_plot = live_df.nlargest(10, "absolute_impact").sort_values("shap_value")

        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        colors = ["#ff8d98" if value > 0 else "#50d6bd" for value in live_plot["shap_value"]]
        ax.barh(live_plot["label"], live_plot["shap_value"], color=colors)
        ax.axvline(0, color="#dce6f4", linewidth=.8, alpha=.8)
        ax.set_xlabel("SHAP contribution to predicted default probability", color="#aab8cb")
        ax.tick_params(colors="#aab8cb", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#34465e")
        ax.grid(axis="x", alpha=.18)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        positive = live_df[live_df["shap_value"] > 0].nlargest(5, "shap_value")
        negative = live_df[live_df["shap_value"] < 0].nsmallest(5, "shap_value")
        col_up, col_down = st.columns(2)

        with col_up:
            st.markdown("**Factors pushing the model output higher**")
            if positive.empty:
                st.caption("No positive SHAP contributions for this applicant.")
            else:
                for _, item in positive.iterrows():
                    st.write(f"↑ {item['label']}: +{item['shap_value']:.4f}")

        with col_down:
            st.markdown("**Factors pushing the model output lower**")
            if negative.empty:
                st.caption("No negative SHAP contributions for this applicant.")
            else:
                for _, item in negative.iterrows():
                    st.write(f"↓ {item['label']}: {item['shap_value']:.4f}")

        st.caption(
            "These SHAP values explain this model's output relative to its saved background sample. "
            "They describe model attribution, not causation or a real-world credit decision."
        )
    elif result.get("shap_error"):
        st.warning(
            "The risk estimate was generated, but the live SHAP explanation could not be calculated: "
            + result["shap_error"]
        )
    else:
        st.info("Run a new risk estimate to generate its live SHAP explanation.")

# -----------------------------
# Prediction history and PDF report
# -----------------------------
# Retrieve permanent prediction history from SQLite
database_records = get_recent_predictions(limit=100)

history = [
    {
        "timestamp": item["timestamp"],
        "probability": item["default_probability"],
        "threshold": item["decision_threshold"],
        "classification": item["classification"],
    }
    for item in database_records
]

if history and result is not None:
    st.divider()
    st.markdown('<div class="section-kicker">Session records</div>', unsafe_allow_html=True)
    st.header("Prediction history")
    history_df = pd.DataFrame([
        {"Run time": item["timestamp"], "Default probability": item["probability"], "Threshold": item["threshold"], "Classification": item["classification"]}
        for item in history
    ])
    st.dataframe(
        history_df.style.format({"Default probability": "{:.1%}", "Threshold": "{:.1%}"}),
        use_container_width=True,
        hide_index=True,
    )

    # Build a self-contained, human-readable PDF (model input codes are preserved).
    education_labels = {
        0: "Unspecified", 1: "Graduate school", 2: "University",
        3: "High school", 4: "Other", 5: "Unknown", 6: "Unknown",
    }
    marriage_labels = {0: "Unspecified", 1: "Married", 2: "Single", 3: "Other"}
    repayment_labels = {
        -2: "No consumption", -1: "Paid duly", 0: "Revolving credit",
        **{i: f"Payment delay: {i} month(s)" for i in range(1, 10)},
    }

    def report_value(key, value):
        code = int(value) if key in {"SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"} else value
        if key == "SEX":
            return f"{'Male' if code == 1 else 'Female'} (code {code})"
        if key == "EDUCATION":
            return f"{education_labels.get(code, 'Unrecognized category')} (code {code})"
        if key == "MARRIAGE":
            return f"{marriage_labels.get(code, 'Unrecognized category')} (code {code})"
        if key in {"PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"}:
            return f"{repayment_labels.get(code, 'Unrecognized status')} (code {code})"
        if key == "LIMIT_BAL" or key.startswith("BILL_AMT") or key.startswith("PAY_AMT"):
            return f"NT$ {int(value):,}"
        return str(value)

    field_labels = {
        "LIMIT_BAL": "Credit limit", "SEX": "Sex", "EDUCATION": "Education",
        "MARRIAGE": "Marital status", "AGE": "Age",
        "PAY_0": "Most recent repayment status", "PAY_2": "Repayment status · 2 months ago",
        "PAY_3": "Repayment status · 3 months ago", "PAY_4": "Repayment status · 4 months ago",
        "PAY_5": "Repayment status · 5 months ago", "PAY_6": "Repayment status · 6 months ago",
        "BILL_AMT1": "Latest bill", "BILL_AMT2": "Bill · previous month",
        "BILL_AMT3": "Bill · 3 months ago", "BILL_AMT4": "Bill · 4 months ago",
        "BILL_AMT5": "Bill · 5 months ago", "BILL_AMT6": "Bill · 6 months ago",
        "PAY_AMT1": "Latest payment", "PAY_AMT2": "Payment · previous month",
        "PAY_AMT3": "Payment · 3 months ago", "PAY_AMT4": "Payment · 4 months ago",
        "PAY_AMT5": "Payment · 5 months ago", "PAY_AMT6": "Payment · 6 months ago",
    }

    pdf_buffer = BytesIO()
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(pdf_buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.95, "CreditGuard AI", fontsize=22, weight="bold")
        fig.text(0.08, 0.92, "Educational credit-default risk estimate", fontsize=11)
        fig.text(0.08, 0.885, f"Generated: {result['timestamp']}", fontsize=9)
        fig.text(0.08, 0.83, f"Estimated default probability: {result['probability']:.1%}", fontsize=14, weight="bold")
        fig.text(0.08, 0.80, f"Classification: {result['classification']}", fontsize=11)
        fig.text(0.08, 0.775, f"Decision threshold: {result['threshold']:.1%}", fontsize=10)
        fig.text(0.08, 0.725, "Applicant profile and model inputs", fontsize=13, weight="bold")

        # Two columns keep all 23 original features readable on one page.
        items = list(result["inputs"].items())
        column_x = [0.08, 0.53]
        start_y = 0.69
        row_gap = 0.047
        for index, (key, value) in enumerate(items):
            col = 0 if index < 12 else 1
            row_index = index if index < 12 else index - 12
            y = start_y - row_index * row_gap
            label = field_labels.get(key, key)
            display_value = report_value(key, value)
            fig.text(column_x[col], y, label, fontsize=7.5, weight="bold", color="#334155")
            fig.text(column_x[col], y - 0.018, display_value, fontsize=7.5, color="#0f172a")

        fig.text(
            0.08, 0.075,
            "Research prototype based on historical Taiwan credit-card data (2005). "
            "Not validated for real lending decisions or current populations.",
            fontsize=7, wrap=True,
        )
        plt.axis("off")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    st.download_button(
        "Download latest prediction report (PDF)",
        data=pdf_buffer.getvalue(),
        file_name="creditguard_prediction_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )


# -----------------------------
# Model performance
# -----------------------------
st.divider()
st.markdown('<div class="section-kicker">Model diagnostics</div>', unsafe_allow_html=True)
st.header("Training performance")

validation_results = metrics.get("validation_results", [])
test_metrics = metrics.get("test_metrics", {})
selected_name = metrics.get("best_model", "Not specified")

if validation_results:
    results_df = pd.DataFrame(validation_results)

    # Use validation metrics for every candidate model.
    rename_columns = {
        "model": "Model",
        "validation_roc_auc": "ROC AUC",
        "validation_average_precision": "Avg. precision",
        "validation_precision": "Precision",
        "validation_recall": "Recall",
        "validation_f1": "F1 score",
        "true_positives": "True positives",
        "true_negatives": "True negatives",
        "false_positives": "False positives",
        "false_negatives": "False negatives",
        "threshold": "Threshold",
    }

    display = results_df.rename(columns=rename_columns)

    # Sort by validation ROC-AUC, highest first.
    display = display.sort_values("ROC AUC", ascending=False)

    selected_row = next(
        (r for r in validation_results if r.get("model") == selected_name),
        validation_results[0]
    )

    m1, m2, m3, m4 = st.columns([1.5, 1, 1, 1])

    m1.markdown(
    f"""
    <div style="
        background: #122239;
        border: 1px solid #2a3d57;
        padding: 14px 16px;
        border-radius: 13px;
        min-height: 92px;
    ">
        <div style="color: #aab8cb; font-size: 14px; margin-bottom: 10px;">
            Selected model
        </div>
        <div style="
            color: #f4f8ff;
            font-size: 20px;
            font-weight: 600;
            line-height: 1.3;
            overflow-wrap: anywhere;
        ">
            {selected_name}
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
    m2.metric("Validation ROC AUC", f"{selected_row.get('validation_roc_auc', 0):.3f}")
    m3.metric("Validation precision", f"{selected_row.get('validation_precision', 0):.1%}")
    m4.metric("Validation recall", f"{selected_row.get('validation_recall', 0):.1%}")

    with st.expander("Compare all evaluated models", expanded=False):
        st.caption("All candidate models are compared using validation-set metrics.")
        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True
        )

    # Report final test performance separately.
    if test_metrics:
        st.subheader("Final test-set performance")
        st.caption("These metrics belong only to the selected model, evaluated on the held-out test set.")

        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Test ROC AUC", f"{test_metrics.get('roc_auc', 0):.3f}")
        t2.metric("Test precision", f"{test_metrics.get('precision', 0):.1%}")
        t3.metric("Test recall", f"{test_metrics.get('recall', 0):.1%}")
        t4.metric("Test F1 score", f"{test_metrics.get('f1', 0):.3f}")

        st.caption(
            f"Test threshold: {test_metrics.get('threshold', 0):.4f} | "
            f"Brier score: {test_metrics.get('brier_score', 0):.4f}"
        )
else:
    st.caption("No validation benchmark results were found in metrics.json.")

# -----------------------------
# Explainability: global feature importance and SHAP
# -----------------------------
st.divider()
st.markdown('<div class="section-kicker">Explainable AI</div>', unsafe_allow_html=True)
st.header("What influences the model?")
left, right = st.columns(2)

importance_data = metrics.get("feature_importance", [])
with left:
    st.subheader("Permutation feature importance")
    if importance_data:
        imp = pd.DataFrame(importance_data)
        if {"feature", "importance"}.issubset(imp.columns):
            imp["label"] = imp["feature"].map(FEATURE_NAMES).fillna(imp["feature"])
            imp = imp.sort_values("importance", ascending=True).tail(10)
            fig, ax = plt.subplots(figsize=(7, 5))
            fig.patch.set_alpha(0)
            ax.set_facecolor("none")
            ax.barh(imp["label"], imp["importance"], color="#50d6bd")
            ax.set_xlabel("Change in ROC AUC when feature is permuted", color="#aab8cb")
            ax.tick_params(colors="#aab8cb", labelsize=8)
            for spine in ax.spines.values(): spine.set_color("#34465e")
            ax.grid(axis="x", alpha=.18)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption("Permutation importance measures how much model performance changes when a feature is shuffled. Small negative values can occur from sampling variation; they do not mean a feature has a negative causal effect.")
        else:
            st.warning("Feature-importance data is missing required columns.")
    else:
        st.caption("No permutation feature-importance data is available.")

with right:
    st.subheader("Global SHAP importance")
    shap_data = metrics.get("shap_global_importance", [])
    if shap_data:
        shap_df = pd.DataFrame(shap_data)
        if {"feature", "importance"}.issubset(shap_df.columns):
            shap_df["label"] = shap_df["feature"].map(FEATURE_NAMES).fillna(shap_df["feature"])
            shap_df = shap_df.sort_values("importance", ascending=True).tail(10)
            fig, ax = plt.subplots(figsize=(7, 5))
            fig.patch.set_alpha(0)
            ax.set_facecolor("none")
            ax.barh(shap_df["label"], shap_df["importance"], color="#6d9eff")
            ax.set_xlabel("Mean absolute SHAP value", color="#aab8cb")
            ax.tick_params(colors="#aab8cb", labelsize=8)
            for spine in ax.spines.values(): spine.set_color("#34465e")
            ax.grid(axis="x", alpha=.18)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption("Global SHAP importance summarizes the average magnitude of each feature's contribution across the sampled applicants. It does not establish causation.")
        else:
            st.warning("SHAP global-importance data is missing required columns.")
    else:
        st.caption("No global SHAP data is available.")

examples = metrics.get("shap_examples", [])
if examples:
    st.subheader("Individual applicant explanation · Sample records")
    ids = [item.get("applicant_number") for item in examples if "applicant_number" in item]
    if ids:
        selected_id = st.selectbox("Choose a precomputed sample applicant", ids, key="shap_applicant")
        selected = next(item for item in examples if item.get("applicant_number") == selected_id)
        shap_prob = float(selected.get("predicted_default_probability", 0))
        st.metric("Stored sample prediction", f"{shap_prob:.1%}")
        contributions = pd.DataFrame(selected.get("contributions", []))
        if {"feature", "shap_value"}.issubset(contributions.columns) and not contributions.empty:
            contributions["label"] = contributions["feature"].map(FEATURE_NAMES).fillna(contributions["feature"])
            contributions["absolute_impact"] = contributions["shap_value"].abs()
            plot_df = contributions.nlargest(10, "absolute_impact").sort_values("shap_value")
            fig, ax = plt.subplots(figsize=(10, 5))
            fig.patch.set_alpha(0)
            ax.set_facecolor("none")
            bar_colors = ["#ff8d98" if value > 0 else "#50d6bd" for value in plot_df["shap_value"]]
            ax.barh(plot_df["label"], plot_df["shap_value"], color=bar_colors)
            ax.axvline(0, color="#dce6f4", linewidth=.8, alpha=.8)
            ax.set_xlabel("SHAP contribution (model output scale)", color="#aab8cb")
            ax.tick_params(colors="#aab8cb", labelsize=8)
            for spine in ax.spines.values(): spine.set_color("#34465e")
            ax.grid(axis="x", alpha=.18)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption("Positive SHAP values push the model output upward; negative values push it downward. These are precomputed sample explanations, not explanations for the live applicant entered in the sidebar.")

# -----------------------------
# Optional evaluation artifacts from reports/
# -----------------------------
confusion_path = ROOT / "reports" / "confusion_matrix.png"
roc_path = ROOT / "reports" / "roc_curve.png"
report_path = ROOT / "reports" / "classification_report.txt"
if confusion_path.exists() or roc_path.exists() or report_path.exists():
    st.divider()
    st.markdown('<div class="section-kicker">Evaluation artifacts</div>', unsafe_allow_html=True)
    st.header("Model evaluation details")
    img_cols = st.columns(2)
    if confusion_path.exists():
        with img_cols[0]:
            st.image(str(confusion_path), caption="Confusion matrix", use_container_width=True)
    if roc_path.exists():
        with img_cols[1]:
            st.image(str(roc_path), caption="ROC curve", use_container_width=True)
    if report_path.exists():
        with st.expander("View classification report"):
            st.code(report_path.read_text(encoding="utf-8"), language="text")

st.divider()
st.caption("CreditGuard AI · Educational machine-learning project · Historical dataset: Taiwan credit-card clients (2005)")
