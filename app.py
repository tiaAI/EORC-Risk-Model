"""
Online inference application for the XGBoost-Cox survival risk model.

Model: xgboost-cox-seed3517-fold0 (XGBoost 2.0.3, objective = survival:cox)
Deployment target: Streamlit Community Cloud (https://share.streamlit.io/)

Inference contract (identical to xgboost_model.py):
    1. Select the 10 features in the training order.
    2. Impute missing values with the training-cohort means (scaler mean_).
    3. Standardise with (x - mean_) / scale_ of the training cohort (n = 581).
    4. Build an xgb.DMatrix with the original feature_names.
    5. booster.predict() returns the hazard ratio exp(margin); higher = higher risk.
    6. booster.predict(pred_contribs=True) returns SHAP contributions on the
       margin (log-hazard) scale, plus the bias term in the last column.

Author: model deployment package generated for the revised manuscript.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend required on Streamlit Community Cloud
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

# -----------------------------------------------------------------------------#
# Paths and constants
# -----------------------------------------------------------------------------#
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "xgboost-cox-seed3517-fold0.json"
SCALER_PATH = BASE_DIR / "scaler_params.npz"
REFERENCE_PATH = BASE_DIR / "risk_reference.csv"

FEATURES = [
    "CEA",
    "CA199",
    "PNI",
    "dwi_firstorder_Skewness",
    "subregion2_firstorder_Skewness",
    "subregion4_firstorder_10Percentile",
    "subregion3_firstorder_Kurtosis",
    "t2wi_pca_11",
    "subregion2_firstorder_Variance",
    "t2wi_glrlm_LongRunLowGrayLevelEmphasis",
]

# Display metadata. Defaults are the training-cohort means (scaler mean_), so the
# untouched form reproduces the cohort-average risk profile.
FEATURE_SPEC = [
    dict(key="CEA", label="CEA", unit="ng/mL", group="clinical",
         default=15.277951807228915, lo=0.0, hi=1000.0, step=0.1, fmt="%.3f",
         note="Carcinoembryonic antigen."),
    dict(key="CA199", label="CA19-9", unit="U/mL", group="clinical",
         default=115.6159208261618, lo=0.0, hi=10000.0, step=1.0, fmt="%.3f",
         note="Carbohydrate antigen 19-9."),
    dict(key="PNI", label="PNI (binary indicator)", unit="0 / 1", group="clinical",
         default=0.0, lo=0.0, hi=1.0, step=1.0, fmt="%.0f",
         note="Binary-encoded variable in the training data; select the encoded value."),
    dict(key="dwi_firstorder_Skewness", label="DWI firstorder Skewness", unit="unitless",
         group="radiomic", default=0.2198739516850258, lo=-5.0, hi=5.0, step=0.001, fmt="%.4f",
         note="First-order skewness of the DWI whole-tumour region."),
    dict(key="subregion2_firstorder_Skewness", label="Subregion 2 firstorder Skewness",
         unit="unitless", group="radiomic", default=0.8797931742168675, lo=-5.0, hi=8.0,
         step=0.001, fmt="%.4f", note="First-order skewness of subregion 2."),
    dict(key="subregion4_firstorder_10Percentile", label="Subregion 4 firstorder 10Percentile",
         unit="unitless", group="radiomic", default=0.23243348784165233, lo=-1.0, hi=2.0,
         step=0.0001, fmt="%.4f", note="10th percentile intensity of subregion 4."),
    dict(key="subregion3_firstorder_Kurtosis", label="Subregion 3 firstorder Kurtosis",
         unit="unitless", group="radiomic", default=4.456662927728055, lo=-10.0, hi=30.0,
         step=0.01, fmt="%.4f", note="First-order kurtosis of subregion 3."),
    dict(key="t2wi_pca_11", label="T2WI PCA component 11", unit="unitless",
         group="radiomic", default=-1.0648360526919105, lo=-150.0, hi=150.0, step=0.1,
         fmt="%.4f", note="11th principal component of the T2WI feature space."),
    dict(key="subregion2_firstorder_Variance", label="Subregion 2 firstorder Variance",
         unit="unitless", group="radiomic", default=0.00718173347848537, lo=0.0, hi=0.2,
         step=0.0001, fmt="%.6f", note="First-order variance of subregion 2."),
    dict(key="t2wi_glrlm_LongRunLowGrayLevelEmphasis",
         label="T2WI GLRLM LongRunLowGrayLevelEmphasis", unit="unitless", group="radiomic",
         default=19.926174405154903, lo=0.0, hi=500.0, step=0.01, fmt="%.4f",
         note="GLRLM long-run low-gray-level emphasis of the T2WI region."),
]
SPEC_BY_KEY = {s["key"]: s for s in FEATURE_SPEC}

# 33.3rd / 66.7th percentiles of the 406 training-fold risk scores (n = 406).
LOW_CUTOFF = 0.4116
HIGH_CUTOFF = 1.2279
TRAIN_MEDIAN = 0.661317

PERFORMANCE = [
    ("Training", 406, 108, 0.945616, 0.9236, 0.9677),
    ("Test (internal)", 175, 36, 0.811264, 0.7533, 0.8692),
    ("External validation", 171, 41, 0.755151, 0.6907, 0.8196),
]

# -----------------------------------------------------------------------------#
# Cached assets
# -----------------------------------------------------------------------------#
@st.cache_resource(show_spinner="Loading model and preprocessing parameters ...")
def load_assets():
    booster = xgb.Booster()
    booster.load_model(str(MODEL_PATH))
    params = np.load(str(SCALER_PATH))
    mean = np.asarray(params["mean"], dtype=float)
    scale = np.asarray(params["scale"], dtype=float)
    reference = np.sort(
        pd.read_csv(REFERENCE_PATH)["Predicted_Risk_Score"].to_numpy(dtype=float)
    )
    return booster, mean, scale, reference


def prepare_input(raw, mean, scale):
    """Impute with training means and standardise; returns (DMatrix, scaled array)."""
    x = np.asarray(raw, dtype=float)
    x = np.where(np.isnan(x), mean, x)
    x_scaled = (x - mean) / scale
    dmat = xgb.DMatrix(x_scaled, feature_names=FEATURES)
    return dmat, x_scaled


def predict(booster, dmat):
    """Return hazard ratio and (optionally) SHAP contributions on the margin scale."""
    risk = np.asarray(booster.predict(dmat), dtype=float)
    contrib = None
    try:
        contrib = np.asarray(booster.predict(dmat, pred_contribs=True), dtype=float)
    except Exception:
        # Explanation is optional; never let it break the primary prediction.
        contrib = None
    return risk, contrib


def risk_category(risk):
    if risk < LOW_CUTOFF:
        return "Low risk", "#2e8b57", "below the 33.3rd percentile of the training fold"
    if risk < HIGH_CUTOFF:
        return "Intermediate risk", "#d99a00", "between the 33.3rd and 66.7th percentiles"
    return "High risk", "#c0392b", "at or above the 66.7th percentile of the training fold"


def plot_distribution(reference, risk):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(np.log10(reference), bins=40, color="#7f9fc4", edgecolor="white", alpha=0.9)
    ax.axvline(np.log10(risk), color="#c0392b", linewidth=2.2,
               label=f"Current case ({risk:.4f})")
    ax.axvline(np.log10(LOW_CUTOFF), color="#2e8b57", linewidth=1.4,
               linestyle="--", label="Low / intermediate cut-off")
    ax.axvline(np.log10(HIGH_CUTOFF), color="#8e2f20", linewidth=1.4,
               linestyle="--", label="Intermediate / high cut-off")
    ticks = [-2, -1, 0, 1, 2]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{10 ** t:g}" for t in ticks])
    ax.set_xlabel("Predicted risk score (hazard ratio, log10 scale)")
    ax.set_ylabel("Training-fold cases")
    ax.set_title("Risk score distribution of the training fold (n = 406)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_shap(shap_values):
    order = np.argsort(shap_values)
    labels = [FEATURES[i] for i in order]
    values = shap_values[order]
    colors = ["#c0392b" if v > 0 else "#2b6cb0" for v in values]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(range(len(values)), values, color=colors, alpha=0.9)
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel("SHAP value on the log-hazard (margin) scale")
    ax.set_title("Feature contribution to this individual prediction")
    ax.grid(axis="x", alpha=0.25)
    for i, v in enumerate(values):
        ax.text(v + (0.012 if v >= 0 else -0.012), i, f"{v:+.4f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
    fig.tight_layout()
    return fig


# -----------------------------------------------------------------------------#
# Page layout
# -----------------------------------------------------------------------------#
st.set_page_config(
    page_title="XGBoost-Cox Survival Risk Predictor",
    page_icon="chart_with_upwards_trend",
    layout="wide",
)

booster, mean, scale, reference = load_assets()

st.title("XGBoost-Cox Survival Risk Prediction Model")
st.caption(
    "An online inference tool for the 10-feature clinical-radiomic Cox model "
    "(seed 3517, fold 0). Enter the feature values below to obtain an individual "
    "relative risk score with a model explanation."
)

with st.sidebar:
    st.header("Model summary")
    st.markdown(
        """
        **Algorithm:** XGBoost, `objective = survival:cox`  
        **Features:** 10 (3 clinical + 7 radiomic)  
        **Trees:** 100, `max_depth = 3`, `learning_rate = 0.1`  
        **Standardisation:** training-cohort mean / scale (n = 581)  
        **Output:** hazard ratio = exp(model margin); higher = higher risk
        """
    )
    st.subheader("Discrimination (C-index, 95% CI)")
    perf = pd.DataFrame(PERFORMANCE, columns=[
        "Cohort", "n", "Events", "C-index", "CI lower", "CI upper"
    ])
    st.dataframe(perf, hide_index=True, use_container_width=True)
    st.subheader("Notes")
    st.markdown(
        """
        - Default input values are the training-cohort means.
        - `PNI` is a binary (0/1) indicator in the training data.
        - Values far outside the training range are extrapolations and should be
          interpreted with caution.
        """
    )
    st.divider()
    st.caption(
        "For research use only. This tool is not a medical device and must not be "
        "used as the sole basis for clinical decision-making."
    )

tab_single, tab_batch, tab_info = st.tabs(
    ["Individual prediction", "Batch prediction", "Model information"]
)

# -----------------------------------------------------------------------------#
# Tab 1: individual prediction
# -----------------------------------------------------------------------------#
with tab_single:
    col_clin, col_rad = st.columns([1, 2])
    values = {}

    with col_clin:
        st.subheader("Clinical features")
        for s in (x for x in FEATURE_SPEC if x["group"] == "clinical"):
            if s["key"] == "PNI":
                values[s["key"]] = st.selectbox(
                    s["label"], options=[0, 1], index=0,
                    format_func=lambda v: f"{v} (encoded value {v})",
                    help=s["note"], key="input_PNI",
                )
            else:
                values[s["key"]] = st.number_input(
                    f"{s['label']} ({s['unit']})",
                    min_value=float(s["lo"]), max_value=float(s["hi"]),
                    value=float(s["default"]), step=float(s["step"]),
                    format=s["fmt"], help=s["note"], key=f"input_{s['key']}",
                )

    with col_rad:
        st.subheader("Radiomic features")
        r1, r2 = st.columns(2)
        radiomics = [x for x in FEATURE_SPEC if x["group"] == "radiomic"]
        for i, s in enumerate(radiomics):
            container = r1 if i % 2 == 0 else r2
            with container:
                values[s["key"]] = st.number_input(
                    f"{s['label']} ({s['unit']})",
                    min_value=float(s["lo"]), max_value=float(s["hi"]),
                    value=float(s["default"]), step=float(s["step"]),
                    format=s["fmt"], help=s["note"], key=f"input_{s['key']}",
                )

    st.caption(
        "Input limits are soft guards. The model was trained on standardised values; "
        "extreme inputs produce extrapolated risk scores. Defaults are the training-cohort "
        "means: because the tree ensemble is non-linear, this average-feature profile is "
        "not equivalent to the cohort's median risk score."
    )
    run = st.button("Predict risk", type="primary", use_container_width=True)

    if run:
        raw = np.array([[float(values[k]) for k in FEATURES]], dtype=float)
        dmat, x_scaled = prepare_input(raw, mean, scale)
        risk, contrib = predict(booster, dmat)
        hr = float(risk[0])
        category, color, position = risk_category(hr)
        percentile = float(np.searchsorted(reference, hr, side="right") / len(reference) * 100)

        st.divider()
        st.subheader("Prediction result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted risk score (hazard ratio)", f"{hr:.4f}")
        m2.metric("Log-hazard margin", f"{np.log(hr):+.4f}")
        m3.metric("Training-fold percentile", f"{percentile:.1f} %")

        st.markdown(
            f"""
            <div style="border-left:5px solid {color}; padding:10px 14px;
                        background:rgba(127,127,127,0.08); margin:8px 0;">
              <strong>{category}</strong> &mdash; this score is {position}
              (cut-offs: {LOW_CUTOFF:.4f} and {HIGH_CUTOFF:.4f};
              training-fold median = {TRAIN_MEDIAN:.4f}).
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "The hazard ratio is a relative risk measure (exp of the model margin), "
            "not an absolute probability of an event at a given time point."
        )

        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(plot_distribution(reference, hr), use_container_width=True)
        with c2:
            if contrib is not None:
                shap_row = contrib[0, :len(FEATURES)]
                bias = float(contrib[0, len(FEATURES)])
                st.pyplot(plot_shap(shap_row), use_container_width=True)
                st.caption(
                    f"Consistency check: bias ({bias:+.6f}) + sum of SHAP values "
                    f"({shap_row.sum():+.6f}) = {bias + shap_row.sum():+.6f}; "
                    f"log(hazard ratio) = {np.log(hr):+.6f}."
                )
            else:
                st.info("Individual explanation is unavailable in this runtime.")
        plt.close("all")

        detail = pd.DataFrame({
            "Feature": FEATURES,
            "Input value": [raw[0, i] for i in range(len(FEATURES))],
            "Standardised value": [x_scaled[0, i] for i in range(len(FEATURES))],
            "Cohort mean": mean,
            "Cohort scale": scale,
        })
        if contrib is not None:
            detail["SHAP (log-hazard)"] = contrib[0, :len(FEATURES)]
            detail["Direction"] = np.where(
                contrib[0, :len(FEATURES)] > 0, "Increases risk", "Decreases risk"
            )
        with st.expander("Show preprocessing details and feature contributions"):
            st.dataframe(detail, hide_index=True, use_container_width=True)

# -----------------------------------------------------------------------------#
# Tab 2: batch prediction
# -----------------------------------------------------------------------------#
with tab_batch:
    st.subheader("Batch prediction from a CSV file")
    st.markdown(
        "Upload a CSV containing one column per model feature (column order is "
        "irrelevant). Column names must match the feature names listed in "
        "*Model information*. Missing cells are imputed with the training-cohort means."
    )
    st.code(", ".join(FEATURES), language="text")
    uploaded = st.file_uploader("CSV file", type=["csv"])

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read the CSV file: {exc}")
            st.stop()

        missing = [f for f in FEATURES if f not in df.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
            st.stop()

        data = df[FEATURES].apply(pd.to_numeric, errors="coerce")
        n_missing = int(data.isna().sum().sum())
        raw = data.to_numpy(dtype=float)
        dmat, _ = prepare_input(raw, mean, scale)
        risk, _ = predict(booster, dmat)
        result = df.copy()
        result["Predicted_Risk_Score"] = risk
        result["Log_Hazard_Margin"] = np.log(risk)
        result["Risk_Category"] = [risk_category(v)[0] for v in risk]
        result["Training_Fold_Percentile"] = np.searchsorted(reference, risk, side="right") / len(reference) * 100

        st.success(f"Predictions generated for {len(result)} cases.")
        if n_missing:
            st.warning(f"{n_missing} missing cell(s) were imputed with training-cohort means.")
        st.dataframe(result.head(50), hide_index=True, use_container_width=True)
        st.caption("Preview: first 50 rows. Use the download button for the full result.")
        st.download_button(
            "Download predictions (CSV)",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="risk_predictions.csv",
            mime="text/csv",
        )
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.hist(np.log10(np.clip(risk, 1e-6, None)), bins=30, color="#7f9fc4", edgecolor="white")
        ax.set_xlabel("Predicted risk score (hazard ratio, log10 scale)")
        ax.set_ylabel("Cases")
        ax.set_title("Distribution of batch predictions")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close("all")

# -----------------------------------------------------------------------------#
# Tab 3: model information
# -----------------------------------------------------------------------------#
with tab_info:
    st.subheader("Model configuration")
    st.markdown(
        """
        | Item | Value |
        |---|---|
        | Algorithm | XGBoost 2.0.3 gradient-boosted trees |
        | Objective | `survival:cox` (Cox proportional hazards) |
        | Boosting rounds | 100 |
        | `max_depth` / `learning_rate` | 3 / 0.1 |
        | `subsample` / `colsample_bytree` | 0.8 / 0.8 |
        | `reg_lambda` / `reg_alpha` / `gamma` | 1 / 0 / 0 |
        | Random seed / fold | 3517 / 0 (ShuffleSplit, 5 splits, test_size = 0.3) |
        | Selected features | 10 |
        | Scaler | `StandardScaler` fitted on the complete internal cohort (581 cases) |
        """
    )

    st.subheader("Discrimination performance")
    st.dataframe(perf, hide_index=True, use_container_width=True)
    st.caption(
        "C-index computed with lifelines' concordance_index using the negative risk "
        "score; 95% CI by normal approximation. Reproduced from "
        "cindex_detailed_results.csv."
    )

    st.subheader("Features and preprocessing parameters")
    feat_table = pd.DataFrame({
        "Feature": FEATURES,
        "Group": ["Clinical" if SPEC_BY_KEY[f]["group"] == "clinical" else "Radiomic" for f in FEATURES],
        "Unit": [SPEC_BY_KEY[f]["unit"] for f in FEATURES],
        "Cohort mean (imputation / centring)": mean,
        "Cohort scale (standard deviation)": scale,
        "Default input": [SPEC_BY_KEY[f]["default"] for f in FEATURES],
    })
    st.dataframe(feat_table, hide_index=True, use_container_width=True)

    st.subheader("Inference and explanation")
    st.markdown(
        """
        1. Missing values are imputed with the cohort means, then each feature is
           standardised as `(x - mean) / scale`.
        2. The standardised matrix is wrapped in an `xgb.DMatrix` carrying the
           original feature names, preserving the training-time feature order.
        3. `booster.predict()` applies the Cox `exp` transform, so the output is a
           **hazard ratio** relative to the cohort baseline; larger values indicate
           higher risk (shorter survival). It is not a time-point event probability.
        4. Individual explanations use XGBoost's native `pred_contribs=True`, which
           returns tree SHAP values on the margin (log-hazard) scale plus the bias
           term. This is mathematically the same computation used by
           `shap.TreeExplainer` in the training script, without the `shap` dependency.
        5. Risk strata are defined by the 33.3rd / 66.7th percentiles of the 406
           training-fold risk scores (0.4116 / 1.2279). These are descriptive
           strata, not clinically validated thresholds.
        """
    )

    st.subheader("Files in this deployment")
    st.markdown(
        """
        | File | Purpose |
        |---|---|
        | `app.py` | Streamlit application |
        | `requirements.txt` | Python dependencies |
        | `.python-version` | Python runtime for Streamlit Community Cloud |
        | `xgboost-cox-seed3517-fold0.json` | Trained XGBoost booster |
        | `scaler_params.npz` | `mean_`, `scale_`, `var_`, `n_samples_seen_` |
        | `risk_reference.csv` | 406 training-fold risk scores (reference distribution) |
        """
    )
    st.divider()
    st.caption(
        "For research use only. Not a medical device; not intended to guide "
        "individual clinical decisions without professional judgement."
    )
