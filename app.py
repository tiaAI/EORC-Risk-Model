"""Online inference app for the XGBoost-Cox survival risk model.

Model: xgboost-cox-seed3517-fold0 (XGBoost 2.0.3, survival:cox, seed 3517 / fold 0)
Deploy target: Streamlit Community Cloud (https://share.streamlit.io/)

Inference contract (identical to xgboost_model.py):
    1. Select the 10 features in training order.
    2. Impute missing values with training-cohort means (scaler mean_).
    3. Standardise with (x - mean_) / scale_ (scaler fit on 581 cases).
    4. Build xgb.DMatrix with the original feature_names.
    5. booster.predict() returns the hazard ratio exp(margin); higher = higher risk.
    6. shap.TreeExplainer provides individual SHAP values on the margin scale;
       a force plot is rendered as the model explanation.
"""

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend required on Streamlit Community Cloud
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb

# --------------------------------------------------------------------------- #
# Paths, constants and feature metadata
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "xgboost-cox-seed3517-fold0.json"
SCALER_PATH = BASE_DIR / "scaler_params.npz"
REFERENCE_PATH = BASE_DIR / "risk_reference.csv"

FEATURES = [
    "CEA", "CA199", "PNI",
    "dwi_firstorder_Skewness",
    "subregion2_firstorder_Skewness",
    "subregion4_firstorder_10Percentile",
    "subregion3_firstorder_Kurtosis",
    "t2wi_pca_11",
    "subregion2_firstorder_Variance",
    "t2wi_glrlm_LongRunLowGrayLevelEmphasis",
]

# Preloaded example: case 136 in case_show.csv (DFS = 1, DFS_months = 14.03).
CASE_136 = {
    "CEA": 16.97,
    "CA199": 2.0,
    "PNI": 0,
    "dwi_firstorder_Skewness": -0.254144924,
    "subregion2_firstorder_Skewness": 1.526878775,
    "subregion4_firstorder_10Percentile": 0.236293492,
    "subregion3_firstorder_Kurtosis": 2.294864307,
    "t2wi_pca_11": -6.9796615,
    "subregion2_firstorder_Variance": 0.005487829,
    "t2wi_glrlm_LongRunLowGrayLevelEmphasis": 11.21045531,
}

# Alternative default profile: cohort means (scaler mean_) for continuous features;
# PNI is binary, so its valid default is 0 rather than the cohort mean 0.1446.
COHORT_MEANS = {
    "CEA": 15.277951807228915,
    "CA199": 115.6159208261618,
    "PNI": 0.0,
    "dwi_firstorder_Skewness": 0.2198739516850258,
    "subregion2_firstorder_Skewness": 0.8797931742168675,
    "subregion4_firstorder_10Percentile": 0.23243348784165233,
    "subregion3_firstorder_Kurtosis": 4.456662927728055,
    "t2wi_pca_11": -1.0648360526919105,
    "subregion2_firstorder_Variance": 0.00718173347848537,
    "t2wi_glrlm_LongRunLowGrayLevelEmphasis": 19.926174405154903,
}

FEATURE_SPEC = [
    dict(key="CEA", label="CEA", unit="ng/mL", group="clinical", lo=0.0, hi=1000.0,
         step=0.01, fmt="%.4f", note="Carcinoembryonic antigen."),
    dict(key="CA199", label="CA19-9", unit="U/mL", group="clinical", lo=0.0, hi=10000.0,
         step=0.01, fmt="%.4f", note="Carbohydrate antigen 19-9."),
    dict(key="PNI", label="PNI (binary indicator)", unit="0 / 1", group="clinical",
         lo=0.0, hi=1.0, step=1.0, fmt="%.0f",
         note="Binary-encoded variable in the training data; select the encoded value."),
    dict(key="dwi_firstorder_Skewness", label="DWI firstorder Skewness", unit="unitless",
         group="radiomic", lo=-5.0, hi=5.0, step=0.0001, fmt="%.6f",
         note="First-order skewness of the DWI whole-tumour region."),
    dict(key="subregion2_firstorder_Skewness", label="Subregion 2 firstorder Skewness",
         unit="unitless", group="radiomic", lo=-5.0, hi=8.0, step=0.0001, fmt="%.6f",
         note="First-order skewness of subregion 2."),
    dict(key="subregion4_firstorder_10Percentile",
         label="Subregion 4 firstorder 10Percentile", unit="unitless", group="radiomic",
         lo=-1.0, hi=2.0, step=0.0001, fmt="%.6f",
         note="10th percentile intensity of subregion 4."),
    dict(key="subregion3_firstorder_Kurtosis", label="Subregion 3 firstorder Kurtosis",
         unit="unitless", group="radiomic", lo=-10.0, hi=30.0, step=0.0001, fmt="%.6f",
         note="First-order kurtosis of subregion 3."),
    dict(key="t2wi_pca_11", label="T2WI PCA component 11", unit="unitless",
         group="radiomic", lo=-150.0, hi=150.0, step=0.0001, fmt="%.6f",
         note="11th principal component of the T2WI feature space."),
    dict(key="subregion2_firstorder_Variance", label="Subregion 2 firstorder Variance",
         unit="unitless", group="radiomic", lo=0.0, hi=0.2, step=0.000001, fmt="%.8f",
         note="First-order variance of subregion 2."),
    dict(key="t2wi_glrlm_LongRunLowGrayLevelEmphasis",
         label="T2WI GLRLM LongRunLowGrayLevelEmphasis", unit="unitless",
         group="radiomic", lo=0.0, hi=500.0, step=0.0001, fmt="%.6f",
         note="GLRLM long-run low-gray-level emphasis of the T2WI region."),
]
SPEC_BY_KEY = {s["key"]: s for s in FEATURE_SPEC}

# 33.3rd / 66.7th percentiles of the 406 training-fold risk scores.
LOW_CUTOFF, HIGH_CUTOFF = 0.4116, 1.2279
TRAIN_MEDIAN = 0.661317

PERFORMANCE = [
    ("Training", 406, 108, 0.945616, 0.9236, 0.9677),
    ("Test (internal)", 175, 36, 0.811264, 0.7533, 0.8692),
    ("External validation", 171, 41, 0.755151, 0.6907, 0.8196),
]

# --------------------------------------------------------------------------- #
# Cached assets
# --------------------------------------------------------------------------- #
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
    explainer = shap.TreeExplainer(booster, model_output="raw")
    return booster, mean, scale, reference, explainer


def prepare_input(raw, mean, scale):
    arr = np.asarray(raw, dtype=float)
    x = np.where(np.isnan(arr), mean, arr)
    x_scaled = (x - mean) / scale
    return xgb.DMatrix(x_scaled, feature_names=FEATURES), x_scaled


def risk_category(risk):
    if risk < LOW_CUTOFF:
        return "Low risk", "#2e8b57", "below the 33.3rd percentile of the training fold"
    if risk < HIGH_CUTOFF:
        return "Intermediate risk", "#c98a00", "between the 33.3rd and 66.7th percentiles"
    return "High risk", "#c0392b", "at or above the 66.7th percentile of the training fold"


def render_force_plot(explainer, x_scaled, raw):
    """Return PNG bytes of a SHAP force plot for one case."""
    sv = np.asarray(explainer.shap_values(pd.DataFrame(x_scaled, columns=FEATURES)))
    sv = np.asarray(sv).reshape(len(x_scaled), -1)[0][:len(FEATURES)]
    base = float(np.asarray(explainer.expected_value).ravel()[0])
    display = pd.DataFrame(raw, columns=FEATURES)
    fig = shap.force_plot(
        base, sv, display, matplotlib=True, show=False,
        figsize=(18, 3.2), text_rotation=12, contribution_threshold=0.02,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=170,
                facecolor="white", transparent=False)
    plt.close("all")
    return buf.getvalue(), base, sv


def plot_distribution(reference, risk):
    fig, ax = plt.subplots(figsize=(8, 3.2), facecolor="white")
    ax.hist(np.log10(reference), bins=40, color="#8fa9c9", edgecolor="white", alpha=0.95)
    ax.axvline(np.log10(risk), color="#c0392b", linewidth=2.2,
               label=f"Current case ({risk:.4f})")
    ax.axvline(np.log10(LOW_CUTOFF), color="#2e8b57", linewidth=1.4, linestyle="--")
    ax.axvline(np.log10(HIGH_CUTOFF), color="#8e2f20", linewidth=1.4, linestyle="--")
    ticks = [-2, -1, 0, 1, 2]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{10 ** t:g}" for t in ticks])
    ax.set_xlabel("Predicted risk score (hazard ratio, log10 scale)")
    ax.set_ylabel("Training-fold cases")
    ax.set_title("Reference distribution (n = 406)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Page setup and styling
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="XGBoost-Cox Survival Risk Predictor",
    page_icon="chart_with_upwards_trend",
    layout="wide",
)

CSS = """
<style>
:root {
  --navy: #16345c; --blue: #2b6cb0; --accent: #3f8ed0;
  --ink: #1b2733; --muted: #64748b; --line: #e2e8f0; --bg: #f6f9fc;
}
.main .block-container { padding-top: 1.6rem; max-width: 1240px; }
body, .stApp { font-family: -apple-system, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; }
.stApp { background: var(--bg); }
.hero {
  background: linear-gradient(115deg, #16345c 0%, #25537f 55%, #3f8ed0 100%);
  border-radius: 18px; padding: 26px 32px 22px 32px; margin-bottom: 20px;
  box-shadow: 0 10px 26px rgba(22,52,92,.18); color: #fff;
}
.hero h1 { color: #fff !important; font-size: 27px; font-weight: 700;
           letter-spacing: -.3px; margin: 0 0 7px 0; }
.hero p { color: rgba(255,255,255,.86); font-size: 13.5px; margin: 0; line-height: 1.6; }
.badges { margin-top: 14px; }
.badge { display: inline-block; background: rgba(255,255,255,.15);
         border: 1px solid rgba(255,255,255,.28); border-radius: 999px;
         padding: 4px 12px; font-size: 11px; font-weight: 600;
         letter-spacing: .3px; margin-right: 8px; color: #fff; }
.section-title { font-size: 16px; font-weight: 700; color: var(--navy);
                 border-left: 4px solid var(--accent); padding-left: 10px;
                 margin: 6px 0 14px 0; }
.metric-card { background: #fff; border: 1px solid var(--line); border-radius: 14px;
               padding: 16px 18px; box-shadow: 0 4px 14px rgba(20,40,70,.06);
               border-top: 3px solid var(--blue); }
.metric-card .label { font-size: 11px; color: var(--muted); font-weight: 600;
                      text-transform: uppercase; letter-spacing: .6px; }
.metric-card .value { font-size: 27px; font-weight: 700; color: var(--navy);
                      line-height: 1.25; margin-top: 4px; }
.metric-card .sub { font-size: 11px; color: var(--muted); }
.risk-banner { border-radius: 12px; padding: 13px 18px; margin: 14px 0 16px 0;
               color: #fff; font-size: 14px; font-weight: 600; line-height: 1.6; }
.risk-banner small { display: block; font-weight: 400; font-size: 11.5px;
                     opacity: .9; margin-top: 3px; }
div.stButton > button { border-radius: 10px; font-weight: 600; border: none; }
div.stButton > button[kind="primary"] {
  background: linear-gradient(100deg, #25537f, #3f8ed0); }
div[data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--line); }
div[data-testid="stSidebar"] .stMarkdown h2,
div[data-testid="stSidebar"] .stMarkdown h3 { color: var(--navy); }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { border-radius: 9px 9px 0 0; font-weight: 600;
                               font-size: 13px; padding: 9px 16px; }
hr { border-color: var(--line); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

booster, mean, scale, reference, explainer = load_assets()

st.markdown(
    """
    <div class="hero">
      <h1>XGBoost-Cox Survival Risk Prediction Model</h1>
      <p>An online inference tool for the 10-feature clinical-radiomic Cox survival model.
         Enter the feature values to obtain an individual relative risk score together with
         a SHAP force plot explaining the prediction.</p>
      <div class="badges">
        <span class="badge">XGBOOST-COX</span>
        <span class="badge">10 FEATURES</span>
        <span class="badge">SEED 3517 / FOLD 0</span>
        <span class="badge">SHAP EXPLAINABLE</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Model summary")
    st.markdown(
        """
        **Algorithm:** XGBoost, `survival:cox`  
        **Features:** 10 (3 clinical + 7 radiomic)  
        **Trees:** 100, depth 3, lr 0.1  
        **Scaler:** cohort mean / scale (n = 581)  
        **Output:** hazard ratio = exp(margin)
        """
    )
    st.markdown("#### Discrimination (C-index, 95% CI)")
    perf = pd.DataFrame(PERFORMANCE, columns=[
        "Cohort", "n", "Events", "C-index", "CI lower", "CI upper"
    ])
    st.dataframe(perf, hide_index=True, use_container_width=True)
    st.markdown("#### Notes")
    st.markdown(
        """
        - Preloaded example: **case 136** (DFS event at 14.03 months).
        - `PNI` is a binary (0/1) indicator in the training data.
        - Extreme inputs outside the training range are extrapolations.
        """
    )
    st.divider()
    st.caption(
        "For research use only. Not a medical device; not intended as the sole basis "
        "for clinical decision-making."
    )

tab_single, tab_batch, tab_info = st.tabs(
    ["  Individual prediction  ", "  Batch prediction  ", "  Model information  "]
)

# --------------------------------------------------------------------------- #
# Tab 1: individual prediction
# --------------------------------------------------------------------------- #
with tab_single:
    b1, b2, b3 = st.columns([1.15, 1.15, 4.7])
    with b1:
        if st.button("Load example: case 136", use_container_width=True):
            for k, v in CASE_136.items():
                st.session_state[f"input_{k}"] = v
            st.rerun()
    with b2:
        if st.button("Reset to cohort means", use_container_width=True):
            for k, v in COHORT_MEANS.items():
                st.session_state[f"input_{k}"] = v
            st.rerun()
    with b3:
        st.caption(
            "Preloaded with case 136 from case_show.csv (DFS = 1, 14.03 months). "
            "Predicted HR = 4.0223; 86.7th percentile of the training fold."
        )

    col_clin, col_rad = st.columns([1, 2])
    values = {}
    with col_clin:
        st.markdown('<div class="section-title">Clinical features</div>', unsafe_allow_html=True)
        for s in (x for x in FEATURE_SPEC if x["group"] == "clinical"):
            if s["key"] == "PNI":
                options = [0, 1]
                idx = options.index(int(st.session_state.get("input_PNI", CASE_136["PNI"])))
                values[s["key"]] = st.selectbox(
                    s["label"], options=options, index=idx,
                    format_func=lambda v: f"{v} (encoded value {v})",
                    help=s["note"], key="input_PNI",
                )
            else:
                values[s["key"]] = st.number_input(
                    f"{s['label']} ({s['unit']})",
                    min_value=float(s["lo"]), max_value=float(s["hi"]),
                    value=float(CASE_136[s["key"]]), step=float(s["step"]),
                    format=s["fmt"], help=s["note"], key=f"input_{s['key']}",
                )
    with col_rad:
        st.markdown('<div class="section-title">Radiomic features</div>', unsafe_allow_html=True)
        r1, r2 = st.columns(2)
        radiomics = [x for x in FEATURE_SPEC if x["group"] == "radiomic"]
        for i, s in enumerate(radiomics):
            with (r1 if i % 2 == 0 else r2):
                values[s["key"]] = st.number_input(
                    f"{s['label']} ({s['unit']})",
                    min_value=float(s["lo"]), max_value=float(s["hi"]),
                    value=float(CASE_136[s["key"]]), step=float(s["step"]),
                    format=s["fmt"], help=s["note"], key=f"input_{s['key']}",
                )

    st.caption(
        "Input limits are soft guards; the model was trained on standardised values. "
        "Extreme inputs produce extrapolated risk scores."
    )
    run = st.button("Predict risk", type="primary", use_container_width=True)

    if run:
        raw = np.array([[float(values[k]) for k in FEATURES]], dtype=float)
        dmat, x_scaled = prepare_input(raw, mean, scale)
        risk = float(np.asarray(booster.predict(dmat), dtype=float)[0])
        category, color, position = risk_category(risk)
        percentile = float(np.searchsorted(reference, risk, side="right") / len(reference) * 100)

        st.divider()
        st.markdown('<div class="section-title">Prediction result</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        for col, label, value, sub in [
            (m1, "Predicted risk score (hazard ratio)", f"{risk:.4f}", "exp of the model margin"),
            (m2, "Log-hazard margin", f"{np.log(risk):+.4f}", "raw model output before transform"),
            (m3, "Training-fold percentile", f"{percentile:.1f} %", "reference: 406 training cases"),
        ]:
            with col:
                st.markdown(
                    f'<div class="metric-card"><div class="label">{label}</div>'
                    f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown(
            f"""
            <div class="risk-banner" style="background:{color};">
              {category} &mdash; this score is {position}.
              <small>Cut-offs: {LOW_CUTOFF:.4f} / {HIGH_CUTOFF:.4f} &nbsp;|&nbsp;
              training-fold median: {TRAIN_MEDIAN:.4f} &nbsp;|&nbsp;
              the hazard ratio is a relative risk measure, not an absolute event probability.</small>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-title">SHAP force plot (individual explanation)</div>',
                    unsafe_allow_html=True)
        shap_values_row = None
        try:
            png, base, shap_values_row = render_force_plot(explainer, x_scaled, raw)
            st.image(png, use_column_width=True)
            st.caption(
                f"Red features increase the predicted log-hazard, blue features decrease it. "
                f"Base value = {base:+.6f}; sum of SHAP values = {shap_values_row.sum():+.6f}; "
                f"their sum equals the log-hazard margin {np.log(risk):+.6f} "
                f"(SHAP values are on the margin scale, not the hazard-ratio scale)."
            )
        except Exception as exc:
            st.warning(f"SHAP force plot could not be rendered: {exc}")

        with st.expander("Preprocessing details and reference distribution"):
            detail = pd.DataFrame({
                "Feature": FEATURES,
                "Input value": [raw[0, i] for i in range(len(FEATURES))],
                "Standardised value": [x_scaled[0, i] for i in range(len(FEATURES))],
                "Cohort mean": mean,
                "Cohort scale": scale,
                "SHAP (log-hazard)": (shap_values_row if shap_values_row is not None
                                      else [np.nan] * len(FEATURES)),
            })
            st.dataframe(detail, hide_index=True, use_container_width=True)
            st.pyplot(plot_distribution(reference, risk), use_container_width=True)
        plt.close("all")

# --------------------------------------------------------------------------- #
# Tab 2: batch prediction
# --------------------------------------------------------------------------- #
with tab_batch:
    st.markdown('<div class="section-title">Batch prediction from a CSV file</div>',
                unsafe_allow_html=True)
    st.markdown(
        "Upload a CSV with one column per model feature (order irrelevant). Missing cells "
        "are imputed with the training-cohort means. Column names must match exactly:"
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
        dmat, _ = prepare_input(data.to_numpy(dtype=float), mean, scale)
        risk = np.asarray(booster.predict(dmat), dtype=float)
        result = df.copy()
        result["Predicted_Risk_Score"] = risk
        result["Log_Hazard_Margin"] = np.log(risk)
        result["Risk_Category"] = [risk_category(v)[0] for v in risk]
        result["Training_Fold_Percentile"] = (
            np.searchsorted(reference, risk, side="right") / len(reference) * 100
        )
        st.success(f"Predictions generated for {len(result)} cases.")
        if n_missing:
            st.warning(f"{n_missing} missing cell(s) were imputed with training-cohort means.")
        st.dataframe(result.head(50), hide_index=True, use_container_width=True)
        st.caption("Preview: first 50 rows. Download for the full result.")
        st.download_button("Download predictions (CSV)",
                           data=result.to_csv(index=False).encode("utf-8"),
                           file_name="risk_predictions.csv", mime="text/csv")
        fig, ax = plt.subplots(figsize=(8, 3.0), facecolor="white")
        ax.hist(np.log10(np.clip(risk, 1e-6, None)), bins=30,
                color="#8fa9c9", edgecolor="white")
        ax.set_xlabel("Predicted risk score (hazard ratio, log10 scale)")
        ax.set_ylabel("Cases")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close("all")

# --------------------------------------------------------------------------- #
# Tab 3: model information
# --------------------------------------------------------------------------- #
with tab_info:
    st.markdown('<div class="section-title">Model configuration</div>', unsafe_allow_html=True)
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
        | Random seed / fold | 3517 / 0 (ShuffleSplit, test_size = 0.3) |
        | Selected features | 10 |
        | Scaler | `StandardScaler` on the complete internal cohort (581 cases) |
        """
    )
    st.markdown('<div class="section-title">Discrimination performance</div>',
                unsafe_allow_html=True)
    st.dataframe(perf, hide_index=True, use_container_width=True)
    st.caption("95% CI by normal approximation; reproduced from cindex_detailed_results.csv.")

    st.markdown('<div class="section-title">Features and preprocessing parameters</div>',
                unsafe_allow_html=True)
    feat_table = pd.DataFrame({
        "Feature": FEATURES,
        "Group": ["Clinical" if SPEC_BY_KEY[f]["group"] == "clinical" else "Radiomic"
                  for f in FEATURES],
        "Unit": [SPEC_BY_KEY[f]["unit"] for f in FEATURES],
        "Cohort mean": mean,
        "Cohort scale": scale,
        "Example (case 136)": [CASE_136[f] for f in FEATURES],
    })
    st.dataframe(feat_table, hide_index=True, use_container_width=True)

    st.markdown('<div class="section-title">Inference and explanation</div>',
                unsafe_allow_html=True)
    st.markdown(
        """
        1. Missing values are imputed with cohort means, then standardised as
           `(x - mean) / scale`.
        2. The matrix is wrapped in an `xgb.DMatrix` with the original feature names.
        3. `booster.predict()` returns the **hazard ratio** `exp(margin)`; larger values
           indicate higher risk (shorter survival), not a time-point event probability.
        4. `shap.TreeExplainer` (raw margin output) computes individual SHAP values;
           the force plot shows how each feature pushes the log-hazard away from the
           base value. This is the same explanation used in the training analysis.
        5. Risk strata use the 33.3rd / 66.7th percentiles of the 406 training-fold
           risk scores (0.4116 / 1.2279); they are descriptive, not validated cut-offs.
        """
    )
    st.divider()
    st.caption("For research use only. Not a medical device; not intended to guide "
               "individual clinical decisions without professional judgement.")
