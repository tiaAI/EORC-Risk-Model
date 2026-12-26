"""Minimal online inference app for the XGBoost-Cox survival risk model.

Layout: wide two-column dashboard -- left card holds the 10 numeric inputs and
the Predict button, right card holds the result and the SHAP force plot.

Inference contract (identical to xgboost_model.py):
    1. Select the 10 features in training order.
    2. Impute missing values with training-cohort means (scaler mean_).
    3. Standardise with (x - mean_) / scale_ (scaler fit on 581 cases).
    4. Build xgb.DMatrix with the original feature_names.
    5. booster.predict() returns the hazard ratio exp(margin); higher = higher risk.
    6. shap.TreeExplainer provides the individual SHAP force plot.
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

# Preloaded example: case 136 in case_show.csv (DFS = 1, 14.03 months).
CASE_136 = {
    "CEA": 18.93,
    "CA199": 2.0,
    "PNI": 1,
    "dwi_firstorder_Skewness": -0.254144924,
    "subregion2_firstorder_Skewness": 1.526878775,
    "subregion4_firstorder_10Percentile": 0.236293492,
    "subregion3_firstorder_Kurtosis": 2.294864307,
    "t2wi_pca_11": -6.9796615,
    "subregion2_firstorder_Variance": 0.005487829,
    "t2wi_glrlm_LongRunLowGrayLevelEmphasis": 11.21045531,
}

# Readable labels and soft input bounds. Order must match FEATURES exactly.
INPUTS = [
    dict(key="CEA", label="CEA", lo=0.0, hi=1000.0, step=0.01, fmt="%.4f"),
    dict(key="CA199", label="CA19-9", lo=0.0, hi=10000.0, step=0.01, fmt="%.4f"),
    dict(key="PNI", label="PNI (0 or 1)", lo=0.0, hi=1.0, step=1.0, fmt="%.0f"),
    dict(key="dwi_firstorder_Skewness", label="DWI firstorder Skewness",
         lo=-5.0, hi=5.0, step=0.0001, fmt="%.6f"),
    dict(key="subregion2_firstorder_Skewness", label="Subregion 2 firstorder Skewness",
         lo=-5.0, hi=8.0, step=0.0001, fmt="%.6f"),
    dict(key="subregion4_firstorder_10Percentile", label="Subregion 4 firstorder 10Percentile",
         lo=-1.0, hi=2.0, step=0.0001, fmt="%.6f"),
    dict(key="subregion3_firstorder_Kurtosis", label="Subregion 3 firstorder Kurtosis",
         lo=-10.0, hi=30.0, step=0.0001, fmt="%.6f"),
    dict(key="t2wi_pca_11", label="T2WI PCA component 11",
         lo=-150.0, hi=150.0, step=0.0001, fmt="%.6f"),
    dict(key="subregion2_firstorder_Variance", label="Subregion 2 firstorder Variance",
         lo=0.0, hi=0.2, step=0.000001, fmt="%.8f"),
    dict(key="t2wi_glrlm_LongRunLowGrayLevelEmphasis",
         label="T2WI GLRLM LongRunLowGrayLevelEmphasis",
         lo=0.0, hi=500.0, step=0.0001, fmt="%.6f"),
]

LOW_CUTOFF, HIGH_CUTOFF = 0.4116, 1.2279


@st.cache_resource(show_spinner=False)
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


def render_force_plot(explainer, x_scaled, raw):
    """Return PNG bytes of a SHAP force plot for one case."""
    sv = np.asarray(explainer.shap_values(pd.DataFrame(x_scaled, columns=FEATURES)))
    sv = np.asarray(sv).reshape(len(x_scaled), -1)[0][:len(FEATURES)]
    base = float(np.asarray(explainer.expected_value).ravel()[0])
    fig = shap.force_plot(
        base, sv, pd.DataFrame(raw, columns=FEATURES),
        matplotlib=True, show=False, figsize=(16, 4),
        text_rotation=12, contribution_threshold=0.02,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=170,
                facecolor="white", transparent=False)
    plt.close("all")
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="MRX-CoxNet", layout="wide")

st.markdown(
    """
    <style>
    .main .block-container { max-width: 1240px; padding-top: 1.6rem; padding-bottom: 3rem; }
    .stApp { background-color: #f4f7fb; }

    .header-band {
        background: linear-gradient(90deg, #0f4c81 0%, #2b7ab8 100%);
        border-radius: 12px; padding: 1.15rem 1.8rem 1.25rem 1.8rem;
        margin-bottom: 1.5rem; box-shadow: 0 3px 14px rgba(15,76,129,.15);
    }
    .header-title { font-size: 32px; font-weight: 700; color: #ffffff; letter-spacing: .2px; }
    .header-sub { font-size: 16px; color: #dce9f5; margin-top: .25rem; }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff !important;
        border: 1px solid #e1e8f2 !important;
        border-radius: 12px !important;
        box-shadow: 0 3px 14px rgba(15,76,129,.06);
    }
    .panel-title { font-size: 21px; font-weight: 700; color: #123b63; margin-bottom: 1rem; }

    div[data-testid="stWidgetLabel"] p {
        font-size: 15px !important; font-weight: 600 !important; color: #33465e !important;
    }
    div[data-testid="stNumberInput"] input {
        background-color: #f7f9fc; font-size: 16px !important;
        border: 1px solid #dce4ee; border-radius: 8px;
    }
    div.stButton > button {
        font-size: 17px !important; font-weight: 600 !important;
        background-color: #0f4c81; color: #ffffff; border: none;
        border-radius: 8px; padding: .65rem 1rem; margin-top: .7rem;
    }
    div.stButton > button:hover { background-color: #0b3d69; color: #ffffff; }

    .result-label { font-size: 16px; font-weight: 600; color: #5a6b80; }
    .result-value { font-size: 48px; font-weight: 700; color: #0f4c81;
                    line-height: 1.15; margin: .25rem 0 .9rem 0; }
    .result-note { font-size: 17px; line-height: 1.7; color: #33465e; }
    .force-title { font-size: 19px; font-weight: 700; color: #123b63;
                   border-top: 1px solid #e3e9f2; padding-top: 1.2rem; margin-top: 1.6rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="header-band">
      <div class="header-title">XGBoost-Cox Risk Model</div>
      <div class="header-sub">Enter the 10 model features, then click Predict.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

booster, mean, scale, reference, explainer = load_assets()

left, right = st.columns([1, 1.9], gap="large")

with left:
    with st.container(border=True):
        st.markdown('<div class="panel-title">Input features</div>',
                    unsafe_allow_html=True)
        values = {}
        for spec in INPUTS:
            values[spec["key"]] = st.number_input(
                spec["label"],
                min_value=float(spec["lo"]), max_value=float(spec["hi"]),
                value=float(CASE_136[spec["key"]]),
                step=float(spec["step"]), format=spec["fmt"],
                key=f"input_{spec['key']}",
            )
        st.button("Predict", use_container_width=True)

with right:
    with st.container(border=True):
        st.markdown('<div class="panel-title">Prediction</div>',
                    unsafe_allow_html=True)

        raw = np.array([[float(values[k]) for k in FEATURES]], dtype=float)
        x = np.where(np.isnan(raw), mean, raw)
        x_scaled = (x - mean) / scale
        dmat = xgb.DMatrix(x_scaled, feature_names=FEATURES)
        risk = float(np.asarray(booster.predict(dmat), dtype=float)[0])
        percentile = float(
            np.searchsorted(reference, risk, side="right") / len(reference) * 100
        )
        group = ("high risk" if risk >= HIGH_CUTOFF else
                 "low risk" if risk < LOW_CUTOFF else "intermediate risk")

        st.markdown(
            f"""
            <div class="result-label">Predicted Risk Score (Hazard Ratio)</div>
            <div class="result-value">{risk:.4f}</div>
            <div class="result-note">
                Predicted HR = {risk:.4f} (<b>{group}</b> group, {percentile:.1f}th percentile);
                higher values indicate greater relative risk and shorter predicted survival.
                <b>Note:</b> This result is for exploratory research and risk-stratification
                reference only, based on the training cohort, and does not represent absolute
                individual prognosis or medical advice. Clinical decisions should integrate
                the patient's full history, findings, and preferences.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="force-title">SHAP force plot</div>',
                    unsafe_allow_html=True)
        try:
            png = render_force_plot(explainer, x_scaled, raw)
            st.image(png, use_column_width=True)
        except Exception as exc:
            st.warning(f"SHAP force plot could not be rendered: {exc}")
        plt.close("all")
