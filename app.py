"""
HyperCare — Hypertension Risk Forecaster
------------------------------------------
Interactive Streamlit app that serves the Task-1 XGBoost models
(trained per forecasting horizon: 6 / 12 / 15 / 18 / 24 months) to
an end user (clinician / patient-facing use).

Workflow: pick an existing patient from the original registry dataset in the
Patients section (their real recorded visits and profile load automatically),
then jump straight to their Forecast / Analytics / Guidance. Adding a new
patient is a separate, independent workflow — it always starts from a blank
profile, never inheriting whatever is loaded on the Patients page, and lands
on the same Forecast / Analytics / Guidance views once a reading is logged.

Run locally with:  streamlit run app.py
"""
import json
import os
import zlib

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.interpolate import PchipInterpolator

from patient_data import (
    DRUG_COLS as REG_DRUG_COLS,
    AGG_COLS as REG_AGG_COLS,
    load_registry,
    build_patient_directory,
    get_patient_record,
)

# --------------------------------------------------------------------------
# Page config & constants
# --------------------------------------------------------------------------
st.set_page_config(page_title="HyperCare — Hypertension Risk Forecaster", page_icon="🫀", layout="wide")

MODELS_DIR = "models"
HORIZONS = [6, 12, 15, 18, 24]
DRUG_LABELS = {
    "ACEINIBITORI_FINALE": "ACE inhibitors",
    "AT1ANTAGONISTI_FINALE": "ARBs (AT1 antagonists)",
    "BETABLOCCANTI_FINALE": "Beta-blockers",
    "ALFABLOCCANTI_FINALE": "Alpha-blockers",
    "ALFABETABLOCCANTI_FINALE": "Alpha/Beta-blockers",
    "DIURETICI_FINALE": "Diuretics",
    "DIIDROPIRIDINICI_FINALE": "Dihydropyridine CCBs",
    "BENZOTIAZEPINE_FINALE": "Benzothiazepine CCBs",
    "FENILALCHILAMINE_FINALE": "Phenylalkylamine CCBs",
}
DRUG_COLS = list(DRUG_LABELS.keys())
AGG_COLS = ["PAS", "PAD", "BMI", "CREATININEMIA", "GLICEMIA", "HDL", "LDL", "URICEMIA"]
AGG_LABELS = {"PAS": "Systolic BP (mmHg)", "PAD": "Diastolic BP (mmHg)", "BMI": "BMI (kg/m²)",
              "CREATININEMIA": "Creatinine (mg/dL)", "GLICEMIA": "Glucose (mg/dL)",
              "HDL": "HDL (mg/dL)", "LDL": "LDL (mg/dL)", "URICEMIA": "Uric acid (mg/dL)"}

# Model-predicted risk tiers. Thresholds: below 33% is Low, 33–60% Moderate,
# 60–85% High, and 85%+ is Extremely High — a result above 60% is already
# treated as High, and it's flagged Extremely High once it climbs past 85%.
RISK_COLORS = {
    "Low": "#22c55e",
    "Moderate": "#f59e0b",
    "High": "#f97316",
    "Extremely High": "#ef4444",
    "—": "#8b8fb8",
}

# Standard clinical BP categories (AHA/ACC). Category is decided by whichever
# of systolic/diastolic falls into the more severe band. Separate from the
# model's own risk tiers above — this is the raw-reading classification.
BP_CATEGORIES = [
    ("Hypertensive Crisis", "#b71c1c"),
    ("Stage 2 Hypertension", "#c62828"),
    ("Stage 1 Hypertension", "#ef6c00"),
    ("Elevated", "#f9a825"),
    ("Normal", "#2e7d32"),
]


def classify_bp(pas, pad):
    """Return (category_label, color) per standard AHA/ACC BP categories:
    Normal <120/<80 · Elevated 120-129/<80 · Stage 1 130-139 or 80-89 ·
    Stage 2 >=140 or >=90 · Hypertensive Crisis >180 or >120 (seek emergency care)."""
    if pas is None or pad is None:
        return "—", RISK_COLORS["—"]
    if pas > 180 or pad > 120:
        return BP_CATEGORIES[0]
    if pas >= 140 or pad >= 90:
        return BP_CATEGORIES[1]
    if pas >= 130 or pad >= 80:
        return BP_CATEGORIES[2]
    if pas >= 120:
        return BP_CATEGORIES[3]
    return BP_CATEGORIES[4]


REGISTRY_CANDIDATE_PATHS = [
    "data/df_preprocessed_p3.csv",
    "df_preprocessed_p3.csv",
    "/mnt/user-data/uploads/df_preprocessed_p3.csv",
]

# --------------------------------------------------------------------------
# Custom styling — dark navy / violet-to-pink theme
# --------------------------------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background:
            radial-gradient(circle at 12% -10%, rgba(124,58,237,0.14), transparent 45%),
            radial-gradient(circle at 88% 110%, rgba(236,72,153,0.10), transparent 45%),
            #0a0e1f;
    }
    .block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1200px;}
    h1, h2, h3 { font-weight: 800; letter-spacing: -0.01em; color: #f5f5ff; }
    p, li { color: #d9d9ec; }

    /* ---- sidebar / nav ---- */
    section[data-testid="stSidebar"] {
        background: #0d1128;
        border-right: 1px solid rgba(255,255,255,0.07);
    }
    .brand-row { display:flex; align-items:center; gap:0.65rem; margin: 0.2rem 0 1.1rem 0; }
    .brand-icon {
        width:40px; height:40px; border-radius:11px; flex-shrink:0;
        background: linear-gradient(135deg,#7c3aed,#ec4899);
        display:flex; align-items:center; justify-content:center; font-size:1.35rem;
    }
    .brand-title { font-weight:800; font-size:1.18rem; color:#f5f5ff; line-height:1.15; }
    .brand-sub { font-size:0.74rem; color:#9891c9; }

    section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.2rem; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        padding: 0.6rem 0.9rem !important; border-radius: 10px; width:100%;
        transition: background 0.15s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(139,92,246,0.16);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(135deg,#7c3aed,#ec4899);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {
        color: #ffffff !important; font-weight:700;
    }

    .stat-card {
        border: 1px solid rgba(139,92,246,0.28); border-radius: 14px;
        padding: 0.9rem 1rem; background: rgba(139,92,246,0.08); margin-top: 1.3rem;
    }
    .stat-card .stat-title { color:#e5deff; font-weight:700; font-size:0.85rem; }
    .stat-card .stat-body { font-size:0.78rem; color:#a8a3cf; line-height:1.45; margin-top:0.3rem; }

    /* ---- cards ---- */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255,255,255,0.03) !important;
        border: 1px solid rgba(255,255,255,0.09) !important;
        border-radius: 16px !important;
    }

    /* ---- metrics ---- */
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.035);
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 14px;
        padding: 0.85rem 1rem 0.6rem 1rem;
    }

    /* ---- buttons ---- */
    button[kind="primary"], button[kind="primaryFormSubmit"] {
        background: linear-gradient(135deg,#7c3aed,#ec4899) !important;
        border: none !important; font-weight:700 !important;
        box-shadow: 0 8px 20px rgba(124,58,237,0.35);
    }

    /* ---- badges & headers ---- */
    .risk-badge {
        display: inline-block; padding: 0.35rem 1rem; border-radius: 999px;
        color: white; font-weight: 700; font-size: 1.05rem; letter-spacing: 0.02em;
    }
    .app-header {
        padding: 1.3rem 1.5rem; border-radius: 18px; margin-bottom: 1.1rem;
        background: linear-gradient(135deg, rgba(124,58,237,0.18), rgba(236,72,153,0.10));
        border: 1px solid rgba(255,255,255,0.08);
    }
    .tip-item {
        padding: 0.55rem 0.9rem; border-left: 4px solid #8b5cf6; margin-bottom: 0.5rem;
        background: rgba(139,92,246,0.07); border-radius: 0 10px 10px 0; color:#e3e1f5;
    }
    .stTabs [data-baseweb="tab"] { font-size: 1.02rem; padding: 0.5rem 1rem; }
</style>
""", unsafe_allow_html=True)


def themed(fig):
    """Apply the dark/violet chart theme shared by every Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e6e6f5"),
        legend=dict(font=dict(color="#e6e6f5")),
    )
    fig.update_xaxes(gridcolor="rgba(148,130,255,0.12)", zerolinecolor="rgba(148,130,255,0.16)")
    fig.update_yaxes(gridcolor="rgba(148,130,255,0.12)", zerolinecolor="rgba(148,130,255,0.16)")
    return fig


# --------------------------------------------------------------------------
# Load models & metadata (cached)
# --------------------------------------------------------------------------
@st.cache_resource
def load_models():
    models = {}
    for h in HORIZONS:
        models[h] = joblib.load(f"{MODELS_DIR}/model_h{h}.joblib")
    with open(f"{MODELS_DIR}/metadata.json") as f:
        meta = json.load(f)
    return models, meta


models, meta = load_models()
medians = meta["median_values"]


# --------------------------------------------------------------------------
# Registry dataset loading (cached) — powers the "existing patient" lookup
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading patient registry…")
def load_registry_from_path(path: str, mtime: float):
    # mtime is part of the cache key only so a replaced file busts the cache
    return load_registry(path)


@st.cache_data(show_spinner="Loading patient registry…")
def load_registry_from_bytes(file_bytes: bytes):
    import io
    return load_registry(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def get_directory(registry_token):
    # registry_token is just used to key the cache to the loaded dataframe
    return build_patient_directory(st.session_state["_registry_df"])


def find_auto_registry_path():
    for p in REGISTRY_CANDIDATE_PATHS:
        if os.path.exists(p):
            return p
    return None


# --------------------------------------------------------------------------
# Session state: patient profile + visit history
# --------------------------------------------------------------------------
def default_profile():
    return {
        "ETA": 55.0, "SESSO": "M", "ALTEZZA": 168.0,
        "ANNIIPERTENSIONE": 4.0, "FUMATORE": 0, "DIABETE_MELLITO": 0,
        "IPERTROFIA": False, "PLACCA": False,
        "SIVTD": 11.0, "PPTD": 9.5, "VSTD": 49.0, "lvm": 186.0, "lvmha": 46.0,
        "IMTMAX": 1.5,
        **{c: False for c in DRUG_COLS},
    }


if "profile" not in st.session_state:
    st.session_state.profile = default_profile()
if "visits" not in st.session_state:
    st.session_state.visits = []  # list of dicts: date + AGG_COLS values
if "patient_name" not in st.session_state:
    st.session_state.patient_name = "New patient"
if "patient_source" not in st.session_state:
    st.session_state.patient_source = "manual"  # "manual" or "registry"
if "registry_id" not in st.session_state:
    st.session_state.registry_id = None
if "horizon_choice" not in st.session_state:
    st.session_state.horizon_choice = 12


def load_patient_into_session(profile, visits, label, codpaz):
    st.session_state.profile = profile
    st.session_state.visits = visits
    st.session_state.patient_name = label
    st.session_state.patient_source = "registry"
    st.session_state.registry_id = codpaz


# --------------------------------------------------------------------------
# Feature construction (mirrors build_window_dataset from the notebook)
# --------------------------------------------------------------------------
def build_feature_row(profile: dict, visits: list, horizon_months: int, num_cols: list, cat_cols: list):
    if not visits:
        return None

    vdf = pd.DataFrame(visits).sort_values("date")
    last = vdf.iloc[-1]
    first = vdf.iloc[0]
    n_visits = len(vdf)
    duration_days = (pd.to_datetime(last["date"]) - pd.to_datetime(first["date"])).days

    row = {}
    row["n_visits_window"] = n_visits
    row["is_single_visit_window"] = int(n_visits == 1)
    row["window_duration_days"] = duration_days
    row["horizon_target_days"] = horizon_months * 30.44

    # static / last-only patient features
    row["ETA_last"] = profile["ETA"]
    row["ALTEZZA_last"] = profile["ALTEZZA"]
    row["SIVTD_last"] = profile["SIVTD"]
    row["PPTD_last"] = profile["PPTD"]
    row["VSTD_last"] = profile["VSTD"]
    row["lvm_last"] = profile["lvm"]
    row["lvmha_last"] = profile["lvmha"]
    row["IMTMAX_last"] = profile["IMTMAX"]
    row["ANNIIPERTENSIONE_last"] = profile["ANNIIPERTENSIONE"]
    row["FUMATORE_last"] = profile["FUMATORE"]
    row["FUMATORE_missing_last"] = 0
    row["DIABETE_MELLITO_last"] = profile["DIABETE_MELLITO"]
    row["DIABETE_missing_last"] = 0
    row["IPERTROFIA_last"] = int(profile["IPERTROFIA"])
    row["PLACCA_last"] = int(profile["PLACCA"])

    n_drug_classes = sum(int(profile[c]) for c in DRUG_COLS)
    row["n_drug_classes_last"] = n_drug_classes
    row["on_therapy_last"] = int(n_drug_classes > 0)
    for c in DRUG_COLS:
        row[f"{c}_last"] = int(profile[c])

    # repeated-measure aggregates from recorded visits
    for c in AGG_COLS:
        vals = vdf[c].astype(float)
        row[f"{c}_last"] = last[c]
        row[f"{c}_mean"] = vals.mean(skipna=True)
        row[f"{c}_min"] = vals.min(skipna=True)
        row[f"{c}_max"] = vals.max(skipna=True)

    # trend (last - first), only if 2+ visits
    for c in ["PAS", "PAD"]:
        row[f"{c}_trend"] = (last[c] - first[c]) if n_visits > 1 else np.nan

    row["SESSO_last"] = profile["SESSO"]

    X = pd.DataFrame([row])
    for c in num_cols + cat_cols:
        if c not in X.columns:
            X[c] = np.nan
    return X[num_cols + cat_cols]


def predict_all_horizons(profile, visits):
    preds = {}
    for h in HORIZONS:
        bundle = models[h]
        X = build_feature_row(profile, visits, h, bundle["num_cols"], bundle["cat_cols"])
        if X is None:
            preds[h] = None
        else:
            preds[h] = float(bundle["pipeline"].predict_proba(X)[0, 1])
    return preds


def risk_level(p):
    """Model-predicted risk tier. >=60% is already High; >=85% is Extremely
    High — a steeper, more clinically-cautious ramp than a flat 33/66 split."""
    if p is None:
        return "—", RISK_COLORS["—"]
    if p < 0.33:
        return "Low", RISK_COLORS["Low"]
    if p < 0.60:
        return "Moderate", RISK_COLORS["Moderate"]
    if p < 0.85:
        return "High", RISK_COLORS["High"]
    return "Extremely High", RISK_COLORS["Extremely High"]


def risk_badge_html(label, color):
    return f"<span class='risk-badge' style='background:{color};'>{label} risk</span>"


def compute_context(horizon):
    """Shared prediction context used by the Forecast, Analytics and
    Guidance pages, so all three stay consistent for the loaded patient."""
    vdf_all = pd.DataFrame(st.session_state.visits).sort_values("date").reset_index(drop=True)
    last_visit = st.session_state.visits[-1]
    preds = predict_all_horizons(st.session_state.profile, st.session_state.visits)
    p_sel = preds[horizon]
    level, color = risk_level(p_sel)
    return vdf_all, last_visit, preds, p_sel, level, color


# --------------------------------------------------------------------------
# Personalized guidance
# --------------------------------------------------------------------------
# Unlike a plain "risk is high/moderate/low" message, this pulls from the
# patient's own profile fields and most recent lab values (BP, BMI, glucose,
# lipids, creatinine, uric acid, smoking, comorbidities, therapy, trend) to
# produce tips that are specific to *this* patient, grouped into what needs
# a clinician, what's a lifestyle lever, and what's worth just monitoring.
def build_personalized_tips(profile, visits, last_visit, level, p_sel):
    doctor, lifestyle, monitor = [], [], []

    sex = profile.get("SESSO", "M")
    is_f = (sex == "F")
    years_htn = profile.get("ANNIIPERTENSIONE", 0) or 0
    smoker = profile.get("FUMATORE", 0) or 0
    diabetic = bool(profile.get("DIABETE_MELLITO"))
    lvh = bool(profile.get("IPERTROFIA"))
    plaque = bool(profile.get("PLACCA"))
    n_drug_classes = sum(int(profile.get(c, 0)) for c in DRUG_COLS)
    on_therapy = n_drug_classes > 0

    pas, pad = last_visit["PAS"], last_visit["PAD"]
    bmi = last_visit["BMI"]
    creat = last_visit["CREATININEMIA"]
    gluc = last_visit["GLICEMIA"]
    hdl, ldl = last_visit["HDL"], last_visit["LDL"]
    uric = last_visit["URICEMIA"]

    # ---- risk framing, tied to the actual number ----
    if level == "Extremely High":
        doctor.append(f"Predicted risk at this horizon is **extremely high ({p_sel*100:.0f}%)** — this calls for prompt medical attention; contact a clinician soon to reassess blood pressure control and treatment rather than waiting for a routine visit.")
    elif level == "High":
        doctor.append(f"Predicted risk at this horizon is **high ({p_sel*100:.0f}%)** — book a follow-up visit soon to reassess BP control and therapy, rather than waiting for the next routine appointment.")
    elif level == "Moderate":
        doctor.append(f"Predicted risk is **moderate ({p_sel*100:.0f}%)** — raise this trend at the next routine visit and keep reinforcing lifestyle measures in the meantime.")
    else:
        monitor.append(f"Predicted risk is **low ({p_sel*100:.0f}%)** at this horizon — no urgent action needed; keep up routine follow-up and current habits.")

    # ---- blood pressure, per AHA/ACC categories ----
    bp_cat, _ = classify_bp(pas, pad)
    if bp_cat == "Hypertensive Crisis":
        doctor.append(f"Last reading was **{pas:.0f}/{pad:.0f} mmHg** — a **Hypertensive Crisis** reading (>180/120 mmHg). Seek prompt medical attention, especially with symptoms like chest pain, severe headache, shortness of breath, or vision changes.")
    elif bp_cat == "Stage 2 Hypertension":
        doctor.append(f"Last reading, **{pas:.0f}/{pad:.0f} mmHg**, falls in **Stage 2 Hypertension** (≥140/90 mmHg) — confirm with a repeat reading and discuss with a clinician if it persists.")
    elif bp_cat == "Stage 1 Hypertension":
        doctor.append(f"Last reading, **{pas:.0f}/{pad:.0f} mmHg**, falls in **Stage 1 Hypertension** (130–139/80–89 mmHg) — usually managed first with lifestyle changes, with medication considered depending on overall cardiovascular risk.")
    elif bp_cat == "Elevated":
        lifestyle.append(f"Last reading, **{pas:.0f}/{pad:.0f} mmHg**, is in the **Elevated** category (120–129/<80 mmHg) — not yet hypertension, but a good point to reinforce diet, activity, and salt reduction before it progresses.")

    bp_is_high = bp_cat in ("Stage 1 Hypertension", "Stage 2 Hypertension", "Hypertensive Crisis")
    if not on_therapy and (bp_is_high or level not in ("Low",)):
        doctor.append("No antihypertensive medication is currently recorded despite an elevated reading or risk — worth raising with a clinician, who can assess whether treatment is warranted.")
    elif on_therapy and bp_cat in ("Stage 2 Hypertension", "Hypertensive Crisis"):
        doctor.append(f"BP remains in {bp_cat} while on {n_drug_classes} antihypertensive drug class(es) — a clinician may want to review dosing, adherence, or adjust therapy.")

    # ---- kidney function ----
    creat_high = (is_f and creat > 1.1) or (not is_f and creat > 1.3)
    if creat_high:
        doctor.append(f"Creatinine is **{creat:.2f} mg/dL**, above the typical reference range — kidney function and blood pressure affect each other, so this is worth flagging for a renal check.")

    # ---- structural markers ----
    if lvh:
        doctor.append("Left-ventricular hypertrophy is recorded — a sign of longer-term strain on the heart from elevated BP, which makes tighter BP control especially valuable.")
    if plaque:
        doctor.append("Carotid plaque is recorded — this points to existing atherosclerosis; consider discussing lipid management and broader cardiovascular risk reduction with a clinician.")

    # ---- glucose / diabetes ----
    if diabetic and gluc >= 140:
        doctor.append(f"Diabetes is recorded and the last glucose reading was **{gluc:.0f} mg/dL**, suggesting room to improve glycemic control — better glucose control also protects blood vessels and kidneys.")
    elif not diabetic and gluc >= 126:
        doctor.append(f"Glucose of **{gluc:.0f} mg/dL** is in the diabetic range even though diabetes isn't recorded — worth confirming with a clinician.")
    elif not diabetic and gluc >= 100:
        lifestyle.append(f"Glucose of **{gluc:.0f} mg/dL** is in the prediabetic range — cutting back on refined sugar/carbs and increasing activity can help bring this down.")

    # ---- lipids ----
    hdl_low = (is_f and hdl < 50) or (not is_f and hdl < 40)
    if ldl >= 160:
        lifestyle.append(f"LDL cholesterol is **{ldl:.0f} mg/dL**, above typical targets — less saturated fat and more fiber can help; a clinician may also consider lipid-lowering therapy.")
    if hdl_low:
        lifestyle.append(f"HDL ('good') cholesterol is **{hdl:.0f} mg/dL**, on the low side — regular aerobic exercise is one of the more effective ways to raise it.")

    # ---- uric acid ----
    uric_high = (is_f and uric > 6.0) or (not is_f and uric > 7.0)
    if uric_high:
        lifestyle.append(f"Uric acid is **{uric:.1f} mg/dL**, above the typical range — less alcohol, sugary drinks, and purine-rich foods (red meat, shellfish) can help, and it's worth mentioning to a clinician if gout symptoms appear.")

    # ---- weight ----
    if bmi >= 30:
        lifestyle.append(f"BMI is **{bmi:.1f} kg/m²**, in the obese range — even a 5–10% weight reduction through diet and activity is one of the most effective non-drug ways to lower BP.")
    elif bmi >= 25:
        lifestyle.append(f"BMI is **{bmi:.1f} kg/m²**, in the overweight range — moving toward a healthier weight can meaningfully help BP control.")

    # ---- smoking ----
    if smoker >= 2:
        lifestyle.append("Reported smoking status indicates active smoking — cessation is one of the single biggest levers for cardiovascular risk; ask a clinician about cessation support (counselling, nicotine replacement, medication).")
    elif smoker == 1:
        lifestyle.append("A history of past smoking is recorded — staying smoke-free continues to reduce cardiovascular risk over time.")

    # ---- baseline non-pharmacological measures (always relevant, but framed around this patient) ----
    lifestyle.append("Reduce sodium intake (processed foods, added salt) — this alone can lower systolic BP by several mmHg for many people.")
    lifestyle.append("Aim for regular physical activity (~150 min/week of moderate exercise, e.g. brisk walking), if not medically contraindicated.")
    lifestyle.append("Limit alcohol and prioritize consistent sleep — both are linked to higher BP when neglected.")
    lifestyle.append("Stress management (regular downtime, breathing exercises, avoiding chronic overload) can help blunt BP spikes, alongside the measures above.")

    # ---- duration / monitoring ----
    if years_htn >= 10:
        monitor.append(f"Hypertension has been recorded for **{years_htn:.0f} years** — with a long history like this, consistent monitoring and treatment adherence matter more than any single reading.")

    if len(visits) >= 2:
        first_visit = pd.DataFrame(visits).sort_values("date").iloc[0]
        trend = pas - float(first_visit["PAS"])
        if trend > 5:
            monitor.append(f"Systolic BP has risen by **{trend:.0f} mmHg** since the first recorded reading — worth flagging explicitly at the next visit.")
        elif trend < -5:
            monitor.append(f"Systolic BP has fallen by **{abs(trend):.0f} mmHg** since the first recorded reading — a positive trend; whatever's changed seems to be helping.")

    monitor.append("For home monitoring: take 2 readings, 1–2 minutes apart, seated and rested, ideally at the same time of day — this gives a more reliable picture than a single reading.")

    return doctor, lifestyle, monitor


# --------------------------------------------------------------------------
# Dynamic BP forecast trajectory
# --------------------------------------------------------------------------
# The classifiers (unchanged XGBoost/RF pipelines) only output a probability
# of "hypertensive" at each of the 5 trained horizons — they don't predict a
# BP number. Here we treat the model's own probability at *every* trained
# horizon up to the chosen one (6 / 12 / 15 / 18 / 24m) as an anchor point,
# blend it with the patient's own recorded BP trend, and interpolate a
# smooth, evolving curve through those anchors — plus a small deterministic
# physiological wiggle so it doesn't read as an artificially clean line
# either. No new prediction model is introduced; this only shapes how the
# *existing* predictions are turned into a trajectory for the chart.
PAS_RISK_SWING = 24.0  # mmHg spanned across the full 0..1 model-probability range
PAD_RISK_SWING = 12.0
PAS_SLOPE_CAP = 2.5     # mmHg/month cap on the patient's own extrapolated trend
PAD_SLOPE_CAP = 1.5


def build_bp_forecast_trajectory(visits, horizon_months, preds, seed_key):
    """Return (fine_df, anchors_df) describing a dynamic PAS/PAD forecast
    from the last real reading out to `horizon_months`, built from the
    existing model's predicted probabilities at each trained horizon."""
    vdf = pd.DataFrame(visits).sort_values("date").reset_index(drop=True)
    vdf["_dt"] = pd.to_datetime(vdf["date"])
    last_date = vdf["_dt"].iloc[-1]
    last_pas = float(vdf["PAS"].iloc[-1])
    last_pad = float(vdf["PAD"].iloc[-1])

    if len(vdf) >= 2:
        months_since_start = (vdf["_dt"] - vdf["_dt"].iloc[0]).dt.days.values.astype(float) / 30.44
        # polyfit needs some spread in x — two readings logged on the same
        # (or nearly the same) date make the fit singular and numpy's SVD
        # can fail to converge, so fall back to a flat trend in that case.
        if np.ptp(months_since_start) > 1e-6:
            try:
                slope_pas = float(np.polyfit(months_since_start, vdf["PAS"].astype(float), 1)[0])
                slope_pad = float(np.polyfit(months_since_start, vdf["PAD"].astype(float), 1)[0])
            except np.linalg.LinAlgError:
                slope_pas, slope_pad = 0.0, 0.0
        else:
            slope_pas, slope_pad = 0.0, 0.0
    else:
        slope_pas, slope_pad = 0.0, 0.0
    slope_pas = float(np.clip(slope_pas, -PAS_SLOPE_CAP, PAS_SLOPE_CAP))
    slope_pad = float(np.clip(slope_pad, -PAD_SLOPE_CAP, PAD_SLOPE_CAP))

    t_anchors, pas_anchors, pad_anchors = [0.0], [last_pas], [last_pad]
    anchor_rows = [{"months": 0.0, "date": last_date, "PAS": last_pas, "PAD": last_pad,
                     "p": None, "is_real": True}]

    for h in HORIZONS:
        if h > horizon_months:
            break
        p_h = preds.get(h)
        if p_h is None:
            continue
        cand_pas = last_pas + slope_pas * h + (p_h - 0.5) * PAS_RISK_SWING
        cand_pad = last_pad + slope_pad * h + (p_h - 0.5) * PAD_RISK_SWING
        cand_pas = float(np.clip(cand_pas, 75, 230))
        cand_pad = float(np.clip(cand_pad, 40, 140))
        if cand_pad > cand_pas - 15:
            cand_pad = cand_pas - 15
        t_anchors.append(float(h))
        pas_anchors.append(cand_pas)
        pad_anchors.append(cand_pad)
        anchor_rows.append({"months": float(h), "date": last_date + pd.Timedelta(days=h * 30.44),
                             "PAS": cand_pas, "PAD": cand_pad, "p": p_h, "is_real": False})

    anchors_df = pd.DataFrame(anchor_rows)

    span = t_anchors[-1]
    fine_t = np.linspace(0, span, max(int(span * 3), 6)) if span > 0 else np.array([0.0])

    if len(t_anchors) >= 2:
        pas_smooth = PchipInterpolator(t_anchors, pas_anchors)(fine_t)
        pad_smooth = PchipInterpolator(t_anchors, pad_anchors)(fine_t)
    else:
        pas_smooth = np.full_like(fine_t, pas_anchors[0])
        pad_smooth = np.full_like(fine_t, pad_anchors[0])

    # small deterministic per-patient wiggle: real BP isn't perfectly smooth
    # either, so this keeps the line from looking like an artificial curve
    rng = np.random.default_rng(zlib.crc32(str(seed_key).encode()))
    freqs = rng.uniform(0.15, 0.6, size=3)
    phases = rng.uniform(0, 2 * np.pi, size=3)
    amp_pas = rng.uniform(0.6, 1.8, size=3)
    amp_pad = rng.uniform(0.3, 1.0, size=3)
    wiggle_pas = sum(a * np.sin(2 * np.pi * f * fine_t + ph) for a, f, ph in zip(amp_pas, freqs, phases))
    wiggle_pad = sum(a * np.sin(2 * np.pi * f * fine_t + ph + 1.0) for a, f, ph in zip(amp_pad, freqs, phases))
    taper = np.clip(fine_t / span, 0, 1) if span > 0 else np.zeros_like(fine_t)

    fine_df = pd.DataFrame({
        "months": fine_t,
        "date": [last_date + pd.Timedelta(days=t * 30.44) for t in fine_t],
        "PAS": pas_smooth + wiggle_pas * taper,
        "PAD": pad_smooth + wiggle_pad * taper,
    })
    return fine_df, anchors_df


# --------------------------------------------------------------------------
# Load the registry dataset (auto-detect, or let the user upload it)
# --------------------------------------------------------------------------
registry_df = None
registry_error = None
auto_path = find_auto_registry_path()
try:
    if auto_path is not None:
        registry_df = load_registry_from_path(auto_path, os.path.getmtime(auto_path))
except Exception as e:
    registry_error = str(e)

PAGE_PATIENTS = "👥 Patients"
PAGE_FORECAST = "📈 Forecast"
PAGE_ANALYTICS = "📊 Analytics"
PAGE_GUIDANCE = "📋 Guidance"
PAGE_ENTRY = "➕ New Patient"
PAGES = [PAGE_PATIENTS, PAGE_FORECAST, PAGE_ANALYTICS, PAGE_GUIDANCE, PAGE_ENTRY]

if "page" not in st.session_state:
    st.session_state.page = PAGE_PATIENTS

# Apply any pending navigation request now, before the "page" radio widget
# below is instantiated. Streamlit forbids writing to st.session_state.page
# once a widget with key="page" has already been created in this run, so
# redirects elsewhere in the app set st.session_state["_nav_to"] instead of
# touching st.session_state.page directly, and we resolve it here.
_nav_to = st.session_state.pop("_nav_to", None)
if _nav_to is not None:
    st.session_state.page = _nav_to

# one-shot confirmation toast after a redirect (load / add reading)
_flash = st.session_state.pop("_flash", None)
if _flash:
    st.toast(_flash, icon="✅")

# --------------------------------------------------------------------------
# Sidebar — branding + navigation + evidence-base card
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div class='brand-row'>"
        "<div class='brand-icon'>🫀</div>"
        "<div><div class='brand-title'>HyperCare</div>"
        "<div class='brand-sub'>Hypertension Risk Forecast</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.radio("Section", PAGES, key="page", label_visibility="collapsed")
    st.markdown(
        "<div class='stat-card'>🛡️ <span class='stat-title'>Evidence-based</span>"
        f"<div class='stat-body'>Trained on {meta['n_patients']:,} patients, "
        f"{meta['n_visits']:,} visits<br>Single-centre hypertension registry</div></div>",
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown(
    "<div class='app-header'>"
    "<h1 style='margin-bottom:0.15rem;'>🫀 HyperCare</h1>"
    "<span style='opacity:0.85;'>Decision-support tool built on the Task-1 XGBoost forecasting "
    "models. Look up a patient from the registry, track readings over time, and get a forecast "
    "of hypertensive status plus personalized guidance.</span>"
    "</div>",
    unsafe_allow_html=True,
)

current_label = st.session_state.patient_name
if st.session_state.patient_source == "registry":
    source_note = f"from registry — ID {st.session_state.registry_id}"
else:
    source_note = "manual entry"
st.markdown(
    f"**Currently viewing:** {current_label}  \u00b7  <span style='opacity:0.7;'>{source_note}</span>  \u00b7  "
    f"<span style='opacity:0.7;'>{len(st.session_state.visits)} recorded reading(s)</span>",
    unsafe_allow_html=True,
)
if st.session_state.patient_source == "manual" and st.session_state.visits:
    st.caption(
        "⚠️ This patient only exists in this browser tab right now. Refreshing the page or "
        "closing the tab will lose these entries."
    )
st.write("")


# --------------------------------------------------------------------------
# Page — Patients: pick an existing patient from the registry, or start new
# --------------------------------------------------------------------------
if st.session_state.page == PAGE_PATIENTS:
    st.subheader("Look up an existing patient")
    st.caption(
        "Search or browse by ID, then load a patient's recorded history to see their forecast. "
        "To log a brand-new patient who isn't in the registry, use **➕ New Patient** instead — "
        "it always starts from a blank profile."
    )

    if registry_df is None and st.session_state.get("_registry_df") is None:
        if registry_error:
            st.error(f"Couldn't read the registry file: {registry_error}")
        st.info(
            "The original registry dataset (`df_preprocessed_p3.csv`) wasn't found next to "
            "the app. Upload it below to enable patient lookup — this only needs doing once "
            "per session."
        )
        up_csv = st.file_uploader("Upload the registry CSV", type="csv", key="registry_csv")
        if up_csv is not None:
            try:
                registry_df = load_registry_from_bytes(up_csv.getvalue())
                st.session_state["_registry_df"] = registry_df
            except Exception as e:
                st.error(f"Couldn't read this file as the registry dataset: {e}")

    if registry_df is not None:
        st.session_state["_registry_df"] = registry_df
    registry_df = st.session_state.get("_registry_df")

    if registry_df is not None:
        directory = get_directory(id(registry_df))
        with st.container(border=True):
            st.success(
                f"Registry loaded — {directory.shape[0]:,} patients, "
                f"{int(directory['n_visits'].sum()):,} visits."
            )

            search = st.text_input(
                "Search by patient ID", placeholder="e.g. 1042 (leave blank to browse all)"
            )
            filtered = directory
            if search.strip():
                filtered = directory[directory["CODPAZ"].astype(str).str.contains(search.strip())]

            filtered = filtered.sort_values("last_visit", ascending=False)
            display_cols = {
                "CODPAZ": "Patient ID", "n_visits": "Visits", "age": "Age",
                "sex": "Sex", "last_PAS": "Last systolic", "last_PAD": "Last diastolic",
                "last_visit_str": "Last visit",
            }
            st.dataframe(
                filtered[list(display_cols.keys())].rename(columns=display_cols).head(300),
                width="stretch", hide_index=True, height=280,
            )
            if len(filtered) > 300:
                st.caption(f"Showing the 300 most recently seen of {len(filtered):,} matching patients — narrow your search to see more.")

            id_options = filtered["CODPAZ"].tolist()
            if id_options:
                chosen_id = st.selectbox(
                    "Choose a patient ID to load",
                    id_options,
                    format_func=lambda i: f"Patient {i}  ·  {int(directory.loc[directory['CODPAZ']==i,'n_visits'].iloc[0])} visit(s)  ·  last seen {directory.loc[directory['CODPAZ']==i,'last_visit_str'].iloc[0]}",
                )
                if st.button("📂 Load this patient's data", type="primary"):
                    profile, visits = get_patient_record(registry_df, chosen_id, medians)
                    if not visits:
                        st.warning("This patient has no usable recorded visits.")
                    else:
                        load_patient_into_session(profile, visits, f"Patient {chosen_id}", chosen_id)
                        st.session_state["_flash"] = (
                            f"Loaded Patient {chosen_id} — {len(visits)} recorded visit(s)."
                        )
                        st.session_state["_nav_to"] = PAGE_FORECAST
                        st.rerun()
            else:
                st.warning("No patients match that search.")


# --------------------------------------------------------------------------
# Page — New Patient (manual entry / follow-up visit)
# --------------------------------------------------------------------------
elif st.session_state.page == PAGE_ENTRY:
    # Independent from the Patients page: a registry-loaded patient never
    # carries over here. Every time we arrive coming from a registry-sourced
    # patient, reset to a blank profile for a brand-new (non-registry) patient.
    if st.session_state.patient_source == "registry":
        st.session_state.profile = default_profile()
        st.session_state.visits = []
        st.session_state.patient_name = "New patient"
        st.session_state.patient_source = "manual"
        st.session_state.registry_id = None

    st.subheader("➕ New Patient")
    st.caption(
        "Enter patient information to estimate future hypertension risk. This always starts "
        "from a blank profile and is independent of whatever's loaded on **👥 Patients**."
    )
    st.session_state.patient_name = st.text_input("Patient label", st.session_state.patient_name)
    p = st.session_state.profile

    with st.container(border=True):
        st.markdown("**🗓️ Patient basics**")
        pc1, pc2, pc3, pc4 = st.columns(4)
        with pc1:
            p["ETA"] = st.number_input("Age (years)", 18.0, 110.0, float(p["ETA"]), 1.0)
        with pc2:
            p["SESSO"] = st.selectbox("Sex", ["M", "F", "U"], index=["M", "F", "U"].index(p["SESSO"]))
        with pc3:
            p["ALTEZZA"] = st.number_input("Height (cm)", 100.0, 230.0, float(p["ALTEZZA"]), 1.0)
        with pc4:
            p["ANNIIPERTENSIONE"] = st.number_input("Years of known hypertension", 0.0, 70.0,
                                                     float(p["ANNIIPERTENSIONE"]), 1.0)

    with st.container(border=True):
        st.markdown("**✅ Risk factors**")
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            p["FUMATORE"] = st.select_slider("Smoking status (0=never … 4=heavy)", [0, 1, 2, 3, 4],
                                              value=int(p["FUMATORE"]))
        with rc2:
            p["DIABETE_MELLITO"] = int(st.checkbox("Diabetes mellitus", bool(p["DIABETE_MELLITO"])))
            p["IPERTROFIA"] = st.checkbox("Left-ventricular hypertrophy", bool(p["IPERTROFIA"]))
        with rc3:
            p["PLACCA"] = st.checkbox("Carotid plaque", bool(p["PLACCA"]))

        with st.expander("Echocardiographic / carotid measures (optional)"):
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                p["SIVTD"] = st.number_input("Interventricular septum, SIVTD (mm)", 0.0, 30.0, float(p["SIVTD"]))
                p["PPTD"] = st.number_input("Posterior wall, PPTD (mm)", 0.0, 30.0, float(p["PPTD"]))
            with ec2:
                p["VSTD"] = st.number_input("Left-ventricle diastolic volume, VSTD (mL)", 0.0, 100.0, float(p["VSTD"]))
                p["lvm"] = st.number_input("Left-ventricular mass, LVM (g)", 0.0, 700.0, float(p["lvm"]))
            with ec3:
                p["lvmha"] = st.number_input("LVM/height, LVMHA", 0.0, 400.0, float(p["lvmha"]))
                p["IMTMAX"] = st.number_input("Carotid IMT max (mm)", 0.0, 5.0, float(p["IMTMAX"]))

        st.markdown("**💊 Current antihypertensive therapy**")
        dc1, dc2, dc3 = st.columns(3)
        for i, (c, label) in enumerate(DRUG_LABELS.items()):
            with [dc1, dc2, dc3][i % 3]:
                p[c] = st.checkbox(label, bool(p[c]), key=f"drug_{c}")

    st.session_state.profile = p
    st.caption(
        f"Models trained on {meta['n_patients']:,} patients / {meta['n_visits']:,} visits "
        "(single-centre hypertension registry, 1982–2024)."
    )

    with st.container(border=True):
        st.markdown("**🩺 Record a new clinical visit**")
        with st.form("visit_form", clear_on_submit=True):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                v_date = st.date_input("Visit date")
                pas = st.number_input("Systolic BP — PAS (mmHg)", 60.0, 260.0, 138.0)
            with c2:
                pad = st.number_input("Diastolic BP — PAD (mmHg)", 30.0, 180.0, 80.0)
                bmi = st.number_input("BMI (kg/m²)", 10.0, 80.0, 27.4)
            with c3:
                creat = st.number_input("Creatinine (mg/dL)", 0.0, 15.0, 0.92)
                gluc = st.number_input("Glucose (mg/dL)", 0.0, 600.0, 95.0)
            with c4:
                hdl = st.number_input("HDL (mg/dL)", 5.0, 200.0, 49.0)
                ldl = st.number_input("LDL (mg/dL)", 0.0, 500.0, 119.8)
            uric = st.number_input("Uric acid (mg/dL)", 0.5, 20.0, 5.2)

            submitted = st.form_submit_button(
                "📊 Predict Hypertension Risk", type="primary", width="stretch",
            )
            st.caption("Review inputs and get the risk prediction")
            if submitted:
                st.session_state.visits.append({
                    "date": v_date.isoformat(), "PAS": pas, "PAD": pad, "BMI": bmi,
                    "CREATININEMIA": creat, "GLICEMIA": gluc, "HDL": hdl, "LDL": ldl,
                    "URICEMIA": uric,
                })
                st.session_state["_flash"] = (
                    f"Reading for {v_date.isoformat()} added ({len(st.session_state.visits)} total)."
                )
                st.session_state["_nav_to"] = PAGE_FORECAST
                st.rerun()


# --------------------------------------------------------------------------
# Page — Forecast: risk gauge, horizon comparison, BP trend & forecast
# --------------------------------------------------------------------------
elif st.session_state.page == PAGE_FORECAST:
    if not st.session_state.visits:
        st.info(
            "No readings yet for the current patient. Load an existing patient in **👥 Patients**, "
            "or log one in **➕ New Patient**, to generate a forecast."
        )
    else:
        last_visit = st.session_state.visits[-1]
        vdf_all = pd.DataFrame(st.session_state.visits).sort_values("date").reset_index(drop=True)

        st.subheader(f"Forecast & risk — {st.session_state.patient_name}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Last systolic BP", f"{last_visit['PAS']:.0f} mmHg")
        m2.metric("Last diastolic BP", f"{last_visit['PAD']:.0f} mmHg")
        m3.metric("BMI", f"{last_visit['BMI']:.1f} kg/m²")
        bp_trend = (vdf_all["PAS"].iloc[-1] - vdf_all["PAS"].iloc[0]) if len(vdf_all) > 1 else None
        m4.metric("Systolic trend", f"{bp_trend:+.0f} mmHg" if bp_trend is not None else "—",
                   help="Change from first to most recent recorded reading")

        bp_cat, bp_cat_color = classify_bp(last_visit["PAS"], last_visit["PAD"])
        st.markdown(
            f"<span style='opacity:0.75;'>Reading classifies as:</span> "
            f"{risk_badge_html(bp_cat, bp_cat_color)}",
            unsafe_allow_html=True,
        )
        with st.expander("BP category reference (AHA/ACC)"):
            st.markdown(
                "| Category | Systolic | | Diastolic |\n"
                "|---|---|---|---|\n"
                "| Normal | < 120 | and | < 80 |\n"
                "| Elevated | 120–129 | and | < 80 |\n"
                "| Stage 1 Hypertension | 130–139 | or | 80–89 |\n"
                "| Stage 2 Hypertension | ≥ 140 | or | ≥ 90 |\n"
                "| Hypertensive Crisis | > 180 | or | > 120 — seek emergency care |\n"
                "\nmmHg. A reading is classified by whichever of the two numbers falls "
                "into the more severe category."
            )

        st.write("")
        col_slider, _ = st.columns([1, 2])
        with col_slider:
            horizon = st.select_slider(
                "Forecast horizon (months)", HORIZONS,
                value=st.session_state.get("horizon_choice", 12), key="horizon_choice",
                help="Drives the gauge, the horizon comparison, and the "
                     "projected trend below — everything here updates "
                     "together, in real time, from the same prediction.",
            )
        vdf_all, last_visit, preds, p_sel, level, color = compute_context(horizon)
        perf = meta["horizons"][str(horizon)]["test_perf"]

        c1, c2 = st.columns([1, 1.4])
        with c1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=p_sel * 100,
                number={"suffix": "%", "font": {"color": "#f5f5ff"}},
                title={"text": f"Probability of hypertension<br>at {horizon} months",
                       "font": {"color": "#d9d9ec"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8b8fb8", "tickfont": {"color": "#8b8fb8"}},
                    "bar": {"color": color},
                    "bgcolor": "rgba(255,255,255,0.02)",
                    "bordercolor": "rgba(255,255,255,0.18)",
                    "steps": [
                        {"range": [0, 33], "color": "rgba(34,197,94,0.18)"},
                        {"range": [33, 60], "color": "rgba(245,158,11,0.18)"},
                        {"range": [60, 85], "color": "rgba(249,115,22,0.18)"},
                        {"range": [85, 100], "color": "rgba(239,68,68,0.22)"},
                    ],
                },
            ))
            fig.update_layout(height=280, margin=dict(t=60, b=10, l=20, r=20))
            st.plotly_chart(themed(fig), width="stretch")
            st.markdown(
                f"<div style='text-align:center;'>{risk_badge_html(level, color)}</div>",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Model test-set performance at this horizon — AUROC {perf['AUROC']:.2f}, "
                f"AUPRC {perf['AUPRC']:.2f}, Brier score {perf['Brier']:.2f} "
                "(lower Brier = better-calibrated probabilities)."
            )

        with c2:
            st.markdown("**Predicted risk across all forecast horizons**")
            hz = list(preds.keys())
            vals = [v * 100 if v is not None else 0 for v in preds.values()]
            colors = [risk_level(v)[1] for v in preds.values()]
            fig2 = go.Figure(go.Bar(x=[f"{h}m" for h in hz], y=vals, marker_color=colors,
                                     text=[f"{v:.0f}%" for v in vals], textposition="outside"))
            fig2.update_layout(yaxis_title="Probability of hypertension (%)", yaxis_range=[0, 105],
                                height=280, margin=dict(t=20, b=10, l=20, r=20))
            st.plotly_chart(themed(fig2), width="stretch")
            st.caption(
                "Longer horizons aggregate more history and tend to be predicted with higher "
                "confidence by the underlying model (see notebook Section 9)."
            )

        st.divider()
        st.subheader("Blood-pressure trend & forecast")
        st.caption(
            "Solid lines are the patient's actual recorded readings. The dashed line is the "
            f"forecast to {horizon} months, above — it isn't historical data. It's built from "
            "this model's predicted risk at each trained horizon (6/12/15/18/24m, markers below) "
            "combined with the patient's own recorded trend, so it evolves over time instead of "
            "repeating the last reading."
        )
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=vdf_all["date"], y=vdf_all["PAS"], mode="lines+markers",
                                   name="Systolic (PAS) — recorded", line=dict(color="#38bdf8")))
        fig3.add_trace(go.Scatter(x=vdf_all["date"], y=vdf_all["PAD"], mode="lines+markers",
                                   name="Diastolic (PAD) — recorded", line=dict(color="#fb923c")))
        fig3.add_hline(y=130, line_dash="dot", line_color="#ef6c00", opacity=0.55,
                        annotation_text="Systolic 130 (Stage 1)", annotation_position="top left")
        fig3.add_hline(y=140, line_dash="dash", line_color="#c62828", opacity=0.7,
                        annotation_text="Systolic 140 (Stage 2)", annotation_position="top left")
        fig3.add_hline(y=180, line_dash="dashdot", line_color="#b71c1c", opacity=0.8,
                        annotation_text="Systolic 180 (Crisis)", annotation_position="top left")
        fig3.add_hline(y=80, line_dash="dot", line_color="#ef6c00", opacity=0.4,
                        annotation_text="Diastolic 80 (Stage 1)", annotation_position="bottom right")
        fig3.add_hline(y=90, line_dash="dash", line_color="#c62828", opacity=0.55,
                        annotation_text="Diastolic 90 (Stage 2)", annotation_position="bottom right")

        seed_key = st.session_state.registry_id if st.session_state.patient_source == "registry" \
            else st.session_state.patient_name
        traj, anchors = build_bp_forecast_trajectory(
            st.session_state.visits, horizon, preds, seed_key=seed_key
        )
        future_anchors = anchors[~anchors["is_real"]]
        fig3.add_trace(go.Scatter(
            x=traj["date"], y=traj["PAS"], mode="lines", name=f"Forecast — Systolic (to {horizon}m)",
            line=dict(color=color, dash="dash", width=3),
        ))
        fig3.add_trace(go.Scatter(
            x=traj["date"], y=traj["PAD"], mode="lines", name=f"Forecast — Diastolic (to {horizon}m)",
            line=dict(color=color, dash="dot", width=2),
        ))
        if not future_anchors.empty:
            anchor_colors = [risk_level(p)[1] for p in future_anchors["p"]]
            fig3.add_trace(go.Scatter(
                x=future_anchors["date"], y=future_anchors["PAS"], mode="markers",
                name="Model prediction at each trained horizon",
                marker=dict(size=10, symbol="diamond", color=anchor_colors,
                            line=dict(width=1, color="white")),
                text=[f"{int(m)}m — {p*100:.0f}% risk ({risk_level(p)[0]})"
                      for m, p in zip(future_anchors["months"], future_anchors["p"])],
                hovertemplate="%{text}<extra></extra>",
                showlegend=True,
            ))
        last_row = anchors.iloc[-1]
        fig3.add_annotation(
            x=last_row["date"], y=last_row["PAS"], yshift=18,
            text=f"{p_sel*100:.0f}% risk ({level}) at {horizon}m — {last_row['date'].date().isoformat()}",
            showarrow=False, font=dict(color=color, size=12),
        )
        fig3.update_layout(xaxis_title="Date", yaxis_title="mmHg", height=460,
                            legend=dict(orientation="h", y=1.14))
        st.plotly_chart(themed(fig3), width="stretch")


# --------------------------------------------------------------------------
# Page — Analytics: recorded history + how this patient compares to the
# training population. (No non-forecasted trend charts here — everything
# either informs the model comparison above or the raw recorded record.)
# --------------------------------------------------------------------------
elif st.session_state.page == PAGE_ANALYTICS:
    if not st.session_state.visits:
        st.info(
            "No readings yet for the current patient. Load an existing patient in **👥 Patients**, "
            "or log one in **➕ New Patient**, to see analytics."
        )
    else:
        vdf_all = pd.DataFrame(st.session_state.visits).sort_values("date").reset_index(drop=True)
        last_visit = st.session_state.visits[-1]

        st.subheader(f"Analytics — {st.session_state.patient_name}")

        with st.container(border=True):
            st.markdown("**🗂️ Recorded visit history**")
            display_df = vdf_all.copy()
            display_df["BP category"] = [classify_bp(r.PAS, r.PAD)[0] for r in display_df.itertuples()]
            display_df = display_df.rename(columns={**AGG_LABELS, "date": "Date"})
            st.dataframe(display_df, width="stretch", hide_index=True)
            n1, n2, n3 = st.columns(3)
            n1.metric("Total visits", len(vdf_all))
            n2.metric("First visit", str(vdf_all["date"].iloc[0]))
            n3.metric("Last visit", str(vdf_all["date"].iloc[-1]))
            if st.button("🗑️ Clear all recorded readings"):
                st.session_state.visits = []
                st.rerun()

        st.divider()
        with st.container(border=True):
            st.markdown("**📊 How this patient compares to the training population**")
            st.caption(
                f"Latest recorded values for **{st.session_state.patient_name}** vs. the median "
                f"across the {meta['n_patients']:,}-patient training registry. A cross-sectional "
                "comparison, not a forecast."
            )
            cols = st.columns(4)
            for i, c in enumerate(AGG_COLS):
                med = medians.get(f"{c}_last")
                val = last_visit.get(c)
                with cols[i % 4]:
                    if med is not None and val is not None:
                        st.metric(AGG_LABELS[c], f"{val:.1f}", delta=f"{val - med:+.1f} vs median {med:.1f}",
                                   delta_color="inverse" if c not in ("HDL",) else "normal")
                    else:
                        st.metric(AGG_LABELS[c], "—")


# --------------------------------------------------------------------------
# Page — Guidance: personalized recommendations based on this patient's own
# forecast result, grouped by what needs a clinician, a lifestyle lever, or
# just monitoring.
# --------------------------------------------------------------------------
elif st.session_state.page == PAGE_GUIDANCE:
    if not st.session_state.visits:
        st.info(
            "No readings yet for the current patient. Load an existing patient in **👥 Patients**, "
            "or log one in **➕ New Patient**, to get personalized guidance."
        )
    else:
        horizon = st.session_state.get("horizon_choice", 12)
        vdf_all, last_visit, preds, p_sel, level, color = compute_context(horizon)

        st.subheader(f"💡 Personalized guidance — {st.session_state.patient_name}")
        st.markdown(risk_badge_html(level, color), unsafe_allow_html=True)
        st.caption(
            f"Based on **{st.session_state.patient_name}**'s own profile and most recent "
            f"readings — not just the risk score — at the {horizon}-month forecast horizon "
            "(change this on the **📈 Forecast** page)."
        )

        doctor_tips, lifestyle_tips, monitor_tips = build_personalized_tips(
            st.session_state.profile, st.session_state.visits, last_visit, level, p_sel
        )

        if doctor_tips:
            st.markdown("**🏥 Medical follow-up**")
            for t in doctor_tips:
                st.markdown(f"<div class='tip-item'>{t}</div>", unsafe_allow_html=True)
        if lifestyle_tips:
            st.markdown("**🥗 Lifestyle & self-care**")
            for t in lifestyle_tips:
                st.markdown(f"<div class='tip-item'>{t}</div>", unsafe_allow_html=True)
        if monitor_tips:
            st.markdown("**📊 Monitoring**")
            for t in monitor_tips:
                st.markdown(f"<div class='tip-item'>{t}</div>", unsafe_allow_html=True)
