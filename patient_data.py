"""
patient_data.py
----------------
Everything related to loading the ORIGINAL registry dataset
(df_preprocessed_p3.csv, the same file used by train_models.py) and turning
it into the (profile, visits) shape the forecasting engine expects.

Kept separate from app.py so it can be unit-tested without a Streamlit
runtime, and reused identically by the "existing patient" lookup and by any
future batch-scoring script.
"""
import numpy as np
import pandas as pd

DRUG_COLS = [
    "ACEINIBITORI_FINALE", "AT1ANTAGONISTI_FINALE", "BETABLOCCANTI_FINALE",
    "ALFABLOCCANTI_FINALE", "ALFABETABLOCCANTI_FINALE", "DIURETICI_FINALE",
    "DIIDROPIRIDINICI_FINALE", "BENZOTIAZEPINE_FINALE", "FENILALCHILAMINE_FINALE",
]
AGG_COLS = ["PAS", "PAD", "BMI", "CREATININEMIA", "GLICEMIA", "HDL", "LDL", "URICEMIA"]

# Columns required for the app to work with a registry row. Anything else in
# the CSV is ignored, so extra columns from the raw export are harmless.
REQUIRED_COLS = ["CODPAZ", "DATA_EVENTO"]


def load_registry(source) -> pd.DataFrame:
    """Load + lightly clean the raw registry CSV.

    `source` can be a file path (str) or a file-like object (e.g. the object
    returned by st.file_uploader). Mirrors the cleaning in train_models.py
    Section 4, just enough to make the data safe to display and to build
    per-patient feature rows from.
    """
    df = pd.read_csv(source)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"This file doesn't look like the registry dataset — missing "
            f"column(s): {', '.join(missing)}."
        )

    df["DATA_EVENTO"] = pd.to_datetime(df["DATA_EVENTO"], errors="coerce")
    df = df.dropna(subset=["CODPAZ", "DATA_EVENTO"])
    df = df.sort_values(["CODPAZ", "DATA_EVENTO"]).reset_index(drop=True)

    # same out-of-range cleanup as train_models.py, applied defensively
    # (only touches columns that are actually present)
    def clip(col, lo, hi):
        if col in df.columns:
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan

    clip("ALTEZZA", 100, 230)
    clip("BMI", 10, 80)
    clip("PAS", 60, 260)
    clip("PAD", 30, 180)
    clip("LDL", 0, 500)
    clip("HDL", 5, 200)
    clip("URICEMIA", 0.5, 20)
    clip("GLICEMIA", 1, 600)
    clip("CREATININEMIA", 0.01, 15)
    clip("SIVTD", 0.01, 30)
    clip("PPTD", 0.01, 30)
    clip("VSTD", 0.01, 100)
    clip("lvm", 0.01, 700)
    clip("lvmha", 0.01, 400)
    clip("IMTMAX", 0.01, 5)
    clip("ANNIIPERTENSIONE", 0, 70)
    clip("ETA", 0, 110)

    for c in DRUG_COLS:
        if c in df.columns:
            df[c] = df[c].fillna(0)

    if "SESSO" in df.columns:
        df["SESSO"] = df["SESSO"].fillna("U")
        df.loc[~df["SESSO"].isin(["M", "F"]), "SESSO"] = "U"

    return df


def build_patient_directory(df: pd.DataFrame) -> pd.DataFrame:
    """One row per CODPAZ: a lightweight summary used for search/selection."""
    d = df.sort_values(["CODPAZ", "DATA_EVENTO"])
    g = d.groupby("CODPAZ", sort=False)

    agg_kwargs = {"n_visits": ("DATA_EVENTO", "count"),
                  "first_visit": ("DATA_EVENTO", "min"),
                  "last_visit": ("DATA_EVENTO", "max")}
    summary = g.agg(**agg_kwargs)

    last = g.tail(1).set_index("CODPAZ")
    for col, out_col in [("ETA", "age"), ("SESSO", "sex"),
                          ("PAS", "last_PAS"), ("PAD", "last_PAD"),
                          ("BMI", "last_BMI")]:
        summary[out_col] = last[col] if col in last.columns else np.nan

    summary = summary.reset_index()
    summary["last_visit_str"] = summary["last_visit"].dt.date.astype(str)
    return summary


def get_patient_record(df: pd.DataFrame, codpaz, medians: dict):
    """Return (profile, visits) for one patient, in the exact shape the
    forecasting engine (build_feature_row in app.py) expects — the same
    shape produced by the manual-entry form.

    Missing values fall back to the training-set medians shipped in
    models/metadata.json (the same fallback the model's own imputer uses),
    so a patient with an incomplete record still gets a usable forecast.
    """
    g = df[df["CODPAZ"] == codpaz].sort_values("DATA_EVENTO").reset_index(drop=True)
    if g.empty:
        return None, []
    last = g.iloc[-1]

    def num(col, fallback_key=None):
        v = last[col] if col in g.columns else np.nan
        if pd.isna(v):
            v = medians.get(fallback_key or f"{col}_last")
        return float(v) if v is not None else 0.0

    def flag(col):
        v = last[col] if col in g.columns else np.nan
        return int(v) if pd.notna(v) else 0

    profile = {
        "ETA": num("ETA"),
        "SESSO": last["SESSO"] if "SESSO" in g.columns and pd.notna(last["SESSO"]) else "U",
        "ALTEZZA": num("ALTEZZA"),
        "ANNIIPERTENSIONE": num("ANNIIPERTENSIONE"),
        "FUMATORE": flag("FUMATORE"),
        "DIABETE_MELLITO": flag("DIABETE_MELLITO"),
        "IPERTROFIA": bool(flag("IPERTROFIA")),
        "PLACCA": bool(flag("PLACCA")),
        "SIVTD": num("SIVTD"), "PPTD": num("PPTD"), "VSTD": num("VSTD"),
        "lvm": num("lvm"), "lvmha": num("lvmha"), "IMTMAX": num("IMTMAX"),
    }
    for c in DRUG_COLS:
        profile[c] = bool(flag(c))

    visits = []
    for _, r in g.iterrows():
        if pd.isna(r["DATA_EVENTO"]):
            continue
        visit = {"date": r["DATA_EVENTO"].date().isoformat()}
        for c in AGG_COLS:
            v = r[c] if c in g.columns else np.nan
            if pd.isna(v):
                v = medians.get(f"{c}_last")
            visit[c] = float(v) if v is not None else None
        if any(v is None for v in visit.values()):
            continue
        visits.append(visit)

    return profile, visits
