"""
Trains the hypertension-forecasting XGBoost models for all 5 horizons,
replicating the exact pipeline from hypertension_forecasting.ipynb (Task 1),
and saves everything the Streamlit dashboard needs.
"""
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                              precision_score, recall_score, brier_score_loss)
from xgboost import XGBClassifier

RANDOM_STATE = 42
RAW_PATH = '/mnt/user-data/uploads/df_preprocessed_p3.csv'
OUT_DIR = '/home/claude/dashboard/models'

# ---------------------------------------------------------------- Section 2
df_raw = pd.read_csv(RAW_PATH)

# ---------------------------------------------------------------- Section 4 (cleaning)
df = df_raw.copy()

for c in ['DATA_EVENTO', 'DATADINASCITA', 'DATA_ANAMNESI']:
    df[c] = pd.to_datetime(df[c], errors='coerce')

df = df.sort_values(['CODPAZ', 'DATA_EVENTO']).reset_index(drop=True)

df.loc[df['ALTEZZA'] < 10, 'ALTEZZA'] = df.loc[df['ALTEZZA'] < 10, 'ALTEZZA'] * 100
df.loc[(df['ALTEZZA'] < 100) | (df['ALTEZZA'] > 230), 'ALTEZZA'] = np.nan

df.loc[(df['BMI'] < 10) | (df['BMI'] > 80), 'BMI'] = np.nan

df.loc[(df['PAS'] < 60) | (df['PAS'] > 260), 'PAS'] = np.nan
df.loc[(df['PAD'] < 30) | (df['PAD'] > 180), 'PAD'] = np.nan
for c in ['PASITMINM', 'PASITMAXM', 'PAMIN_BEFORETERAPIA', 'PAMAX_BEFORETERAPIA']:
    df.loc[(df[c] < 40) | (df[c] > 300), c] = np.nan

df.loc[(df['LDL'] < 0) | (df['LDL'] > 500), 'LDL'] = np.nan
df.loc[(df['HDL'] < 5) | (df['HDL'] > 200), 'HDL'] = np.nan
df.loc[(df['URICEMIA'] < 0.5) | (df['URICEMIA'] > 20), 'URICEMIA'] = np.nan
df.loc[(df['GLICEMIA'] <= 0) | (df['GLICEMIA'] > 600), 'GLICEMIA'] = np.nan
df.loc[(df['CREATININEMIA'] <= 0) | (df['CREATININEMIA'] > 15), 'CREATININEMIA'] = np.nan

df.loc[(df['SIVTD'] <= 0) | (df['SIVTD'] > 30), 'SIVTD'] = np.nan
df.loc[(df['PPTD'] <= 0) | (df['PPTD'] > 30), 'PPTD'] = np.nan
df.loc[(df['VSTD'] <= 0) | (df['VSTD'] > 100), 'VSTD'] = np.nan
df.loc[(df['lvm'] <= 0) | (df['lvm'] > 700), 'lvm'] = np.nan
df.loc[(df['lvmha'] <= 0) | (df['lvmha'] > 400), 'lvmha'] = np.nan
df.loc[(df['IMTMAX'] <= 0) | (df['IMTMAX'] > 5), 'IMTMAX'] = np.nan

df.loc[(df['ANNIIPERTENSIONE'] < 0) | (df['ANNIIPERTENSIONE'] > 70), 'ANNIIPERTENSIONE'] = np.nan
df.loc[(df['ETA'] < 0) | (df['ETA'] > 110), 'ETA'] = np.nan

df['SESSO'] = df['SESSO'].fillna('U')
df.loc[~df['SESSO'].isin(['M', 'F']), 'SESSO'] = 'U'

df['FUMATORE_missing'] = df['FUMATORE'].isna().astype(int)
df['DIABETE_missing'] = df['DIABETE_MELLITO'].isna().astype(int)

# ---------------------------------------------------------------- Section 5 (feature engineering)
DRUG_COLS = ['ACEINIBITORI_FINALE', 'AT1ANTAGONISTI_FINALE', 'BETABLOCCANTI_FINALE',
             'ALFABLOCCANTI_FINALE', 'ALFABETABLOCCANTI_FINALE', 'DIURETICI_FINALE',
             'DIIDROPIRIDINICI_FINALE', 'BENZOTIAZEPINE_FINALE', 'FENILALCHILAMINE_FINALE']
for c in DRUG_COLS:
    df[c] = df[c].fillna(0)
df['n_drug_classes'] = df[DRUG_COLS].sum(axis=1)
df['on_therapy'] = (df['n_drug_classes'] > 0).astype(int)

BP_TREND_COLS = ['PAS', 'PAD']
AGG_COLS = ['PAS', 'PAD', 'BMI', 'CREATININEMIA', 'GLICEMIA', 'HDL', 'LDL', 'URICEMIA']
LAST_ONLY_COLS = (['ETA', 'ALTEZZA', 'SIVTD', 'PPTD', 'VSTD', 'lvm', 'lvmha', 'IMTMAX',
                    'ANNIIPERTENSIONE', 'SESSO', 'FUMATORE', 'FUMATORE_missing',
                    'DIABETE_MELLITO', 'DIABETE_missing', 'IPERTROFIA', 'PLACCA',
                    'n_drug_classes', 'on_therapy'] + DRUG_COLS)


def build_window_dataset(df, horizon):
    code_col = f'cod_{horizon}'
    label_col = f'event_cod_{horizon}'
    nprior_col = f'num_prior_visits_cod_{horizon}'
    delta_col = f'delta_t_obs_cod_{horizon}'
    delta_target_col = f'delta_t_obs_cod_{horizon}_target'

    d = df.sort_values([code_col, nprior_col]).copy()
    grp = d.groupby(code_col, sort=False)

    last = grp.tail(1).set_index(code_col)
    first = grp.head(1).set_index(code_col)

    out = pd.DataFrame(index=last.index)
    out['window_id'] = out.index
    out['CODPAZ'] = last['CODPAZ']
    out['window_end_date'] = last['DATA_EVENTO']
    n_visits = grp[nprior_col].max()
    out['n_visits_window'] = n_visits
    out['is_single_visit_window'] = (n_visits == 1).astype(int)
    out['window_duration_days'] = grp[delta_col].max()
    out['horizon_target_days'] = last[delta_target_col]
    out[label_col] = last[label_col]

    for c in LAST_ONLY_COLS:
        out[f'{c}_last'] = last[c]

    for c in AGG_COLS:
        agg = grp[c].agg(['mean', 'min', 'max'])
        out[f'{c}_last'] = last[c]
        out[f'{c}_mean'] = agg['mean']
        out[f'{c}_min'] = agg['min']
        out[f'{c}_max'] = agg['max']

    for c in BP_TREND_COLS:
        trend = last[c] - first[c]
        trend = trend.where(n_visits > 1)
        out[f'{c}_trend'] = trend

    return out.reset_index(drop=True)


# ---------------------------------------------------------------- Section 6 (split + preprocessing)
def chronological_patient_split(wdf, test_size=0.2):
    patient_first_date = wdf.groupby('CODPAZ')['window_end_date'].min().sort_values()
    patients_sorted = patient_first_date.index.to_numpy()
    n_test = int(len(patients_sorted) * test_size)
    test_patients = set(patients_sorted[-n_test:])
    is_test = wdf['CODPAZ'].isin(test_patients)
    return wdf[~is_test].copy(), wdf[is_test].copy()


def get_feature_lists(wdf, label_col):
    drop_cols = {'window_id', 'CODPAZ', 'window_end_date', label_col}
    cat_cols = ['SESSO_last']
    num_cols = [c for c in wdf.columns if c not in drop_cols and c not in cat_cols]
    return num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols, scale_numeric):
    num_steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale_numeric:
        num_steps.append(('scaler', StandardScaler()))
    num_pipe = Pipeline(num_steps)
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(handle_unknown='ignore')),
    ])
    return ColumnTransformer([('num', num_pipe, num_cols), ('cat', cat_pipe, cat_cols)])


def evaluate(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        'AUROC': roc_auc_score(y_true, y_prob),
        'AUPRC': average_precision_score(y_true, y_prob),
        'F1': f1_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'Brier': brier_score_loss(y_true, y_prob),
    }


# ---------------------------------------------------------------- Train all 5 horizons
HORIZONS = [6, 12, 15, 18, 24]
metadata = {'horizons': {}, 'median_values': {}, 'mode_values': {}}

for h in HORIZONS:
    label_col = f'event_cod_{h}'
    wdf = build_window_dataset(df, h)
    train_df, test_df = chronological_patient_split(wdf, test_size=0.2)
    num_cols, cat_cols = get_feature_lists(wdf, label_col)

    X_train, y_train = train_df[num_cols + cat_cols], train_df[label_col]
    X_test, y_test = test_df[num_cols + cat_cols], test_df[label_col]

    pos, neg = y_train.sum(), len(y_train) - y_train.sum()
    pre_xgb = build_preprocessor(num_cols, cat_cols, scale_numeric=False)
    xgb = Pipeline([('pre', pre_xgb), ('clf', XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=neg / pos,
        eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=-1))])
    xgb.fit(X_train, y_train)
    perf = evaluate(y_test, xgb.predict_proba(X_test)[:, 1])

    joblib.dump({'pipeline': xgb, 'num_cols': num_cols, 'cat_cols': cat_cols,
                 'label_col': label_col}, f'{OUT_DIR}/model_h{h}.joblib')

    metadata['horizons'][h] = {
        'num_cols': num_cols, 'cat_cols': cat_cols, 'label_col': label_col,
        'test_perf': {k: round(v, 4) for k, v in perf.items()},
        'n_train': int(len(train_df)), 'n_test': int(len(test_df)),
        'positive_rate_train': round(float(y_train.mean()), 4),
        'positive_rate_test': round(float(y_test.mean()), 4),
    }
    print(f'Horizon {h}: AUROC={perf["AUROC"]:.3f}  AUPRC={perf["AUPRC"]:.3f}  '
          f'n_train={len(train_df)}  n_test={len(test_df)}')

# ---------------------------------------------------------------- Reference stats for the UI
# Use the 12-month window dataset (largest, most representative) to derive
# sensible input defaults/ranges and imputation fallbacks for the dashboard.
wdf_ref = build_window_dataset(df, 12)
ref_cols = ['PAS_last', 'PAD_last', 'BMI_last', 'ETA_last', 'ANNIIPERTENSIONE_last',
            'CREATININEMIA_last', 'GLICEMIA_last', 'HDL_last', 'LDL_last', 'URICEMIA_last',
            'SIVTD_last', 'PPTD_last', 'VSTD_last', 'lvm_last', 'lvmha_last', 'IMTMAX_last',
            'ALTEZZA_last']
for c in ref_cols:
    if c in wdf_ref.columns:
        s = wdf_ref[c].dropna()
        metadata['median_values'][c] = float(s.median()) if len(s) else None

metadata['n_patients'] = int(df['CODPAZ'].nunique())
metadata['n_visits'] = int(len(df))
metadata['drug_cols'] = DRUG_COLS

with open(f'{OUT_DIR}/metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print('\nDone. Models + metadata saved to', OUT_DIR)
