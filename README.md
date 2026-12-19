# HyperCare – Hypertension Risk Forecaster (2026)

Predicts whether a patient will be hypertensive 6, 12, 15, 18 or 24 months ahead, using their history of clinical visits.

**Live app:** https://hypercare-forcast.streamlit.app/

## Dashboard

- **Patients:** load an existing patient by ID
- **Forecast:** risk at all five horizons and blood pressure trend
- **Analytics:** visit history and comparison with the training data
- **Guidance:** simple recommendations
- **New Patient:** enter a patient manually and predict their risk

## Data

About 42,000 visits from 17,700 patients at a hypertension specialist centre (1982–2024). The data is not included.

## Method

- Cleaning based on physiological limits
- One row per observation window, so single-visit patients are kept
- Train/test split by patient, with the newest patients in the test set
- Logistic Regression, Random Forest and XGBoost compared
- Predictions explained with SHAP

## Results

### Model comparison (12-month horizon, test set)

| Model | AUROC | AUPRC | F1 | Precision | Recall | Brier |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.855 | 0.939 | 0.840 | 0.868 | 0.814 | 0.149 |
| Random Forest | 0.865 | 0.943 | 0.829 | 0.910 | 0.762 | 0.143 |
| XGBoost | 0.867 | 0.945 | 0.841 | 0.891 | 0.797 | 0.138 |
| XGBoost (tuned) | 0.867 | 0.945 | 0.838 | 0.900 | 0.784 | 0.138 |

For Brier score, lower is better.

### AUROC across horizons

| Model | 6 mo | 12 mo | 15 mo | 18 mo | 24 mo |
|---|---|---|---|---|---|
| Logistic Regression | 0.786 | 0.855 | 0.888 | 0.895 | 0.906 |
| Random Forest | 0.805 | 0.865 | 0.891 | 0.896 | 0.908 |
| XGBoost | 0.808 | 0.867 | 0.893 | 0.900 | 0.912 |

XGBoost is the best model at every horizon.

### Key predictors

SHAP values and Random Forest feature importance point to recent blood pressure, age, BMI, years with hypertension, carotid artery thickness (IMT) and number of blood pressure medications.

## Limitations

The data comes from a single centre and the model has not been externally validated. It is not intended for medical decisions.

## Files

- `app.py`, `patient_data.py` – Streamlit dashboard
- `train_models.py` – trains the five XGBoost models
- `Model_prediction.ipynb` – data exploration, model comparison and SHAP
- `models/` – trained models and metadata

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Without the dataset, the app still works for manual patient entry. The notebook and `train_models.py` need `df_preprocessed_p3.csv`, which is not shared.
