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

## Results (test set AUROC, XGBoost)

| Horizon (months) | 6 | 12 | 15 | 18 | 24 |
|---|---|---|---|---|---|
| AUROC | 0.81 | 0.87 | 0.89 | 0.90 | 0.91 |

## Limitations

The data comes from a single centre and the model has not been externally validated. It is not intended for medical decisions.

## Run the notebook

Install the libraries with `pip install -r requirements.txt`, then open `Model_prediction.ipynb`. It needs `df_preprocessed_p3.csv`, which is not shared.
