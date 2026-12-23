# Telco Customer Churn Prediction

End-to-end machine learning project to predict customer churn on the Telco Customer Churn dataset and serve real-time predictions via a FastAPI REST API.

## Project Structure

```text
Telco_Customer_Churn/
├── data/
│   ├── raw/
│   │   └── Telco-Customer-Churn.csv
│   └── processed/
│       └── telco_clean.csv
├── models/
│   └── churn_model.joblib
├── notebooks/
│   ├── churn_final.ipynb
│   └── Telco_Churn_FastAPI_Bonus.ipynb
├── app/
│   └── app.py
├── reports/
│   └── figures/
├── README.md
└── requirements.txt
```

## Dataset

- **Raw data:** `data/raw/Telco-Customer-Churn.csv` (7,043 customer records; 73.5% non-churn, 26.5% churn)
- **Processed data:** `data/processed/telco_clean.csv`

## Modeling & Results

All data cleaning, exploratory data analysis (EDA), feature engineering, model comparison, hyperparameter tuning, and evaluation are in `notebooks/churn_final.ipynb`.

### 5-Fold Stratified Cross-Validation (Baseline Comparison)

| Model | Accuracy | ROC-AUC | Recall | Precision | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.753 | 0.848 | 0.795 | 0.522 | 0.630 |
| Hist Gradient Boosting | 0.769 | 0.834 | 0.716 | 0.550 | 0.622 |
| Random Forest | 0.783 | 0.831 | 0.649 | 0.582 | 0.614 |
| Decision Tree | 0.730 | 0.653 | 0.491 | 0.491 | 0.491 |
| Dummy | 0.735 | 0.500 | 0.000 | 0.000 | 0.000 |

### Final Tuned Model

- **Selected Model:** Class-balanced `LogisticRegression` pipeline (`RandomizedSearchCV` over `C`)
- **Test ROC-AUC:** `0.8474`
- **Test Recall (Churn = 1):** `0.80` (Accuracy: `0.74`, F1-Score for Churn: `0.62`)
- **Saved Artifact:** `models/churn_model.joblib`

## Setup & Installation

```bash
# Create and activate a virtual environment (Python 3.13 recommended)
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Running the FastAPI Service

Start the API server from the project root (`Telco_Customer_Churn/`):

```bash
uvicorn app.app:app --reload
```

- **Health Check:** `GET http://127.0.0.1:8000/`
- **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Prediction Endpoint:** `POST http://127.0.0.1:8000/predict`

### Example Request (`POST /predict`)

```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 2,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 90.0,
  "TotalCharges": 180.0
}
```

### Example Response

```json
{
  "prediction": "Churn",
  "churn_probability": 0.9381,
  "no_churn_probability": 0.0619,
  "risk_level": "High"
}
```

## Notebooks

- `notebooks/churn_final.ipynb` — Full EDA, feature engineering, model selection, evaluation, and saving `models/churn_model.joblib`.
- `notebooks/Telco_Churn_FastAPI_Bonus.ipynb` — Helper notebook to verify `models/churn_model.joblib`, generate/sync `app/app.py`, and launch the FastAPI server.
