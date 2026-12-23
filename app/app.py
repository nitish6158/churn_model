
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal


# --------------------------------------------------
# 1. Load Trained Model
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# 2. FastAPI Application
# --------------------------------------------------

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="Predict customer churn probability using a trained ML pipeline.",
    version="1.0.0"
)


# --------------------------------------------------
# 3. Input Schema
# --------------------------------------------------

YesNo = Literal["Yes", "No"]


class CustomerInput(BaseModel):

    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)

    Partner: YesNo
    Dependents: YesNo

    tenure: int = Field(ge=0, le=72)

    PhoneService: YesNo

    MultipleLines: Literal[
        "Yes", "No", "No phone service"
    ]

    InternetService: Literal[
        "DSL", "Fiber optic", "No"
    ]

    OnlineSecurity: Literal[
        "Yes", "No", "No internet service"
    ]

    OnlineBackup: Literal[
        "Yes", "No", "No internet service"
    ]

    DeviceProtection: Literal[
        "Yes", "No", "No internet service"
    ]

    TechSupport: Literal[
        "Yes", "No", "No internet service"
    ]

    StreamingTV: Literal[
        "Yes", "No", "No internet service"
    ]

    StreamingMovies: Literal[
        "Yes", "No", "No internet service"
    ]

    Contract: Literal[
        "Month-to-month", "One year", "Two year"
    ]

    PaperlessBilling: YesNo

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# --------------------------------------------------
# 4. Helper Function
# --------------------------------------------------

def yes_no_to_int(value: str) -> int:
    return 1 if value == "Yes" else 0


# --------------------------------------------------
# 5. Feature Engineering
# --------------------------------------------------

def build_model_input(customer: CustomerInput) -> pd.DataFrame:

    df = pd.DataFrame([customer.model_dump()])

    # Normalize service categories
    service_columns = [
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    for col in service_columns:
        df[col] = df[col].replace({
            "No phone service": "No",
            "No internet service": "No"
        })

    # Convert binary columns
    binary_columns = [
        "Partner",
        "Dependents",
        "PhoneService",
        "PaperlessBilling"
    ]

    for col in binary_columns:
        df[col] = df[col].map(yes_no_to_int)

    # Tenure group
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=[0, 1, 2, 3],
        include_lowest=True
    ).astype(int)

    # Total number of services
    df["num_services"] = (
        (df["PhoneService"] == 1).astype(int)
        + (df["MultipleLines"] == "Yes").astype(int)
        + (df["InternetService"] != "No").astype(int)
        + (df["OnlineSecurity"] == "Yes").astype(int)
        + (df["OnlineBackup"] == "Yes").astype(int)
        + (df["DeviceProtection"] == "Yes").astype(int)
        + (df["TechSupport"] == "Yes").astype(int)
        + (df["StreamingTV"] == "Yes").astype(int)
        + (df["StreamingMovies"] == "Yes").astype(int)
    )

    # Number of protection services
    protection_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport"
    ]

    df["num_protection"] = (
        df[protection_columns] == "Yes"
    ).sum(axis=1)

    # Average monthly spending
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"]
    )

    # Difference between current and average charges
    df["charge_gap"] = (
        df["MonthlyCharges"] - df["avg_monthly_spend"]
    )

    # New customer flag
    df["is_new_customer"] = (
        df["tenure"] <= 6
    ).astype(int)

    # Automatic payment flag
    df["auto_pay"] = (
        df["PaymentMethod"]
        .str.contains("automatic")
        .astype(int)
    )

    # Fiber without technical support
    df["fiber_no_support"] = (
        (df["InternetService"] == "Fiber optic")
        & (df["TechSupport"] == "No")
    ).astype(int)

    # Family account flag
    df["has_family"] = (
        (df["Partner"] == 1)
        | (df["Dependents"] == 1)
    ).astype(int)

    # Log transformation
    df["log_total_charges"] = np.log1p(
        df["TotalCharges"]
    )

    # Monthly charge threshold
    TRAINING_MONTHLY_CHARGES_MEDIAN = 70.35

    df["high_monthly_charge"] = (
        df["MonthlyCharges"] > TRAINING_MONTHLY_CHARGES_MEDIAN
    ).astype(int)

    df["new_customer_high_charge"] = (
        (df["tenure"] <= 6)
        & (df["MonthlyCharges"] > TRAINING_MONTHLY_CHARGES_MEDIAN)
    ).astype(int)

    # Validate model features
    expected_features = list(model.feature_names_in_)

    missing_features = [
        col for col in expected_features
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    return df[expected_features]


# --------------------------------------------------
# 6. Health Check Endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Telco Churn API is running",
        "docs": "/docs"
    }


# --------------------------------------------------
# 7. Prediction Endpoint
# --------------------------------------------------

@app.post("/predict")
def predict_churn(customer: CustomerInput):

    try:

        input_df = build_model_input(customer)

        prediction = int(model.predict(input_df)[0])

        probabilities = model.predict_proba(input_df)[0]

        # Get probability using actual model class labels
        classes = list(model.classes_)

        churn_index = classes.index(1)
        no_churn_index = classes.index(0)

        churn_probability = float(
            probabilities[churn_index]
        )

        no_churn_probability = float(
            probabilities[no_churn_index]
        )

        if churn_probability >= 0.70:
            risk_level = "High"

        elif churn_probability >= 0.40:
            risk_level = "Medium"

        else:
            risk_level = "Low"

        return {
            "prediction": (
                "Churn" if prediction == 1 else "No Churn"
            ),
            "churn_probability": round(
                churn_probability, 4
            ),
            "no_churn_probability": round(
                no_churn_probability, 4
            ),
            "risk_level": risk_level
        }

    except Exception as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )
