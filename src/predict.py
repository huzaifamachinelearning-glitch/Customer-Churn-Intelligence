from pathlib import Path

import joblib
import pandas as pd


THRESHOLD = 0.55


def predict_churn(input_data):

    project_root = Path(__file__).resolve().parent.parent

    model_path = (
        project_root
        / "models"
        / "churn_model.pkl"
    )

    model = joblib.load(model_path)

    input_df = pd.DataFrame([input_data])

    probability = model.predict_proba(input_df)[0, 1]

    prediction = int(probability >= THRESHOLD)

    return {
        "prediction": prediction,
        "probability": round(probability, 4)
    }

# Temporary content for Test

if __name__ == "__main__":

    sample_customer = {
        "gender": "Female",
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
        "MonthlyCharges": 85.5,
        "TotalCharges": 171.0
    }

    result = predict_churn(sample_customer)

    print(result)