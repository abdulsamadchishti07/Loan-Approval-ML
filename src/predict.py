"""
predict.py
Load the saved model, scaler, and encoders, then predict loan approval
for one or more new applicants.

Run directly for a demo prediction:
    python predict.py
"""
import joblib
import pandas as pd

from utils import MODEL_PATH, SCALER_PATH, ENCODERS_PATH, FEATURE_COLUMNS, CATEGORICAL_COLUMNS


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    return model, scaler, encoders


def predict_new_applicants(applicants: pd.DataFrame) -> pd.DataFrame:
    """
    applicants: a DataFrame with the raw (human-readable) feature columns,
    e.g. Gender='Male', Married='Yes', etc. Returns the same DataFrame with
    two new columns: Prediction and Approval_Probability.
    """
    model, scaler, encoders = load_artifacts()

    df = applicants.copy()
    for col in CATEGORICAL_COLUMNS:
        df[col] = encoders[col].transform(df[col].astype(str))

    X = df[FEATURE_COLUMNS]
    X_scaled = scaler.transform(X)

    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)[:, 1] if hasattr(model, "predict_proba") else None

    target_enc = encoders["_target"]
    decoded_preds = target_enc.inverse_transform(preds)

    result = applicants.copy()
    result["Prediction"] = decoded_preds
    if probs is not None:
        result["Approval_Probability"] = probs.round(3)

    return result


if __name__ == "__main__":
    # Example: a couple of sample applicants
    sample_applicants = pd.DataFrame([
        {
            "Gender": "Male", "Married": "Yes", "Dependents": "0",
            "Education": "Graduate", "Self_Employed": "No",
            "ApplicantIncome": 5000, "CoapplicantIncome": 0,
            "LoanAmount": 120, "Loan_Amount_Term": 360,
            "Credit_History": 1.0, "Property_Area": "Urban",
        },
        {
            "Gender": "Female", "Married": "No", "Dependents": "1",
            "Education": "Not Graduate", "Self_Employed": "Yes",
            "ApplicantIncome": 1800, "CoapplicantIncome": 500,
            "LoanAmount": 150, "Loan_Amount_Term": 360,
            "Credit_History": 0.0, "Property_Area": "Rural",
        },
    ])

    output = predict_new_applicants(sample_applicants)
    print(output[["Gender", "Married", "ApplicantIncome", "Prediction", "Approval_Probability"]])
