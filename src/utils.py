"""
utils.py
Shared helper functions used across the project.
"""
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "loan.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "scaler.pkl")
ENCODERS_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "encoders.pkl")

FEATURE_COLUMNS = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History", "Property_Area",
]
TARGET_COLUMN = "Loan_Status"
CATEGORICAL_COLUMNS = [
    "Gender", "Married", "Dependents", "Education",
    "Self_Employed", "Property_Area",
]


def print_section(title: str) -> None:
    """Pretty-print a section header to keep console output readable."""
    bar = "=" * 60
    print(f"\n{bar}\n{title}\n{bar}")
