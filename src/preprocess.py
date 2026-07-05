import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler

from utils import (
    DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN, CATEGORICAL_COLUMNS,
    SCALER_PATH, ENCODERS_PATH, print_section,
)


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle duplicates and missing values."""
    df = df.copy()

    before = len(df)
    df.drop_duplicates(inplace=True)
    print(f"Dropped {before - len(df)} duplicate rows.")

    # Categorical columns -> fill with mode
    for col in ["Gender", "Married", "Dependents", "Self_Employed"]:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Numeric columns -> fill with median
    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())
    df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mode()[0])
    df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])

    return df


def encode_features(df: pd.DataFrame, fit: bool = True):
    """
    Encode categorical columns. If fit=True, fits new LabelEncoders and
    saves them; if fit=False, loads previously saved encoders (used at
    prediction time so categories map consistently).
    """
    df = df.copy()

    if fit:
        encoders = {}
        for col in CATEGORICAL_COLUMNS:
            enc = LabelEncoder()
            df[col] = enc.fit_transform(df[col].astype(str))
            encoders[col] = enc
        if TARGET_COLUMN in df.columns:
            target_enc = LabelEncoder()
            df[TARGET_COLUMN] = target_enc.fit_transform(df[TARGET_COLUMN].astype(str))
            encoders["_target"] = target_enc
        joblib.dump(encoders, ENCODERS_PATH)
    else:
        encoders = joblib.load(ENCODERS_PATH)
        for col in CATEGORICAL_COLUMNS:
            df[col] = encoders[col].transform(df[col].astype(str))

    return df, encoders


def get_features_and_target(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN] if TARGET_COLUMN in df.columns else None
    return X, y


def scale_features(X_train, X_test=None, fit: bool = True):
    if fit:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        joblib.dump(scaler, SCALER_PATH)
        if X_test is not None:
            X_test_scaled = scaler.transform(X_test)
            return X_train_scaled, X_test_scaled, scaler
        return X_train_scaled, scaler
    else:
        scaler = joblib.load(SCALER_PATH)
        return scaler.transform(X_train)


def run_preprocessing_pipeline(path: str = DATA_PATH):
    """Convenience function: load -> clean -> encode -> split features/target."""
    print_section("STEP 1: Loading data")
    df = load_data(path)
    print(df.head())
    print(df.info())

    print_section("STEP 2: Cleaning data")
    print("Missing values before cleaning:")
    print(df.isnull().sum())
    df = clean_data(df)
    print("Missing values after cleaning:")
    print(df.isnull().sum())

    # Drop the ID column, it carries no signal
    if "Loan_ID" in df.columns:
        df = df.drop(columns=["Loan_ID"])

    print_section("STEP 3: Encoding categorical columns")
    df, encoders = encode_features(df, fit=True)
    print(df.head())

    print_section("STEP 4: Splitting features and target")
    X, y = get_features_and_target(df)
    print("X shape:", X.shape, "| y shape:", y.shape)

    return X, y, encoders


if __name__ == "__main__":
    run_preprocessing_pipeline()
