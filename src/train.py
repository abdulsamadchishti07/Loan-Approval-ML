"""
train.py
End-to-end training pipeline:
  1. Preprocess data (via preprocess.py)
  2. Quick EDA (saved as PNGs, since we're running from the command line)
  3. Train/test split + feature scaling
  4. Train and compare several algorithms
  5. Evaluate the best model in detail
  6. Save the best model + scaler + encoders to models/
"""
import os
import matplotlib
matplotlib.use("Agg")  # allows saving plots without a display
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report, f1_score,
)

from preprocess import (
    load_data, clean_data, encode_features, get_features_and_target,
    scale_features,
)
from utils import DATA_PATH, MODEL_PATH, print_section

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "notebook", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def run_eda(df: pd.DataFrame) -> None:
    print_section("EDA: saving charts to notebook/figures/")

    plt.figure(figsize=(5, 4))
    sns.countplot(x="Loan_Status", data=df)
    plt.title("Loan Status Distribution")
    plt.savefig(os.path.join(FIGURES_DIR, "loan_status_distribution.png"), bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(5, 4))
    sns.countplot(x="Loan_Status", hue="Education", data=df)
    plt.title("Loan Status by Education")
    plt.savefig(os.path.join(FIGURES_DIR, "loan_status_by_education.png"), bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.boxplot(x="Loan_Status", y="ApplicantIncome", data=df)
    plt.title("Applicant Income by Loan Status")
    plt.savefig(os.path.join(FIGURES_DIR, "income_by_status.png"), bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 6))
    numeric_df = df.select_dtypes(include="number")
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.savefig(os.path.join(FIGURES_DIR, "correlation_heatmap.png"), bbox_inches="tight")
    plt.close()

    print(f"Saved 4 charts to {FIGURES_DIR}")


def compare_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(probability=True, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    results = []
    fitted_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        results.append({
            "Model": name,
            "Test Accuracy": round(acc, 4),
            "F1 Score": round(f1, 4),
            "CV Mean Accuracy": round(cv_scores.mean(), 4),
        })
        fitted_models[name] = model

    results_df = pd.DataFrame(results).sort_values("Test Accuracy", ascending=False)
    return results_df, fitted_models


def main():
    print_section("STEP 1: Load & clean data")
    df = load_data(DATA_PATH)
    df = clean_data(df)
    df_for_eda = df.copy()  # keep human-readable labels for plotting

    if "Loan_ID" in df.columns:
        df = df.drop(columns=["Loan_ID"])

    run_eda(df_for_eda)

    print_section("STEP 2: Encode categorical columns")
    df, encoders = encode_features(df, fit=True)

    print_section("STEP 3: Train/test split")
    X, y = get_features_and_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    print_section("STEP 4: Feature scaling")
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test, fit=True)

    print_section("STEP 5: Train & compare models")
    results_df, fitted_models = compare_models(X_train_scaled, X_test_scaled, y_train, y_test)
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_model_name]
    print(f"\nBest model: {best_model_name}")

    print_section(f"STEP 6: Detailed evaluation of {best_model_name}")
    preds = best_model.predict(X_test_scaled)
    print("Accuracy:", accuracy_score(y_test, preds))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, preds))
    print("\nClassification Report:\n", classification_report(y_test, preds))

    print_section("STEP 7: Save best model")
    joblib.dump(best_model, MODEL_PATH)
    print(f"Saved best model ({best_model_name}) to {MODEL_PATH}")

    results_df.to_csv(
        os.path.join(os.path.dirname(__file__), "..", "models", "model_comparison.csv"),
        index=False,
    )


if __name__ == "__main__":
    main()
