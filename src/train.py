"""
train.py
Trains and compares two classification models (Logistic Regression baseline
and Random Forest) on the Telco churn dataset, using a proper sklearn
Pipeline so preprocessing never leaks information from the test set.

Run from the project root: python3 src/train.py
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_prep import load_data, clean_data, get_feature_types


def build_pipeline(numeric_cols, categorical_cols, model):
    """Bundle preprocessing + model into a single Pipeline object."""
    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def evaluate(name, pipeline, X_test, y_test):
    preds = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]

    print(f"\n{'='*50}\n{name}\n{'='*50}")
    print(f"Accuracy : {accuracy_score(y_test, preds):.3f}")
    print(f"F1 score : {f1_score(y_test, preds):.3f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, proba):.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, preds, target_names=["Retained", "Churned"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))

    return {
        "name": name,
        "accuracy": accuracy_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, proba),
    }


def main():
    raw = load_data()
    df = clean_data(raw)
    numeric_cols, categorical_cols = get_feature_types(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    results = []

    # Baseline: Logistic Regression
    log_reg = build_pipeline(
        numeric_cols, categorical_cols,
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    )
    log_reg.fit(X_train, y_train)
    results.append(evaluate("Logistic Regression (baseline)", log_reg, X_test, y_test))

    # Random Forest
    rf = build_pipeline(
        numeric_cols, categorical_cols,
        RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
    )
    rf.fit(X_train, y_train)
    results.append(evaluate("Random Forest", rf, X_test, y_test))

    # Save the better model (by ROC-AUC) for reuse/deployment
    best = max(results, key=lambda r: r["roc_auc"])
    best_pipeline = log_reg if best["name"].startswith("Logistic") else rf
    import os
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_pipeline, "models/best_pipeline.joblib")
    print(f"\nBest model by ROC-AUC: {best['name']} ({best['roc_auc']:.3f}) -> saved to models/best_pipeline.joblib")

    results_df = pd.DataFrame(results)
    results_df.to_csv("results.csv", index=False)
    print("\nSummary:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
