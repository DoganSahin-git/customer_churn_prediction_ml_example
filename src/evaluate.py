"""
evaluate.py
Loads the saved pipeline, plots a confusion matrix, ROC curve, and
feature importances (for interpretability).

Run from the project root: python3 src/evaluate.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split

from data_prep import load_data, clean_data, get_feature_types
from train import build_pipeline


def main():
    raw = load_data()
    df = clean_data(raw)
    numeric_cols, categorical_cols = get_feature_types(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Refit a Random Forest specifically for feature importances / plots
    rf = build_pipeline(
        numeric_cols, categorical_cols,
        RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
    )
    rf.fit(X_train, y_train)

    # --- Confusion matrix ---
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_estimator(
        rf, X_test, y_test, display_labels=["Retained", "Churned"],
        cmap="Blues", ax=ax
    )
    ax.set_title("Confusion Matrix - Random Forest")
    plt.tight_layout()
    plt.savefig("images/confusion_matrix.png", dpi=120)
    plt.close()

    # --- ROC curve ---
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_estimator(rf, X_test, y_test, ax=ax, curve_kwargs={"color": "#4C72B0"})
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_title("ROC Curve - Random Forest")
    ax.legend()
    plt.tight_layout()
    plt.savefig("images/roc_curve.png", dpi=120)
    plt.close()

    # --- Feature importance ---
    feature_names = rf.named_steps["preprocessor"].get_feature_names_out()
    importances = rf.named_steps["model"].feature_importances_
    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    imp_df = imp_df.sort_values("importance", ascending=False).head(12)
    # clean up sklearn's prefixed names for readability
    imp_df["feature"] = imp_df["feature"].str.replace("num__", "").str.replace("cat__", "")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp_df["feature"][::-1], imp_df["importance"][::-1], color="#4C72B0")
    ax.set_title("Top 12 Feature Importances - Random Forest")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig("images/feature_importance.png", dpi=120)
    plt.close()

    print("Saved: confusion_matrix.png, roc_curve.png, feature_importance.png -> images/")
    print("\nTop 12 features driving churn predictions:")
    print(imp_df.to_string(index=False))


if __name__ == "__main__":
    main()
