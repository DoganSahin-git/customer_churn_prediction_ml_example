"""
data_prep.py
Loads and cleans the Telco Customer Churn dataset.
"""
import pandas as pd


def load_data(path: str = "data/telco_churn.csv") -> pd.DataFrame:
    """Load the raw dataset."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw Telco churn dataframe:
    - Convert TotalCharges to numeric (blank strings -> 0, since these
      are new customers with tenure == 0 who haven't been billed yet)
    - Drop customerID (identifier, not a feature)
    - Encode target Churn as binary (1 = Yes, 0 = No)
    """
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    df = df.drop(columns=["customerID"])

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


def get_feature_types(df: pd.DataFrame, target: str = "Churn"):
    """Split feature columns into numeric and categorical lists."""
    features = df.drop(columns=[target])
    numeric_cols = features.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = features.select_dtypes(include=["object", "str"]).columns.tolist()
    return numeric_cols, categorical_cols


if __name__ == "__main__":
    raw = load_data()
    clean = clean_data(raw)
    num_cols, cat_cols = get_feature_types(clean)
    print(f"Cleaned shape: {clean.shape}")
    print(f"Numeric features ({len(num_cols)}): {num_cols}")
    print(f"Categorical features ({len(cat_cols)}): {cat_cols}")
