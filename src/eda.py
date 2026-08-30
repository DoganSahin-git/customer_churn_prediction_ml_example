"""
eda.py
Generates exploratory data analysis plots for the churn dataset.
Run from the project root: python3 src/eda.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from data_prep import load_data, clean_data

sns.set_style("whitegrid")


def plot_churn_balance(df, out_path="images/churn_balance.png"):
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["Churn"].map({1: "Churned", 0: "Retained"}).value_counts()
    colors = ["#4C72B0", "#DD8452"]
    ax.bar(counts.index, counts.values, color=colors)
    ax.set_title("Customer Churn Distribution")
    ax.set_ylabel("Number of customers")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 50, f"{v} ({v/counts.sum():.1%})", ha="center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_tenure_vs_churn(df, out_path="images/tenure_vs_churn.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=df, x="tenure", hue=df["Churn"].map({1: "Churned", 0: "Retained"}),
                 multiple="stack", bins=30, palette=["#4C72B0", "#DD8452"], ax=ax)
    ax.set_title("Tenure (months) vs Churn")
    ax.set_xlabel("Tenure (months)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_monthly_charges_vs_churn(df, out_path="images/monthly_charges_vs_churn.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    churn_label = df["Churn"].map({1: "Churned", 0: "Retained"})
    sns.boxplot(data=df, x=churn_label, y="MonthlyCharges", hue=churn_label,
                palette=["#4C72B0", "#DD8452"], legend=False, ax=ax)
    ax.set_title("Monthly Charges by Churn Status")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_contract_vs_churn(df, out_path="images/contract_vs_churn.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ct = pd.crosstab(df["Contract"], df["Churn"].map({1: "Churned", 0: "Retained"}), normalize="index")
    ct.plot(kind="bar", stacked=True, color=["#4C72B0", "#DD8452"], ax=ax)
    ax.set_title("Churn Rate by Contract Type")
    ax.set_ylabel("Proportion")
    ax.set_xlabel("")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


if __name__ == "__main__":
    raw = load_data()
    df = clean_data(raw)

    plot_churn_balance(df)
    plot_tenure_vs_churn(df)
    plot_monthly_charges_vs_churn(df)
    plot_contract_vs_churn(df)

    print("EDA plots saved to images/")
