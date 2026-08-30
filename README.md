# Customer Churn Prediction ML Example

Predicting which telecom customers are likely to cancel their subscription, using the [IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d) (7,043 customers, 20 features).

Churn prediction is a classic, high-value business problem: acquiring a new customer typically costs far more than retaining an existing one, so a model that reliably flags at-risk customers lets a business intervene early (e.g. with a retention offer).

## Problem

Binary classification: will a given customer churn (`Yes`/`No`) based on their account details, services subscribed, and billing information?

**Class balance:** ~73% retained, ~27% churned — imbalanced enough that accuracy alone is a misleading metric, so this project also tracks F1 score and ROC-AUC.

## Project structure

```
customer_churn_prediction_ml_example/
├── data/
│   └── telco_churn.csv        # raw dataset
├── src/
│   ├── data_prep.py           # loading + cleaning
│   ├── eda.py                 # exploratory analysis + plots
│   ├── train.py                # pipeline, training, model comparison
│   └── evaluate.py            # confusion matrix, ROC curve, feature importance
├── images/                    # generated plots
├── models/                    # saved trained pipeline (.joblib)
├── results.csv                # model comparison metrics
└── requirements.txt
```

## Exploratory Data Analysis

**Churn is unevenly distributed**, confirming this is an imbalanced classification problem:

![Churn balance](images/churn_balance.png)

**Contract type is a strong predictor.** Month-to-month customers churn at ~43%, compared to just ~11% for one-year and ~3% for two-year contracts — customers on longer commitments are far more likely to stay:

![Contract vs churn](images/contract_vs_churn.png)

**Newer customers (low tenure) churn more often**, and churned customers skew toward slightly higher monthly charges:

![Tenure vs churn](images/tenure_vs_churn.png)
![Monthly charges vs churn](images/monthly_charges_vs_churn.png)

## Data cleaning

- `TotalCharges` was stored as text and contained 11 blank values, all belonging to brand-new customers with `tenure == 0` who hadn't been billed yet. These were converted to numeric and filled with `0`.
- `customerID` was dropped (identifier, not a predictive feature).
- Target `Churn` was encoded as binary (`1` = churned, `0` = retained).

## Modeling approach

Preprocessing and modeling are combined into a single scikit-learn `Pipeline` (`ColumnTransformer` + estimator) to avoid data leakage between train and test sets, and to make the whole thing exportable as one artifact.

- **Numeric features** (`tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen`): standardized with `StandardScaler`
- **Categorical features** (15 columns, e.g. contract type, internet service, payment method): one-hot encoded

Two models were trained and compared, both with `class_weight="balanced"` to account for the class imbalance:

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression (baseline) | 0.738 | 0.614 | **0.842** |
| Random Forest | **0.771** | **0.626** | 0.839 |

Both models perform similarly, with Logistic Regression slightly ahead on ROC-AUC despite being the simpler model — a good reminder that more complexity doesn't automatically mean better performance, especially on a dataset this size with mostly linear-ish relationships.

**Evaluation (Random Forest):**

![Confusion matrix](images/confusion_matrix.png)
![ROC curve](images/roc_curve.png)

## What drives churn?

Feature importances from the Random Forest line up with the EDA findings: `tenure`, having a month-to-month contract, and total/monthly charges are the strongest signals, followed by lacking online security or tech support add-ons.

![Feature importance](images/feature_importance.png)

## How to run

```bash
git clone <this-repo-url>
cd customer-churn-prediction
pip install -r requirements.txt

python3 src/eda.py       # generates EDA plots into images/
python3 src/train.py     # trains + compares models, saves best pipeline
python3 src/evaluate.py  # generates confusion matrix, ROC curve, feature importance
```

## Possible next steps

- Hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`) on the Random Forest
- Try gradient boosting (XGBoost / LightGBM) for a possible performance lift
- Cost-sensitive threshold tuning — since retention offers cost less than losing a customer, it may be worth optimizing for recall over precision
- Deploy the saved pipeline behind a small API (e.g. FastAPI) for live predictions

## Tech stack

Python · pandas · scikit-learn · matplotlib · seaborn
