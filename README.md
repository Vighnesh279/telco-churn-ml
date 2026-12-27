# Telco Customer Churn Prediction

This project uses customer account, service, and billing information to predict whether a telecom customer is likely to leave the company.

## Dataset

- **Source:** [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Blastchar).
- **Size:** 7,043 customer records and 21 columns.
- **Target:** `Churn` (`Yes` = churned, `No` = stayed).
- **Class distribution:** 1,869 customers (26.54%) churned, while 5,174 (73.46%) stayed. For every customer who churned, approximately 2.77 customers stayed.
- **Missing values:** `TotalCharges` was initially stored as text. Converting it to numbers revealed 11 missing values. All 11 affected customers had `tenure = 0`, so I replaced their missing `TotalCharges` values with `0` to retain those records. This decision is based on the assumption that zero tenure means zero accumulated charges.
- **Identifier:** All 7,043 `customerID` values are unique. This column will be excluded from model inputs because it identifies customers rather than describing their characteristics or service usage.

## EDA Observations

- The dataset is imbalanced: 26.54% of customers churned and 73.46% stayed, so accuracy alone may hide poor detection of churners.
- Among the numerical features, `tenure` has the strongest absolute correlation with churn (-0.3522), followed by `TotalCharges` (-0.1983) and `MonthlyCharges` (+0.1934).
- Churn reaches 54.3% among customers with less than 6 months of tenure, compared with 31.9% for 6–24 months and 14.0% for over 24 months, highlighting early customer retention as an important concern.
- Churn rates are 42.7% for month-to-month contracts, 11.3% for one-year contracts, and 2.8% for two-year contracts, showing a strong association between contract type and retention.
- The overall IQR check detected zero outliers in `tenure`, `MonthlyCharges`, and `TotalCharges`, so customer records were retained rather than discarded.
- `tenure` and `TotalCharges` have a strong positive correlation of 0.8262, which may make individual Logistic Regression coefficients harder to interpret.
- The Mann-Whitney U test found a difference in MonthlyCharges distributions between churned and retained customers (p = 3.312e-54); churned customers had a higher median charge of 79.65 compared with 64.425 for retained customers.
- The Mann-Whitney U test also found a difference in tenure distributions (p = 2.420e-208); churned customers had a median tenure of 10 months compared with 38 months for retained customers, highlighting early churn as a retention concern.

## Approach

1. Load and profile the dataset with Pandas.
2. Inspect data types, missing values, numerical summaries, class balance, and feature distributions.
3. Convert `TotalCharges` to numeric and handle its 11 blank entries using the zero-tenure assumption described above.
4. Separate the input features into 16 categorical features and 3 numerical features. `SeniorCitizen` is treated as a binary categorical feature even though it is stored as an integer.
5. Exclude `customerID` from model inputs and use `Churn` as the target.

## Results

### Exploratory data analysis

- The `tenure` and `MonthlyCharges` histograms show non-uniform distributions. These charts show how each variable is distributed, but they don't tell us whether it is related to churn.

**Model status:** Model training and evaluation are pending. The findings documented so far are based on exploratory data analysis.

## How to run

### 1. Clone the repository

```bash
git clone https://github.com/Vighnesh279/telco-churn-ml.git
cd telco-churn-ml
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add the dataset locally

Download the Telco Customer Churn CSV from the Kaggle source listed above and place it at:

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The `data/raw/` directory is Git-ignored. The dataset is required locally and is not included in this repository.

### 5. Open the EDA notebook

From the repository root, run:

```bash
cd notebooks
jupyter notebook 01_eda.ipynb
```

Run the notebook cells in order.
