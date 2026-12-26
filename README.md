# Telco Customer Churn Prediction

This project uses customer account, service, and billing information to predict whether a telecom customer is likely to leave the company.

## Dataset

- **Source:** [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Blastchar).
- **Size:** 7,043 customer records and 21 columns.
- **Target:** `Churn` (`Yes` = churned, `No` = stayed).
- **Class distribution:** 1,869 customers (26.54%) churned, while 5,174 (73.46%) stayed. For every customer who churned, approximately 2.77 customers stayed.
- **Missing values:** `TotalCharges` was initially stored as text. Converting it to numbers revealed 11 missing values. All 11 affected customers had `tenure = 0`, so I replaced their missing `TotalCharges` values with `0` to retain those records. This decision is based on the assumption that zero tenure means zero accumulated charges.
- **Identifier:** All 7,043 `customerID` values are unique. This column will be excluded from model inputs because it identifies customers rather than describing their characteristics or service usage.

## Approach

1. Load and profile the dataset with Pandas.
2. Inspect data types, missing values, numerical summaries, class balance, and feature distributions.
3. Convert `TotalCharges` to numeric and handle its 11 blank entries using the zero-tenure assumption described above.
4. Separate the input features into 16 categorical features and 3 numerical features. `SeniorCitizen` is treated as a binary categorical feature even though it is stored as an integer.
5. Exclude `customerID` from model inputs and use `Churn` as the target.

## Results

### Exploratory data analysis

- The target is imbalanced: 26.54% of customers churned and 73.46% stayed. Accuracy alone will not be sufficient to assess model performance.
- Converting `TotalCharges` to numbers revealed 11 missing values. All 11 belonged to customers with zero tenure and were replaced with 0.
- All 7,043 `customerID` values are unique. Since this column only identifies customers and doesn't describe their characteristics or service usage, it will be excluded from predictive features.
- The `tenure` and `MonthlyCharges` histograms show non-uniform distributions. These charts show how each variable is distributed, but they don't tell us whether it is related to churn.

**Model status:** Model training and evaluation are still pending. This section currently reports findings from exploratory data analysis only.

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
