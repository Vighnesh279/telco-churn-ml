[![CI](https://github.com/Vighnesh279/telco-churn-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Vighnesh279/telco-churn-ml/actions/workflows/ci.yml)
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
- Applying IQR bounds to the full dataset detected zero outliers in `tenure`, `MonthlyCharges`, and `TotalCharges`. Although the churn-group boxplots showed some unusual observations, no records were removed.
- `tenure` and `TotalCharges` have a strong positive correlation of 0.8262, which may make individual Logistic Regression coefficients harder to interpret.
- A collinearity experiment removed `TotalCharges` and refitted Logistic Regression using the same train/test split and preprocessing. ROC-AUC decreased from 84.21% to 83.91% (-0.30 percentage points), while Average Precision decreased from 63.43% to 62.95% (-0.48 percentage points). The standardized `tenure` coefficient changed from -1.2575 to -0.8004, while the `MonthlyCharges` coefficient changed from -0.5919 to -0.5021. Both features were retained because removing `TotalCharges` slightly reduced predictive performance, although individual Logistic Regression coefficients remain sensitive to its inclusion.
- The Mann-Whitney U test found a difference in MonthlyCharges distributions between churned and retained customers (p = 3.312e-54); churned customers had a higher median charge of 79.65 compared with 64.425 for retained customers.
- The Mann-Whitney U test also found a difference in tenure distributions (p = 2.420e-208); churned customers had a median tenure of 10 months compared with 38 months for retained customers, highlighting early churn as a retention concern.

## Approach

1. Load and profile the dataset with Pandas.
2. Inspect data types, missing values, numerical summaries, class balance, and feature distributions.
3. Convert `TotalCharges` to numeric and handle its 11 blank entries using the zero-tenure assumption described above.
4. Exclude `customerID` from model inputs and use `Churn` as the target.
5. Split the data into training and test sets using an 80/20 stratified split, with `random_state=42`.
6. Encode the 15 string-based categorical features using OneHotEncoder and standardize the 4 numerical features using StandardScaler. Fit preprocessing on training data and transform the test data.
7. Train and evaluate Logistic Regression and Random Forest models using classification metrics suited to the imbalanced target.
8. Evaluate Random Forest using five-fold cross-validation with ROC-AUC as the scoring metric.

## Results

### Baseline Model — Logistic Regression

The first Logistic Regression model achieved the following results on the test set:

| Metric | Score |
|---|---:|
| Accuracy | 80.55% |
| Precision (Churn) | 65.72% |
| Recall (Churn) | 55.88% |
| F1-score (Churn) | 60.40% |
| ROC-AUC | 84.21% |
| Average Precision | 63.43% |

**Classification Report:**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Stay | 85% | 89% | 87% | 1,035 |
| Churn | 66% | 56% | 60% | 374 |

**Confusion Matrix:**

| Actual / Predicted | Stay | Churn |
|---|---:|---:|
| Stay | 926 | 109 |
| Churn | 165 | 209 |

![Confusion Matrix — Logistic Regression](images/confusion_matrix_logistic_regression.png)

**Key observations:**

- The model correctly identified 209 out of 374 customers who churned, achieving a recall of 55.88%.
- It missed 165 churned customers (false negatives) and incorrectly flagged 109 retained customers (false positives).
- Although accuracy reached 80.55%, the model missed 44.12% of actual churners, making recall particularly important for customer retention.
- A naive model predicting no churn for every customer would achieve 73.46% accuracy but 0% recall for churn.
- ROC-AUC of 0.8421 indicates that the model can rank churners above non-churners across different classification thresholds.
- Average Precision of 0.6343 summarizes precision across recall levels and remains the primary evaluation metric for this imbalanced dataset.

The baseline provides a reference point for evaluating future models. Improving churn detection while managing false positives will be an important objective.

### Random Forest Results

The Random Forest model was trained using 100 trees and `class_weight='balanced'`.

**Cross-validation:**

Using five-fold cross-validation on the training set, Random Forest achieved a mean ROC-AUC of 0.8232 with a standard deviation of 0.0110. Preprocessing was included in the cross-validation pipeline so that it was fitted separately within each fold.

**Key observations:**

- Random Forest achieved higher churn recall (63.10%) than Logistic Regression (55.88%), identifying more actual churners at the default threshold.
- Class weighting improved Random Forest churn recall from 48.66% without weighting to 63.10% with `class_weight='balanced'`.
- Random Forest achieved lower Average Precision (60.34%) than Logistic Regression (63.43%), so Logistic Regression currently performs better according to the project's primary evaluation metric.
- The five-fold cross-validation standard deviation of 0.0110 indicates relatively consistent ROC-AUC performance across the folds.
- Random Forest provides a useful alternative because of its higher churn recall, although this comes with lower precision and more false alarms.

**Top five Random Forest features by importance:**

| Feature | Importance |
|---|---:|
| TotalCharges | 0.1424 |
| tenure | 0.1309 |
| MonthlyCharges | 0.1226 |
| Contract_Month-to-month | 0.0638 |
| OnlineSecurity_No | 0.0381 |

Feature importance indicates how much each feature contributes to impurity reduction in the trees; it does not establish causation or the direction of its relationship with churn. Correlated features such as `tenure` and `TotalCharges` should be interpreted together.

**Precision-Recall Curve:**

![Precision-Recall Curve — Random Forest](images/precision_recall_curve_random_forest.png)

## Model Comparison

**Threshold tuning results (thresholds selected using five-fold out-of-fold training predictions):**

| Model | Selected Threshold | Test Precision | Test Recall | Test F1 | False Positives | False Negatives |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.25 | 49.75% | 81.02% | 61.65% | 306 | 71 |
| Random Forest | 0.30 | 46.52% | 83.96% | 59.87% | 361 | 60 |

**Default-threshold comparison (0.50):**

| Model | Accuracy | Precision (Churn) | Recall (Churn) | F1 (Churn) | ROC-AUC | Average Precision | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% | 84.21% | 63.43% | — |
| Random Forest (balanced) | 77.00% | 55.92% | 63.10% | 59.30% | 82.13% | 60.34% | 0.8232 ± 0.0110 |

**Chosen model: Logistic Regression (threshold 0.25).** It achieves higher Average Precision (0.6343 vs. 0.6034) and better precision and F1 at the selected recall-focused operating points. Random Forest at threshold 0.30 identifies 11 additional churners on the test set, but generates 55 additional false positives, making it an alternative when maximizing churn detection justifies more retention offers.

**Threshold selection methodology:** Final thresholds were selected using five-fold out-of-fold predictions on the training set, choosing the highest threshold achieving at least 80% churn recall. The selected thresholds were then evaluated on the held-out test split. An earlier test-set threshold sweep was used for exploratory analysis, not for selecting the final thresholds.

**Recommended operating point:** Logistic Regression at threshold 0.25, selected using out-of-fold training predictions. On the held-out test split, it achieved 81.02% recall and 49.75% precision.

**Interpretation:**

- Random Forest improves churn recall but sacrifices precision, so it may generate more false alarms. Logistic Regression has higher Average Precision (63.43% vs. 60.34%) and ROC-AUC (84.21% vs. 82.13%).
- Random Forest's cross-validation standard deviation of 0.0110 indicates relatively consistent ROC-AUC across five training folds.
- Logistic Regression is preferable when precision matters more, such as when retention offers are expensive.

**Next step:** Estimate the financial cost of Random Forest's 55 additional false positives against the benefit of identifying 11 additional churners, and determine whether the recall improvement justifies the extra retention offers.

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

### 6. Train and evaluate the models

Open a new terminal at the repository root (or return to the root directory using `cd ..`), then run:

```bash
python -m src.train
```

## Testing

Unit tests use a small synthetic DataFrame fixture and cover:
- Preprocessing output shape.
- Absence of NaN values after preprocessing.
- Binary target labels (0 and 1).

A synthetic fixture keeps unit tests independent of the full Kaggle dataset, allowing CI to run tests without downloading external data.

Run tests from the project root:

```bash
python -m pytest -v
```