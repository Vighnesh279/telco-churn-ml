import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

# Load and clean dataset
df = pd.read_csv(
    'data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv'
)

df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'], errors='coerce'
)

df['TotalCharges'] = df['TotalCharges'].fillna(0)


# Define target and features
y = (df['Churn'] == 'Yes').astype(int)
X = df.drop(columns=['Churn', 'customerID'])


# Create the same train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


def fit_logistic_regression(X_train, X_test, y_train, y_test):

    # Identify numerical and categorical columns
    numeric_cols = X_train.select_dtypes(
        include=['number']
    ).columns.tolist()

    categorical_cols = X_train.select_dtypes(
        include=['str', 'object']
    ).columns.tolist()

    # Create preprocessing transformer
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

    # Preprocess training and testing data
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # Train Logistic Regression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_proc, y_train)

    # Predict probabilities and calculate AUC
    y_proba = model.predict_proba(X_test_proc)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)

    # Extract coefficients with feature names
    coefficients = pd.Series(
        model.coef_[0],
        index=preprocessor.get_feature_names_out()
    )

    return auc, ap, coefficients


# Option A: Keep TotalCharges
auc_with, ap_with, coef_with = fit_logistic_regression(
    X_train, X_test, y_train, y_test
)


# Option B: Remove TotalCharges
X_train_without = X_train.drop(columns=['TotalCharges'])
X_test_without = X_test.drop(columns=['TotalCharges'])

auc_without, ap_without, coef_without = fit_logistic_regression(
    X_train_without,
    X_test_without,
    y_train,
    y_test
)


# Compare AUC
print("\n--- ROC-AUC Comparison ---")
print(f"AUC with TotalCharges:    {auc_with:.4f}")
print(f"AUC without TotalCharges: {auc_without:.4f}")

auc_change = (auc_without - auc_with) * 100

print(f"AUC change: {auc_change:+.4f} percentage points")

print("\n--- Average Precision Comparison ---")
print(f"AP with TotalCharges:    {ap_with:.4f}")
print(f"AP without TotalCharges: {ap_without:.4f}")
ap_change = (ap_without - ap_with) * 100

print(f"AP change: {ap_change:+.4f} percentage points")

# Compare selected coefficients
print("\n--- Coefficient Comparison ---")

for feature in ['num__tenure', 'num__MonthlyCharges']:

    before = coef_with[feature]
    after = coef_without[feature]

    print(f"\n{feature}")
    print(f"With TotalCharges:    {before:+.6f}")
    print(f"Without TotalCharges: {after:+.6f}")
    print(f"Change:               {after - before:+.6f}")