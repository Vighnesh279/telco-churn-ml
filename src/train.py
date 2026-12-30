import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix
)

# Load dataset
df = pd.read_csv(
    'data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv'
)

# Clean TotalCharges
df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'], errors='coerce'
)

missing_total_charges = df['TotalCharges'].isna().sum()

df['TotalCharges'] = df['TotalCharges'].fillna(0)

print(
    f"Filled {missing_total_charges} missing TotalCharges values with 0."
)

# Define target and input features
y = (df['Churn'] == 'Yes').astype(int)
X = df.drop(columns=['Churn', 'customerID'])

print("Dataset shape:", df.shape)
print("Input features:", X.shape)
print("Target distribution:")
print(y.value_counts(normalize=True) * 100)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Identify numerical and categorical columns
numeric_cols = X.select_dtypes(
    include=['number']
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=['str', 'object']
).columns.tolist()

# Create preprocessing transformer
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
])

# Fit on training data and transform both datasets
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

# Verify preprocessing
print("\nNumerical columns:", len(numeric_cols))
print("Categorical columns:", len(categorical_cols))
print("Training shape:", X_train_proc.shape)
print("Testing shape:", X_test_proc.shape)
print("Training data type:", type(X_train_proc))

# Train baseline Logistic Regression model
model = LogisticRegression(max_iter=1000)

model.fit(X_train_proc, y_train)

# Generate predictions
y_pred = model.predict(X_test_proc)
y_proba = model.predict_proba(X_test_proc)[:, 1]

# Evaluate baseline model
print("\nBaseline Model Results")

print(f"Accuracy:          {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision:         {precision_score(y_test, y_pred):.4f}")
print(f"Recall:            {recall_score(y_test, y_pred):.4f}")
print(f"F1-score:          {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:           {roc_auc_score(y_test, y_proba):.4f}")
print(f"Average Precision: {average_precision_score(y_test, y_proba):.4f}")

# Confusion matrix visualization
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Stay', 'Churn']
)

disp.plot(cmap='Blues', values_format='d')
plt.title('Confusion Matrix — Logistic Regression')
plt.show()

# Classification report
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=['Stay', 'Churn']
    )
)

# Random Forest with class_weight to handle imbalance
rf = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

# Train the model
rf.fit(X_train_proc, y_train)

# Generate predictions
y_pred_rf = rf.predict(X_test_proc)
y_proba_rf = rf.predict_proba(X_test_proc)[:, 1]

# Evaluate Random Forest
print("\n--- Random Forest ---")

print(f"Accuracy:          {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"Precision:         {precision_score(y_test, y_pred_rf):.4f}")
print(f"Recall:            {recall_score(y_test, y_pred_rf):.4f}")
print(f"F1-score:          {f1_score(y_test, y_pred_rf):.4f}")
print(f"ROC-AUC:           {roc_auc_score(y_test, y_proba_rf):.4f}")
print(f"Average Precision: {average_precision_score(y_test, y_proba_rf):.4f}")

# Random Forest Pipeline for cross-validation
rf_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    ))
])

# Five-fold cross-validation
cv_scores = cross_val_score(
    rf_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring='roc_auc'
)

print("\n--- Random Forest Cross-Validation ---")
print(f"Mean ROC-AUC: {cv_scores.mean():.4f}")
print(f"Standard deviation: {cv_scores.std():.4f}")
print(f"Per-fold scores: {[round(s, 4) for s in cv_scores]}")

# Random Forest feature importance
feature_importance = pd.Series(
    rf.feature_importances_,
    index=preprocessor.get_feature_names_out()
).sort_values(ascending=False)

print("\nTop 10 Random Forest Features:")
print(feature_importance.head(10))

print("\nTop 5 Random Forest Features:")
print(feature_importance.head(5))