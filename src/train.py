import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
import json

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix
)

from src.pipeline import build_lr_pipeline, build_rf_pipeline

images_dir = Path(__file__).resolve().parents[1] / "images"
images_dir.mkdir(parents=True, exist_ok=True)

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

# Build reusable model pipelines
lr_pipeline = build_lr_pipeline(numeric_cols, categorical_cols)
rf_pipeline = build_rf_pipeline(numeric_cols, categorical_cols)

# Train Logistic Regression on raw training data
lr_pipeline.fit(X_train, y_train)

# Generate Logistic Regression predictions
y_pred = lr_pipeline.predict(X_test)
y_proba = lr_pipeline.predict_proba(X_test)[:, 1]

# Evaluate Logistic Regression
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
plt.savefig(
    images_dir / "confusion_matrix_logistic_regression.png",
    dpi=150,
    bbox_inches="tight"
)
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

# Train Random Forest on raw training data
rf_pipeline.fit(X_train, y_train)

# Generate Random Forest predictions
y_pred_rf = rf_pipeline.predict(X_test)
y_proba_rf = rf_pipeline.predict_proba(X_test)[:, 1]

# Evaluate Random Forest
print("\n--- Random Forest ---")
print(f"Accuracy:          {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"Precision:         {precision_score(y_test, y_pred_rf):.4f}")
print(f"Recall:            {recall_score(y_test, y_pred_rf):.4f}")
print(f"F1-score:          {f1_score(y_test, y_pred_rf):.4f}")
print(f"ROC-AUC:           {roc_auc_score(y_test, y_proba_rf):.4f}")
print(f"Average Precision: {average_precision_score(y_test, y_proba_rf):.4f}")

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
rf_model = rf_pipeline.named_steps['classifier']
fitted_preprocessor = rf_pipeline.named_steps['preprocessor']

feature_importance = pd.Series(
    rf_model.feature_importances_,
    index=fitted_preprocessor.get_feature_names_out()
).sort_values(ascending=False)

print("\nTop 10 Random Forest Features:")
print(feature_importance.head(10))

print("\nTop 5 Random Forest Features:")
print(feature_importance.head(5))

# PR curve — Random Forest
precision, recall, _ = precision_recall_curve(y_test, y_proba_rf)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, label='Random Forest')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve — Random Forest')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(
    images_dir / "precision_recall_curve_random_forest.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()

thresholds = [i / 100 for i in range(10, 91, 5)]

def threshold_sweep(name, y_true, probabilities):
    results = []

    print(f"\n--- {name} ---")
    print("Threshold | Precision | Recall | F1")

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        p = precision_score(y_true, predictions, zero_division=0)
        r = recall_score(y_true, predictions, zero_division=0)
        f = f1_score(y_true, predictions, zero_division=0)

        results.append((threshold, p, r, f))
        print(f"{threshold:.2f}      | {p:.4f}    | {r:.4f} | {f:.4f}")

    best = max(results, key=lambda row: row[3])
    eligible = [row for row in results if row[2] >= 0.80]

    print(f"Best F1 threshold: {best[0]:.2f}")

    if eligible:
        print(f"Lowest threshold with >=80% recall: {min(eligible, key=lambda row: row[0])[0]:.2f}")
        print(f"Highest threshold with >=80% recall: {max(eligible, key=lambda row: row[0])[0]:.2f}")
    else:
        print("No threshold in the sweep achieved 80% recall.")

    print(f"Average Precision: {average_precision_score(y_true, probabilities):.4f}")
    return results

rf_results = threshold_sweep(
    "Random Forest (test-set diagnostic only)",
    y_test,
    y_proba_rf
)

lr_results = threshold_sweep(
    "Logistic Regression (test-set diagnostic only)",
    y_test,
    y_proba
)

# Threshold selection using out-of-fold training predictions
threshold_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Generate out-of-fold probabilities
lr_oof_proba = cross_val_predict(
    lr_pipeline,
    X_train,
    y_train,
    cv=threshold_cv,
    method='predict_proba'
)[:, 1]

rf_oof_proba = cross_val_predict(
    rf_pipeline,
    X_train,
    y_train,
    cv=threshold_cv,
    method='predict_proba'
)[:, 1]

# Select thresholds using training out-of-fold predictions
lr_oof_results = threshold_sweep(
    "Logistic Regression OOF",
    y_train,
    lr_oof_proba
)

rf_oof_results = threshold_sweep(
    "Random Forest OOF",
    y_train,
    rf_oof_proba
)

# Evaluate OOF-selected thresholds on the held-out test split

selected_thresholds = {
    'Logistic Regression': (0.25, y_proba),
    'Random Forest': (0.30, y_proba_rf)
}

test_results = []

for name, (threshold, probabilities) in selected_thresholds.items():

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    test_results.append({
        'Model': name,
        'Threshold': threshold,
        'Precision': precision_score(y_test, predictions),
        'Recall': recall_score(y_test, predictions),
        'F1': f1_score(y_test, predictions),
        'False Positives': fp,
        'False Negatives': fn
    })

print("\n--- Selected Thresholds: Test-Set Evaluation ---")
print(pd.DataFrame(test_results).to_string(index=False))

# Save selected Logistic Regression pipeline for deployment
model_dir = Path(__file__).resolve().parents[1] / "models"
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "pipeline.pkl"
joblib.dump(lr_pipeline, model_path)

metadata = {
    "model": "LogisticRegression",
    "threshold": float(selected_thresholds["Logistic Regression"][0]),
    "features": X.columns.tolist()
}

meta_path = model_dir / "meta.json"

with meta_path.open("w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=2)

print(f"\nSaved model pipeline to: {model_path}")
print(f"Saved model metadata to: {meta_path}")