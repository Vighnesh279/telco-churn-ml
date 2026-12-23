# Telco Customer Churn Classification — Project Brief

**Tools:** Python, Pandas, Scikit-learn; FastAPI (later); Docker (later).  
**Time budget:** 9 working days, part-time.

## 1. Problem Statement
Customer churn reduces recurring revenue and increases the effort required for telecommunications providers to replace lost customers. This project will train and evaluate a classification model to predict whether a customer will churn using a public Kaggle Telco Customer Churn dataset.

## 2. Business Question
How can the business identify customers at higher risk of churning so retention efforts can be prioritized and recurring revenue protected?

## 3. Dataset
- **Source:** Public Kaggle Telco Customer Churn dataset.
- **Size:** Approximately 7,043 rows and 21 columns.
- **Target:** `Churn`, with two values: `Yes` and `No` (binary classification).
- **Class balance:** Check on load.

## 4. Success Metric
Use **Average Precision (AP)** as the primary metric because it summarizes precision across recall levels and is informative when classes are imbalanced. Also report precision, recall, F1-score, and the confusion matrix at the selected classification threshold.

## 5. Deliverables
- Exploratory data analysis (EDA) notebook.
- Trained and saved classification model.
- Evaluation table comparing baseline and candidate models.
- FastAPI prediction endpoint.
- Dockerized application.
- README with setup, methodology, and usage instructions.
- Live demo of the prediction service.

## 6. Out of Scope
This project will not include deep learning, large language models (LLMs), or a dashboard.

## 7. Risks
- **Class imbalance:** The model may favor the majority class; use imbalance-aware metrics and assess class-aware training options.
- **Missing values:** Incomplete or incorrectly typed fields may disrupt preprocessing; inspect and handle them in the training pipeline.
- **Data leakage:** Identifiers or information unavailable at prediction time may inflate evaluation results; exclude identifiers and fit preprocessing only on training data.
