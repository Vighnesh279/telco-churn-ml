from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def build_preprocessor(numeric_cols, categorical_cols):
    """ColumnTransformer: scale numerics, one-hot categoricals."""
    return ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
    ])


def build_lr_pipeline(numeric_cols, categorical_cols):
    return Pipeline([
        ('preprocessor', build_preprocessor(numeric_cols, categorical_cols)),
        ('classifier', LogisticRegression(max_iter=1000)),
    ])


def build_rf_pipeline(numeric_cols, categorical_cols):
    return Pipeline([
        ('preprocessor', build_preprocessor(numeric_cols, categorical_cols)),
        ('classifier', RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )),
    ])