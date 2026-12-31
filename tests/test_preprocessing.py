import pandas as pd
import numpy as np
import pytest

from src.pipeline import build_preprocessor


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        'tenure': [1, 24, 60],
        'MonthlyCharges': [29.85, 56.95, 89.10],
        'Contract': ['Month-to-month', 'One year', 'Two year'],
        'InternetService': ['DSL', 'Fiber optic', 'No'],
        'Churn': [1, 0, 0],
    })


def test_preprocessor_output_has_no_nan(sample_df):
    pre = build_preprocessor(
        ['tenure', 'MonthlyCharges'],
        ['Contract', 'InternetService']
    )

    out = pre.fit_transform(sample_df.drop(columns=['Churn']))

    result = out.toarray() if hasattr(out, 'toarray') else out

    assert not np.isnan(result).any()


def test_preprocessor_output_shape(sample_df):
    pre = build_preprocessor(
        ['tenure', 'MonthlyCharges'],
        ['Contract', 'InternetService']
    )

    out = pre.fit_transform(sample_df.drop(columns=['Churn']))

    result = out.toarray() if hasattr(out, 'toarray') else out

    # 2 numeric + 3 Contract + 3 InternetService = 8 columns
    assert result.shape[1] == 8


def test_target_is_binary(sample_df):
    assert set(sample_df['Churn'].unique()) == {0, 1}