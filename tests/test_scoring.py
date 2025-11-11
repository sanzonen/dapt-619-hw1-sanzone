"""
Unit tests for the scoring process.
Tests that the Linear Regression model produces valid predictions.
"""

import joblib
import pandas as pd
import numpy as np


def test_scoring():
    """
    Test function to ensure the scoring process works correctly.
    Includes three checks:
    1. Number of predictions matches number of input values
    2. All predictions are finite (not NaN or inf)
    3. All predictions are positive (greater than zero)
    """
    # Load the model
    model_path = "./models/linear_regression_pipeline.joblib"
    pipeline = joblib.load(model_path)
    
    # Create test data
    df = pd.DataFrame({"eruptions": [1.5, 2.0, 3.0]})
    
    # Make predictions
    preds = pipeline.predict(df[["eruptions"]])
    
    # Test 1: Number of predictions matches number of inputs
    assert len(preds) == len(df["eruptions"]), \
        f"Expected {len(df['eruptions'])} predictions, but got {len(preds)}"
    
    # Test 2: All predictions are finite (not NaN or inf)
    assert np.all(np.isfinite(preds)), \
        "Some predictions are NaN or inf"
    
    # Test 3: All predictions are positive (greater than zero)
    assert np.all(preds > 0), \
        "Some predictions are not positive"
    
    print("All tests passed!")