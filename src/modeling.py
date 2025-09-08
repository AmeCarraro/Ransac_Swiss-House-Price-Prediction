import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RANSACRegressor

def pick_columns(df: pd.DataFrame):
    """
    Try to automatically select the feature (X) and target (y) columns 
    based on common names in the Swiss housing dataset.
    You can customize these lists if your dataset uses different names.
    """
    x_candidates = [
        "LivingSpace", "Size", "Living_space", "living_space",
        "Surface", "surface", "Area", "area", "m2", "sqm"
    ]
    y_candidates = [
        "Price", "price", "CHF", "price_chf", "priceCHF", "target"
    ]

    def first_match(candidates):
        cols_lower = {c.lower(): c for c in df.columns}
        for c in candidates:
            if c.lower() in cols_lower:
                return cols_lower[c.lower()]
        return None

    x_col = first_match(x_candidates)
    y_col = first_match(y_candidates)
    return x_col, y_col


def robust_threshold(y: np.ndarray) -> float:
    """
    Estimate a residual threshold for RANSAC using the Median Absolute Deviation (MAD).
    This makes the method more robust to extreme values.
    """
    med = np.median(y)
    mad = np.median(np.abs(y - med)) + 1e-9  # add epsilon to avoid zero
    return 2.5 * 1.4826 * mad  # approx. 2.5 sigma rule


def fit_models(X: np.ndarray, y: np.ndarray):
    """
    Fit both a standard Linear Regression and a RANSAC Regression.
    RANSAC is configured to ignore outliers based on the robust threshold.
    """
    # Linear regression using all data
    lr = LinearRegression().fit(X, y)

    # RANSAC regression (robust to outliers)
    thr = robust_threshold(y)
    ransac = RANSACRegressor(
        estimator=LinearRegression(),
        min_samples=0.5,          # use at least 50% of the data to estimate the model
        residual_threshold=thr,   # threshold to distinguish inliers/outliers
        max_trials=1000,
        random_state=42           # fixed seed for reproducibility
    ).fit(X, y)

    return lr, ransac
