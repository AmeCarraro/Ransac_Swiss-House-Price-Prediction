from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def plot_scatter_with_fits(
    X, y, lr, ransac, out_dir: Path,
    x_label: str = "Living space (m²)",
    y_label: str = "Price (CHF)"
):
    """
    Create and save plots comparing Linear Regression and RANSAC Regression.

    Parameters
    ----------
    X : np.ndarray
        Feature values (e.g. living space in m²).
    y : np.ndarray
        Target values (e.g. house prices in CHF).
    lr : sklearn.linear_model.LinearRegression
        Fitted Linear Regression model.
    ransac : sklearn.linear_model.RANSACRegressor
        Fitted RANSAC model.
    out_dir : Path
        Directory where plots will be saved.
    x_label : str, optional
        Label for the x-axis (default: "Living space (m²)").
    y_label : str, optional
        Label for the y-axis (default: "Price (CHF)").

    Returns
    -------
    tuple[str, str | None]
        Path to the Linear vs RANSAC plot, and path to the inliers/outliers plot 
        (or None if the inlier mask is not available).
    """
    # Make sure the output directory exists
    out_dir.mkdir(parents=True, exist_ok=True)

    # Generate values for a smooth line
    x_min, x_max = float(X.min()), float(X.max())
    X_line = np.linspace(x_min, x_max, 200).reshape(-1, 1)

    # Predictions from both models
    y_lr = lr.predict(X_line)
    y_rs = ransac.predict(X_line)

    # Plot: Linear vs RANSAC
    plt.figure(figsize=(8, 5))
    plt.scatter(X, y, alpha=0.35, label="Data")
    plt.plot(X_line, y_lr, label="Linear Regression", linewidth=2)
    plt.plot(X_line, y_rs, label="RANSAC Regression", linewidth=2)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.legend()
    path1 = out_dir / "fit_lr_vs_ransac.png"
    plt.tight_layout()
    plt.savefig(path1, dpi=160)
    plt.close()

    # Plot: Inliers vs Outliers (if mask available)
    inlier_mask = getattr(ransac, "inlier_mask_", None)
    if inlier_mask is not None:
        plt.figure(figsize=(8, 5))
        plt.scatter(X[inlier_mask], y[inlier_mask], alpha=0.5, label="Inliers")
        plt.scatter(X[~inlier_mask], y[~inlier_mask], alpha=0.6, label="Outliers")
        plt.plot(X_line, y_rs, linewidth=2, label="RANSAC fit")
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.legend()
        path2 = out_dir / "inliers_outliers_ransac.png"
        plt.tight_layout()
        plt.savefig(path2, dpi=160)
        plt.close()
        return str(path1), str(path2)

    return str(path1), None
