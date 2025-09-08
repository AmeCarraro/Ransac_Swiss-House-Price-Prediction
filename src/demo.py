import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.io_utils import ensure_dirs, load_csv, find_csv, default_paths
from src.modeling import pick_columns, fit_models
from src.plotting import plot_scatter_with_fits


def main():
    parser = argparse.ArgumentParser(description="Swiss House Prices: Linear vs RANSAC")
    parser.add_argument(
        "-f", "--file", type=str, default=None,
        help="Path to the CSV file (optional). If not provided, the program looks in data/raw/"
    )
    parser.add_argument(
        "--x", type=str, default=None,
        help="Name of the feature column (e.g. LivingSpace)"
    )
    parser.add_argument(
        "--y", type=str, default=None,
        help="Name of the target column (e.g. Price)"
    )
    args = parser.parse_args()

    # Ensure required directories exist
    paths = ensure_dirs()

    # Locate the CSV file
    csv_path = Path(args.file) if args.file else find_csv(paths["data_raw"])
    if csv_path is None or not csv_path.exists():
        print("CSV not found. Place the file in data/raw/ or use -f to specify the path.")
        print("Example: python -m src.demo -f data/raw/swiss.csv")
        return

    print(f"Loading dataset: {csv_path}")
    df = load_csv(csv_path)

    # Select columns for X and y
    x_col = args.x or pick_columns(df)[0]
    y_col = args.y or pick_columns(df)[1]
    if x_col is None or y_col is None:
        print("No suitable columns found automatically.")
        print(f"Available columns: {list(df.columns)}")
        print("Use --x and --y to specify, e.g. --x LivingSpace --y Price")
        return

    # Extract feature (X) and target (y)
    X = df[[x_col]].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)

    # Clean data: remove NaN and infinite values
    mask = np.isfinite(X).ravel() & np.isfinite(y)
    X, y = X[mask], y[mask]

    # Fit models: Linear Regression and RANSAC
    lr, ransac = fit_models(X, y)

    # Generate plots
    p1, p2 = plot_scatter_with_fits(X, y, lr, ransac, paths["outputs"], x_label=x_col, y_label=y_col)
    print(f"Linear vs RANSAC plot saved to: {p1}")
    if p2:
        print(f"Inliers/Outliers plot saved to: {p2}")

    # Compute quick metrics
    from sklearn.metrics import mean_absolute_error, r2_score
    y_lr_hat = lr.predict(X)
    y_rs_hat = ransac.predict(X)
    print(f"Linear Regression -> MAE: {mean_absolute_error(y, y_lr_hat):.2f} | R2: {r2_score(y, y_lr_hat):.3f}")
    print(f"RANSAC Regression -> MAE: {mean_absolute_error(y, y_rs_hat):.2f} | R2: {r2_score(y, y_rs_hat):.3f}")

    # === Generate prediction table every 5 m² ===
    min_size = int(X.min())
    max_size = int(X.max())

    # LivingSpace values in steps of 5
    sizes = np.arange(min_size, max_size + 1, 5).reshape(-1, 1)

    pred_lr = lr.predict(sizes)
    pred_ransac = ransac.predict(sizes)

    df_pred = pd.DataFrame({
        "LivingSpace_m2": sizes.ravel(),
        "Price_LR": pred_lr,
        "Price_RANSAC": pred_ransac
    })

    # Save table in outputs
    csv_path = default_paths()["outputs"] / "price_table.csv"
    df_pred.to_csv(csv_path, index=False)
    print(f"Prediction table saved to: {csv_path}")


if __name__ == "__main__":
    main()
