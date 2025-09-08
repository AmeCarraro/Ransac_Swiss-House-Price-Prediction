# RANSAC Swiss House Price Prediction

This project demonstrates how to use RANSAC Regression to estimate house prices in Switzerland based on living space (`LivingSpace`).

## Goal
- Compare classical Linear Regression and RANSAC Regression.  
- Show how RANSAC can ignore outliers (houses with anomalous prices) and produce a more robust estimate.

## Dataset
The project uses the **Swiss House Price Prediction Dataset** from Kaggle.  
You can download it here:  
[https://www.kaggle.com/datasets/etiennekaiser/switzerland-house-price-prediction-data](https://www.kaggle.com/datasets/etiennekaiser/switzerland-house-price-prediction-data)
After that, put the csv inside `data/raw/`

## Structure
- `data/raw/` → contains the dataset CSV with property information.  
- `src/` → Python code:
  - `demo.py` → main script to run the demo
  - `io_utils.py`, `modeling.py`, `plotting.py` → helper functions
- `outputs/` → generated plots and the prediction table