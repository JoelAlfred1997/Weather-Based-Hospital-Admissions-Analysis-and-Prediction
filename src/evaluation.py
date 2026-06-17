"""Evaluation metrics.

The task is regression, so the metrics are MAE, MSE, RMSE, and R-squared.
(Classification metrics such as AUC-ROC / F1 do not apply here.)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict:
    """Return MAE, MSE, RMSE, and R-squared as a dict."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def print_metrics(name: str, metrics: dict) -> None:
    """Pretty-print a metrics dict."""
    print(f"{name}:")
    for k, v in metrics.items():
        print(f"  {k:5s} = {v:.3f}")
