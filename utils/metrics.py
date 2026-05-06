"""Evaluation metrics for regression models."""

import numpy as np


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² (coefficient of determination) score."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2)
    return 1 - ss_res / (ss_tot + 1e-10)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return np.mean(np.abs(y_true - y_pred))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def per_target_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                        target_names: list = None) -> dict:
    """Compute metrics for each target variable.

    Args:
        y_true: (n, n_targets) true values
        y_pred: (n, n_targets) predicted values
        target_names: list of target names

    Returns:
        metrics: dict mapping target_name -> {r2, mae, rmse}
    """
    if target_names is None:
        target_names = [f"target_{i}" for i in range(y_true.shape[1])]

    results = {}
    for i, name in enumerate(target_names):
        results[name] = {
            'r2': r2_score(y_true[:, i], y_pred[:, i]),
            'mae': mae(y_true[:, i], y_pred[:, i]),
            'rmse': rmse(y_true[:, i], y_pred[:, i]),
        }
    return results
