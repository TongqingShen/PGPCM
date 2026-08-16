from __future__ import annotations

import numpy as np


def regression_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """计算论文验证所用的回归指标。"""
    observed = np.asarray(observed, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    if observed.size != predicted.size or observed.size == 0:
        raise ValueError("观测值与预测值必须等长且非空。")
    residual = predicted - observed
    rmse = float(np.sqrt(np.mean(residual**2)))
    bias = float(np.mean(residual))
    denominator = float(np.sum((observed - observed.mean()) ** 2))
    r2 = float(1.0 - np.sum(residual**2) / denominator) if denominator > 0 else float("nan")
    r = float(np.corrcoef(observed, predicted)[0, 1]) if observed.size > 1 else float("nan")
    mape = float(np.mean(np.abs(residual) / np.maximum(np.abs(observed), 1.0e-12)) * 100.0)
    return {"r2": r2, "r": r, "rmse": rmse, "bias": bias, "mape": mape}
