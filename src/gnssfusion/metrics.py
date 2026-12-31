"""Horizontal position error metrics."""
import numpy as np


def horizontal_errors(estimate_ned, truth_ned):
    diff = np.asarray(estimate_ned)[:, :2] - np.asarray(truth_ned)[:, :2]
    return np.linalg.norm(diff, axis=1)


def summarize(errors):
    """Statistics over finite errors, plus the share of epochs that had one."""
    errors = np.asarray(errors, dtype=float)
    valid = errors[np.isfinite(errors)]
    if valid.size == 0:
        raise ValueError("no finite errors to summarize")
    return {
        "rmse_m": float(np.sqrt(np.mean(valid**2))),
        "p95_m": float(np.percentile(valid, 95)),
        "max_m": float(valid.max()),
        "availability": float(valid.size / errors.size),
    }
