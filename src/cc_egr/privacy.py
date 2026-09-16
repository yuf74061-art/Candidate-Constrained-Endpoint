"""Clipping and Gaussian calibration for joint host reports."""

from __future__ import annotations

from math import isfinite, log, sqrt
from numbers import Real

import numpy as np


def _positive_finite(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive number")
    value = float(value)
    if not isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def rho_from_epsilon_delta(epsilon: float, delta: float) -> float:
    """Convert an (epsilon, delta) budget to rho, preserving frozen arithmetic."""
    epsilon = _positive_finite(epsilon, "epsilon")
    delta = _positive_finite(delta, "delta")
    if delta >= 1.0:
        raise ValueError("delta must lie in (0, 1)")
    rho = (sqrt(log(1.0 / delta) + epsilon) - sqrt(log(1.0 / delta))) ** 2
    return _positive_finite(rho, "derived rho")


def sigma_from_rho(sensitivity: float, rho: float) -> float:
    """Gaussian standard deviation for add/remove report sensitivity."""
    sensitivity = _positive_finite(sensitivity, "sensitivity")
    rho = _positive_finite(rho, "rho")
    return _positive_finite(sensitivity / sqrt(2.0 * rho), "derived sigma")


def row_clip(features: np.ndarray, clip_norm: float) -> np.ndarray:
    """Sanitize nonfinite features, then clip each row to an L2 ball."""
    clip_norm = _positive_finite(clip_norm, "clip_norm")
    array = np.asarray(features, dtype=float)
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError("features must be a matrix with at least one column")
    array = np.nan_to_num(array, nan=0.0, posinf=clip_norm, neginf=-clip_norm)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array * np.minimum(1.0, clip_norm / np.maximum(norms, 1e-12))


def _clip_vector(vector: np.ndarray, clip_norm: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0 or norm <= clip_norm:
        return vector
    return vector * (clip_norm / norm)
