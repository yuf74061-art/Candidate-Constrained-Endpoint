"""Flat, global-only detector with one jointly clipped report per host."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

from .privacy import (
    _clip_vector,
    _positive_finite,
    rho_from_epsilon_delta,
    row_clip,
    sigma_from_rho,
)


@dataclass(frozen=True)
class DetectorConfig:
    epsilon: float = 4.0
    delta: float = 1e-6
    feature_clip: float = 3.0
    report_clip: float = 4.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        rho_from_epsilon_delta(self.epsilon, self.delta)
        _positive_finite(self.feature_clip, "feature_clip")
        _positive_finite(self.report_clip, "report_clip")


@dataclass(frozen=True)
class Release:
    """Flat (source/destination, class 0/1, features then count) blocks.

    There are 4 * (feature_dim + 1) coordinates, or 132 for 32 features.
    """

    config: DetectorConfig
    prototypes: np.ndarray
    sigma: float
    rho: float

    def __post_init__(self) -> None:
        self.config.validate()
        vector = np.asarray(self.prototypes, dtype=float)
        if vector.ndim != 1 or vector.size < 8 or vector.size % 4:
            raise ValueError("prototypes must be a flat vector of 4 * (feature_dim + 1)")
        if not np.isfinite(vector).all():
            raise ValueError("prototypes must be finite")
        _positive_finite(self.sigma, "sigma")
        _positive_finite(self.rho, "rho")
        object.__setattr__(self, "prototypes", vector.copy())


def _host_index(value: int, n_hosts: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError("host indices must be integers")
    if not 0 <= value < n_hosts:
        raise ValueError("host index outside [0, n_hosts)")
    return int(value)


def _window_arrays(window: Any, config: DetectorConfig) -> tuple:
    config.validate()
    n_hosts = window.n_hosts
    if (isinstance(n_hosts, (bool, np.bool_)) or not isinstance(n_hosts, Integral)
            or n_hosts <= 0):
        raise ValueError("n_hosts must be a positive integer")
    features = row_clip(window.features, config.feature_clip)
    n = len(features)
    endpoints = []
    for name in ("src", "dst"):
        endpoint = np.asarray(getattr(window, name))
        if endpoint.ndim != 1 or len(endpoint) != n:
            raise ValueError(f"{name} must match the number of feature rows")
        if n and (endpoint.dtype.kind not in "iu"
                  or np.any(endpoint < 0) or np.any(endpoint >= n_hosts)):
            raise ValueError(f"{name} must contain host indices in [0, n_hosts)")
        endpoints.append(endpoint)
    labels = np.asarray(window.labels)
    if (labels.ndim != 1 or len(labels) != n
            or not np.isin(labels, (0, 1)).all()):
        raise ValueError("labels must be a binary vector matching feature rows")
    return int(n_hosts), endpoints[0], endpoints[1], features, labels


def _host_report(
    host: int, src: np.ndarray, dst: np.ndarray, features: np.ndarray,
    labels: np.ndarray, report_clip: float,
) -> np.ndarray:
    d = features.shape[1]
    vector = np.zeros(4 * (d + 1), dtype=float)
    role_indices = (np.flatnonzero(src == host), np.flatnonzero(dst == host))
    for role_index, idx in enumerate(role_indices):
        if len(idx) == 0:
            continue
        denom = float(len(idx))
        for label in (0, 1):
            selected = idx[labels[idx] == label]
            start = (role_index * 2 + label) * (d + 1)
            if len(selected) > 0:
                vector[start:start + d] += features[selected].sum(axis=0) / denom
            vector[start + d] += len(selected) / denom
    return _clip_vector(vector, report_clip)


def host_report(window: Any, host: int, config: DetectorConfig) -> np.ndarray:
    """Return one jointly clipped source/destination report for sensitivity audits."""
    n_hosts, src, dst, features, labels = _window_arrays(window, config)
    host = _host_index(host, n_hosts)
    return _host_report(host, src, dst, features, labels, config.report_clip)


def raw_report_sum(
    window: Any, config: DetectorConfig, excluded_hosts: set[int] | None = None,
) -> np.ndarray:
    """Sum reports in host order; this unnoised audit query is not private.

    Exclusion removes a host's report, not incident rows from other reports.
    The add/remove sensitivity is report_clip under this report adjacency.
    """
    n_hosts, src, dst, features, labels = _window_arrays(window, config)
    excluded = set() if excluded_hosts is None else {
        _host_index(host, n_hosts) for host in excluded_hosts
    }
    total = np.zeros(4 * (features.shape[1] + 1), dtype=float)
    for host in range(n_hosts):
        if host not in excluded:
            total += _host_report(host, src, dst, features, labels, config.report_clip)
    return total


def make_release(
    window: Any, config: DetectorConfig, seed: int | None = None,
    excluded_hosts: set[int] | None = None,
) -> Release:
    """Spend the full rho budget on one noisy joint-report sum.

    NumPy noise is a research implementation, not a production DP sampler.
    """
    config.validate()
    if seed is not None and (isinstance(seed, (bool, np.bool_))
                             or not isinstance(seed, Integral) or seed < 0):
        raise ValueError("seed must be a nonnegative integer or None")
    # Explicit seeds support repeatable research, not production-private noise.
    rng = np.random.default_rng(seed)
    rho = rho_from_epsilon_delta(config.epsilon, config.delta)
    sigma = sigma_from_rho(config.report_clip, rho)
    raw = raw_report_sum(window, config, excluded_hosts)
    return Release(config, raw + rng.normal(0.0, sigma, size=raw.shape), sigma, rho)


def _block_likelihood(
    features: np.ndarray, blocks: np.ndarray, sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.maximum(blocks[..., -1], 0.0)
    shrink = counts / (counts + sigma + 1e-12)
    means = blocks[..., :-1] * (shrink / np.maximum(counts, 1.0))[..., None]
    margin = 2 * np.sum(features * (means[..., 1, :] - means[..., 0, :]), axis=-1)
    margin += np.sum(means[..., 0, :] ** 2 - means[..., 1, :] ** 2, axis=-1)
    score = np.log1p(counts[..., 1]) - np.log1p(counts[..., 0]) + 0.5 * margin
    support = np.min(counts, axis=-1)
    reliability = (support / (support + sigma + 1e-12)) ** 2
    return score, reliability


def predict(features: np.ndarray, release: Release) -> np.ndarray:
    """Decode both roles with reliability weights and an equal-role fallback.

    Query scoring needs neither labels, endpoints, nor raw training data.
    """
    features = row_clip(features, release.config.feature_clip)
    if release.prototypes.size != 4 * (features.shape[1] + 1):
        raise ValueError("feature dimension does not match release")
    blocks = release.prototypes.reshape(2, 2, features.shape[1] + 1)
    terms, weights = [], []
    for role_index in range(2):
        term, reliability = _block_likelihood(features, blocks[role_index], release.sigma)
        terms.append(term)
        weights.append(np.broadcast_to(reliability, term.shape))
    terms, weights = np.stack(terms), np.stack(weights)
    denominator = weights.sum(axis=0)
    return np.where(
        denominator > 1e-12,
        (terms * weights).sum(axis=0) / np.maximum(denominator, 1e-12),
        terms.mean(axis=0),
    )
