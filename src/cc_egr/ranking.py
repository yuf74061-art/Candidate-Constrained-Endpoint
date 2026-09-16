"""Label-free source enrichment and candidate-confined strict rankings.

Query endpoints are observable inputs; ranking does not privatize query data.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np
from scipy.stats import binom, rankdata

from .privacy import _positive_finite


def _score_vector(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("scores must be one finite vector")
    return scores


def _id_vector(ids: np.ndarray | None, n: int) -> np.ndarray:
    if ids is None:
        return np.arange(n)
    ids = np.asarray(ids)
    if ids.ndim != 1 or len(ids) != n:
        raise ValueError("ids must be a vector matching scores")
    if n and ids.dtype.kind not in "iu":
        raise ValueError("ids must be integers")
    if len(np.unique(ids)) != n:
        raise ValueError("ids must be unique")
    return ids


def stable_order(scores: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Return row indices ordered by descending score, then ascending immutable ID."""
    scores = _score_vector(scores)
    ids = _id_vector(ids, len(scores))
    return np.lexsort((ids, -scores))


def _counts(n: int, alert_rate: float, candidate_multiplier: float) -> tuple[int, int]:
    alert_rate = _positive_finite(alert_rate, "alert_rate")
    candidate_multiplier = _positive_finite(candidate_multiplier, "candidate_multiplier")
    if alert_rate >= 1.0 or candidate_multiplier < 1.0:
        raise ValueError("alert_rate must lie in (0, 1) and candidate_multiplier must be >= 1")
    if n == 0:
        return 0, 0
    k = max(1, int(np.ceil(alert_rate * n)))
    # Cap before multiplication only when it could overflow; ordinary arithmetic is frozen.
    c = n if candidate_multiplier >= n else min(
        n, max(k, int(np.ceil(candidate_multiplier * k)))
    )
    return k, c


def _routing_inputs(
    base: np.ndarray, source: np.ndarray, n_hosts: int,
) -> tuple[np.ndarray, np.ndarray]:
    base = _score_vector(base)
    if (isinstance(n_hosts, (bool, np.bool_)) or not isinstance(n_hosts, Integral)
            or n_hosts <= 0):
        raise ValueError("n_hosts must be a positive integer")
    source = np.asarray(source)
    if source.ndim != 1 or len(source) != len(base):
        raise ValueError("source must be a vector matching scores")
    if len(source) and (source.dtype.kind not in "iu"
                        or np.any(source < 0) or np.any(source >= n_hosts)):
        raise ValueError("source must contain host indices in [0, n_hosts)")
    return base, source.astype(np.intp, copy=False)


def _source_evidence(
    base: np.ndarray, source: np.ndarray, n_hosts: int, alert_rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = rankdata(-base, method="average") / (len(base) + 1.0)
    flagged = p <= alert_rate
    degree = np.bincount(source, minlength=n_hosts)
    high = np.bincount(source, weights=flagged.astype(float), minlength=n_hosts)
    neighbors = degree[source] - 1
    neighbor_flags = high[source] - flagged.astype(float)
    return p, neighbors, neighbor_flags


def _enrichment(
    base: np.ndarray, source: np.ndarray, n_hosts: int, alert_rate: float,
) -> np.ndarray:
    p, neighbors, neighbor_flags = _source_evidence(base, source, n_hosts, alert_rate)
    endpoint_p = np.ones(len(base), dtype=float)
    active = neighbors > 0
    endpoint_p[active] = binom.sf(neighbor_flags[active] - 1, neighbors[active], alert_rate)
    endpoint_p = np.clip(endpoint_p, np.finfo(float).tiny, 1.0)
    statistic = -2.0 * np.log(p)
    statistic -= 2.0 * np.log(endpoint_p)
    return statistic


def _strict_scores(order: np.ndarray) -> np.ndarray:
    scores = np.empty(len(order), dtype=float)
    scores[order] = np.arange(len(order), 0, -1, dtype=float)
    return scores


def _confined_scores(
    base: np.ndarray, statistic: np.ndarray, ids: np.ndarray, candidate_count: int,
) -> np.ndarray:
    base_order = stable_order(base, ids)
    candidates = base_order[:candidate_count]
    inner = candidates[np.lexsort((
        ids[candidates], -base[candidates], -statistic[candidates],
    ))]
    return _strict_scores(np.concatenate((inner, base_order[candidate_count:])))


def cc_egr_scores(
    base: np.ndarray, source: np.ndarray, n_hosts: int, alert_rate: float = 0.1,
    candidate_multiplier: float = 2, ids: np.ndarray | None = None,
) -> np.ndarray:
    """Rerank only the base top-c pool; return distinct scores n through 1.

    c = min(n, ceil(candidate_multiplier * max(1, ceil(alert_rate * n)))).
    Inside the pool ties use base score then immutable ID. Pass IDs when rows
    are not in canonical order; the default IDs are row positions.
    """
    base, source = _routing_inputs(base, source, n_hosts)
    ids = _id_vector(ids, len(base))
    _, c = _counts(len(base), alert_rate, candidate_multiplier)
    statistic = _enrichment(base, source, n_hosts, alert_rate)
    return _confined_scores(base, statistic, ids, c)


def unrestricted_scores(
    base: np.ndarray, source: np.ndarray, n_hosts: int, alert_rate: float = 0.1,
) -> np.ndarray:
    """Return the frozen, unconfined source-enrichment statistic (not strict ranks)."""
    base, source = _routing_inputs(base, source, n_hosts)
    _counts(len(base), alert_rate, 1)
    return _enrichment(base, source, n_hosts, alert_rate)


def h3_scores(
    base: np.ndarray, source: np.ndarray, n_hosts: int, ids: np.ndarray | None = None,
) -> np.ndarray:
    """Confined leave-one-out flagged fraction, fixed at rate .1 and multiplier 2."""
    base, source = _routing_inputs(base, source, n_hosts)
    ids = _id_vector(ids, len(base))
    _, c = _counts(len(base), 0.1, 2)
    _, neighbors, neighbor_flags = _source_evidence(base, source, n_hosts, 0.1)
    statistic = neighbor_flags / np.maximum(neighbors, 1)
    return _confined_scores(base, statistic, ids, c)
