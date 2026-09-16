"""Exact top-k metrics under one strict, immutable-ID tie policy."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .ranking import _counts, _score_vector, _strict_scores, stable_order


def evaluate(
    labels: np.ndarray, scores: np.ndarray, ids: np.ndarray, alert_rate: float = 0.1,
    base: np.ndarray | None = None, candidate_multiplier: float = 2,
) -> dict[str, float | int]:
    """Evaluate both-class binary labels, using strict ranks for AUC and AP.

    With base=None, movement is measured against scores (zero changes).
    topk_members_changed counts entrants, not the symmetric difference.
    """
    scores = _score_vector(scores)
    order = stable_order(scores, ids)
    labels = np.asarray(labels)
    if (labels.ndim != 1 or len(labels) != len(scores)
            or not np.isin(labels, (0, 1)).all()):
        raise ValueError("labels must be a binary vector matching scores")
    if len(np.unique(labels)) != 2:
        raise ValueError("metrics require both label classes")
    base = scores if base is None else _score_vector(base)
    if len(base) != len(scores):
        raise ValueError("base must match scores")
    base_order = stable_order(base, ids)
    k, c = _counts(len(scores), alert_rate, candidate_multiplier)
    tp = int(labels[order[:k]].sum())
    positives = int(labels.sum())
    ranked = _strict_scores(order)
    return {
        "auc": float(roc_auc_score(labels, ranked)),
        "ap": float(average_precision_score(labels, ranked)),
        "precision": tp / k,
        "recall": tp / positives,
        "f1": 2 * tp / (k + positives),
        "attacks_captured": tp,
        "n": len(labels),
        "k": k,
        "candidate_count": c,
        "positions_changed": int(np.sum(order != base_order)),
        "topk_members_changed": len(set(order[:k]) - set(base_order[:k])),
    }
