"""Small synthetic example; not evidence of benchmark performance."""
from __future__ import annotations

import numpy as np

from .data import DirectedSecurityWindow
from .detector import DetectorConfig, make_release, predict
from .metrics import evaluate
from .ranking import cc_egr_scores, h3_scores, unrestricted_scores


def main():
    rng = np.random.default_rng(2718)
    n, dim, hosts = 400, 32, 20
    labels = (np.arange(n) % 10 == 0).astype(int)
    features = rng.normal(0, .2, (n, dim))
    features[:, 0] += labels * .6
    source = np.arange(n) % hosts
    destination = rng.integers(hosts, size=n)
    window = DirectedSecurityWindow(hosts, source, destination, features, labels, 256, 256)
    train, test = np.arange(240), np.arange(320, n)
    release = make_release(window.subset(train), DetectorConfig(epsilon=4), seed=1211)
    base = predict(features[test], release)
    scores = {
        "matched_flat": base,
        "cc_egr": cc_egr_scores(base, source[test], hosts, ids=test),
        "h3": h3_scores(base, source[test], hosts, ids=test),
        "unrestricted": unrestricted_scores(base, source[test], hosts),
    }
    print("Synthetic workflow check. Values are not paper results.")
    print(f"Released scalars: {release.prototypes.size}")
    print(f"{'Method':<16} {'AUC':>8} {'AP':>8} {'F1@10%':>8} {'Selected':>9}")
    for name, score in scores.items():
        row = evaluate(labels[test], score, test, base=base)
        print(f"{name:<16} {row['auc']:8.4f} {row['ap']:8.4f} {row['f1']:8.4f} {row['k']:9d}")


if __name__ == "__main__":
    main()
