"""Core invariants and frozen arithmetic, without external data or code imports."""

from dataclasses import dataclass, fields, replace
from inspect import signature
from math import log, sqrt

import numpy as np
import pytest
from scipy.stats import binom, rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from cc_egr import (
    DetectorConfig,
    Release,
    cc_egr_scores,
    evaluate,
    h3_scores,
    host_report,
    make_release,
    predict,
    raw_report_sum,
    rho_from_epsilon_delta,
    row_clip,
    sigma_from_rho,
    stable_order,
    unrestricted_scores,
)


@dataclass
class Window:
    n_hosts: int
    src: np.ndarray
    dst: np.ndarray
    features: np.ndarray
    labels: np.ndarray

    def subset(self, indices):
        return Window(self.n_hosts, self.src[indices], self.dst[indices],
                      self.features[indices], self.labels[indices])


@pytest.fixture
def window():
    return Window(
        4, np.array([0, 0, 1, 2]), np.array([1, 2, 0, 0]),
        np.array([[2., 0.], [0., 2.], [1., 1.], [-1., 1.]]),
        np.array([0, 1, 1, 0]),
    )


def random_window(seed=17, d=32):
    rng = np.random.default_rng(seed)
    return Window(9, rng.integers(0, 8, 71), rng.integers(0, 8, 71),
                  rng.normal(size=(71, d)), rng.integers(0, 2, 71))


def reference_statistic(base, source, n_hosts, rate):
    """The frozen average-rank, leave-one-out binomial calculation."""
    p = rankdata(-base, method="average") / (len(base) + 1.0)
    flagged = p <= rate
    degree = np.bincount(source, minlength=n_hosts)
    counts = np.bincount(source, weights=flagged.astype(float), minlength=n_hosts)
    neighbors = degree[source] - 1
    flags = counts[source] - flagged.astype(float)
    endpoint_p = np.ones(len(base), dtype=float)
    active = neighbors > 0
    endpoint_p[active] = binom.sf(flags[active] - 1, neighbors[active], rate)
    endpoint_p = np.clip(endpoint_p, np.finfo(float).tiny, 1.0)
    statistic = -2.0 * np.log(p)
    statistic -= 2.0 * np.log(endpoint_p)
    return statistic, flags / np.maximum(neighbors, 1)


def reference_confined(base, statistic, rate=.1, multiplier=2, ids=None):
    n = len(base)
    ids = np.arange(n) if ids is None else ids
    k = max(1, int(np.ceil(rate * n)))
    c = min(n, max(k, int(np.ceil(multiplier * k))))
    order = np.lexsort((ids, -base))
    candidates = order[:c]
    inner = candidates[np.lexsort((ids[candidates], -base[candidates], -statistic[candidates]))]
    final = np.concatenate((inner, order[c:]))
    scores = np.empty(n, dtype=float)
    scores[final] = np.arange(n, 0, -1, dtype=float)
    return scores


def test_public_fields_and_label_free_scoring():
    assert [f.name for f in fields(DetectorConfig)] == [
        "epsilon", "delta", "feature_clip", "report_clip",
    ]
    assert [f.name for f in fields(Release)] == ["config", "prototypes", "sigma", "rho"]
    assert DetectorConfig() == DetectorConfig(4., 1e-6, 3., 4.)
    assert list(signature(predict).parameters) == ["features", "release"]
    for function in (cc_egr_scores, h3_scores, unrestricted_scores):
        assert "labels" not in signature(function).parameters


@pytest.mark.parametrize("epsilon,delta", [(1., 1e-6), (4., 1e-6), (8., 1e-9)])
def test_calibration_frozen_arithmetic(epsilon, delta):
    expected = (sqrt(log(1.0 / delta) + epsilon) - sqrt(log(1.0 / delta))) ** 2
    assert rho_from_epsilon_delta(epsilon, delta) == expected
    assert sigma_from_rho(4., expected) == 4. / sqrt(2. * expected)


def test_row_clipping_sanitizes_and_does_not_mutate():
    x = np.array([[3., 4.], [0., 0.], [np.nan, np.inf], [-np.inf, 0.]])
    original = x.copy()
    clipped = row_clip(x, 2.)
    np.testing.assert_allclose(clipped, [[1.2, 1.6], [0., 0.], [0., 2.], [-2., 0.]],
                               atol=5e-16, rtol=0.)
    np.testing.assert_array_equal(x, original)
    assert np.all(np.linalg.norm(clipped, axis=1) <= 2.)
    assert row_clip(np.empty((0, 32)), 3.).shape == (0, 32)


def test_role_class_layout_and_degree_normalization(window):
    report = host_report(window, 0, DetectorConfig())
    expected = np.array([1., 0., .5, 0., 1., .5, -.5, .5, .5, .5, .5, .5])
    np.testing.assert_array_equal(report, expected)
    np.testing.assert_array_equal(host_report(window, 3, DetectorConfig()), np.zeros(12))
    raw = raw_report_sum(window, DetectorConfig())
    expected_sum = np.zeros(12)
    for host in range(window.n_hosts):
        expected_sum += host_report(window, host, DetectorConfig())
    np.testing.assert_array_equal(raw, expected_sum)


def test_joint_clipping_not_separate_role_clipping(window):
    unbounded = host_report(window, 0, DetectorConfig())
    config = DetectorConfig(report_clip=.25)
    actual = host_report(window, 0, config)
    np.testing.assert_array_equal(actual, unbounded * (.25 / float(np.linalg.norm(unbounded))))
    assert np.linalg.norm(actual) == pytest.approx(.25)
    assert np.linalg.norm(actual[:6]) < .25
    assert np.linalg.norm(actual[6:]) < .25


@pytest.mark.parametrize("clip", [.1, 1., 4.])
def test_host_add_remove_sensitivity(clip):
    window = random_window()
    config = DetectorConfig(report_clip=clip)
    total = raw_report_sum(window, config)
    for host in range(window.n_hosts):
        contribution = host_report(window, host, config)
        assert np.linalg.norm(contribution) <= clip + 1e-14
        removed = raw_report_sum(window, config, excluded_hosts={host})
        np.testing.assert_allclose(total - removed, contribution, atol=1e-14, rtol=1e-13)
        assert np.linalg.norm(total - removed) <= clip + 1e-14
    np.testing.assert_array_equal(
        raw_report_sum(window, config, set(range(window.n_hosts))), np.zeros(132),
    )


def test_exclusion_does_not_delete_other_hosts_incident_rows(window):
    config = DetectorConfig()
    excluded = raw_report_sum(window, config, excluded_hosts={0})
    others = host_report(window, 1, config) + host_report(window, 2, config)
    np.testing.assert_array_equal(excluded, others)
    keep = (window.src != 0) & (window.dst != 0)
    deleted_rows = raw_report_sum(window.subset(keep), config)
    assert not np.array_equal(deleted_rows, excluded)


def test_self_loop_contributes_to_both_roles():
    window = Window(1, np.array([0]), np.array([0]), np.array([[1., 2.]]), np.array([1]))
    report = host_report(window, 0, DetectorConfig(report_clip=100.))
    np.testing.assert_array_equal(report[:6], report[6:])
    np.testing.assert_array_equal(report[:6], [0., 0., 0., 1., 2., 1.])


@pytest.mark.parametrize("excluded", [None, set(), {0, 4}, set(range(9))])
@pytest.mark.parametrize("seed", [0, 13, 987])
def test_release_single_draw_and_deterministic_seed(excluded, seed):
    window = random_window()
    config = DetectorConfig(report_clip=.75)
    original = window.features.copy()
    release = make_release(window, config, seed=seed, excluded_hosts=excluded)
    rho = rho_from_epsilon_delta(config.epsilon, config.delta)
    sigma = sigma_from_rho(config.report_clip, rho)
    expected = raw_report_sum(window, config, excluded)
    expected += np.random.default_rng(seed).normal(0., sigma, size=expected.shape)
    assert release.prototypes.shape == (132,)
    assert release.rho == rho and release.sigma == sigma
    np.testing.assert_array_equal(release.prototypes, expected)
    np.testing.assert_array_equal(release.prototypes, make_release(window, config, seed, excluded).prototypes)
    assert not np.array_equal(release.prototypes, make_release(window, config, seed + 1, excluded).prototypes)
    np.testing.assert_array_equal(window.features, original)


def test_empty_and_subset_release(window):
    config = DetectorConfig()
    empty = window.subset(np.array([], dtype=int))
    np.testing.assert_array_equal(raw_report_sum(empty, config), np.zeros(12))
    release = make_release(empty, config, seed=1)
    assert predict(empty.features, release).shape == (0,)
    subset = window.subset(np.array([0, 2]))
    assert make_release(subset, config, seed=2).prototypes.shape == (12,)
    assert make_release(window, config).prototypes.shape == (12,)


def reference_decoder(features, release):
    x = row_clip(features, release.config.feature_clip)
    blocks = release.prototypes.reshape(2, 2, x.shape[1] + 1)
    terms, weights = [], []
    for block in blocks:
        counts = np.maximum(block[..., -1], 0.)
        shrink = counts / (counts + release.sigma + 1e-12)
        means = block[..., :-1] * (shrink / np.maximum(counts, 1.))[..., None]
        margin = 2 * np.sum(x * (means[..., 1, :] - means[..., 0, :]), axis=-1)
        margin += np.sum(means[..., 0, :] ** 2 - means[..., 1, :] ** 2, axis=-1)
        terms.append(np.log1p(counts[..., 1]) - np.log1p(counts[..., 0]) + .5 * margin)
        support = np.min(counts, axis=-1)
        weight = (support / (support + release.sigma + 1e-12)) ** 2
        weights.append(np.broadcast_to(weight, terms[-1].shape))
    terms, weights = np.stack(terms), np.stack(weights)
    denom = weights.sum(axis=0)
    return np.where(denom > 1e-12, (terms * weights).sum(axis=0) / np.maximum(denom, 1e-12),
                    terms.mean(axis=0))


@pytest.mark.parametrize("seed", [3, 7, 89])
def test_decoder_exact_arithmetic_and_no_mutation(seed):
    window = random_window(seed)
    release = make_release(window, DetectorConfig(), seed=seed)
    original = release.prototypes.copy()
    actual = predict(window.features, release)
    np.testing.assert_array_equal(actual, reference_decoder(window.features, release))
    np.testing.assert_array_equal(release.prototypes, original)
    assert actual.shape == (len(window.labels),)
    assert np.isfinite(actual).all()


@pytest.mark.parametrize("counts", [
    [[20., 10.], [5., 20.]],
    [[-2., 10.], [5., 20.]],
    [[-2., 10.], [5., -1.]],
    [[-2., -10.], [-5., -1.]],
    [[1e-10, 10.], [5., 1e-10]],
])
def test_decoder_role_reliability_and_fallback(counts):
    blocks = np.zeros((2, 2, 3))
    blocks[..., -1] = counts
    release = Release(DetectorConfig(), blocks.reshape(-1), sigma=2., rho=.5)
    x = np.zeros((5, 2))
    positive = np.maximum(counts, 0.)
    role_scores = np.log1p(positive[:, 1]) - np.log1p(positive[:, 0])
    support = positive.min(axis=1)
    weights = (support / (support + 2. + 1e-12)) ** 2
    expected = (np.average(role_scores, weights=weights) if weights.sum() > 1e-12
                else role_scores.mean())
    np.testing.assert_allclose(predict(x, release), expected, atol=1e-15)
    np.testing.assert_array_equal(predict(x, release), reference_decoder(x, release))


def test_release_layout_is_defensively_copied():
    values = np.zeros(132)
    release = Release(DetectorConfig(), values, 1., .5)
    values[:] = 9.
    np.testing.assert_array_equal(release.prototypes, np.zeros(132))


def test_stable_ties_use_immutable_ids():
    np.testing.assert_array_equal(stable_order([1, 2, 2, 1], [80, 30, 20, 10]), [2, 1, 3, 0])
    ids = np.array([2**63 + 2, 2**63 + 1], dtype=np.uint64)
    np.testing.assert_array_equal(stable_order([0., 0.], ids), [1, 0])


@pytest.mark.parametrize("n", [0, 1, 7, 100])
def test_ties_singletons_and_empty_scoring(n):
    base = np.ones(n)
    source = np.arange(n)
    ids = np.arange(n)
    expected = np.arange(n, 0, -1, dtype=float)
    np.testing.assert_array_equal(cc_egr_scores(base, source, max(1, n)), expected)
    np.testing.assert_array_equal(h3_scores(base, source, max(1, n)), expected)
    scores = unrestricted_scores(base, source, max(1, n))
    np.testing.assert_array_equal(stable_order(scores, ids), ids)
    if n:
        np.testing.assert_array_equal(scores, np.full(n, -2. * np.log(.5)))


def test_singleton_endpoints_preserve_base_order():
    base = np.array([.1, .8, -.2, .4])
    source = np.arange(4)
    np.testing.assert_array_equal(stable_order(unrestricted_scores(base, source, 4), source),
                                  stable_order(base, source))


def test_leave_one_out_evidence_and_average_ranks():
    base = np.array([3., 2., 1., 0.])
    source = np.array([0, 0, 1, 0])
    p = np.array([.2, .4, .6, .8])
    endpoint_p = np.array([binom.sf(0, 2, .4), binom.sf(0, 2, .4), 1., binom.sf(1, 2, .4)])
    expected = -2. * np.log(p)
    expected -= 2. * np.log(endpoint_p)
    np.testing.assert_array_equal(unrestricted_scores(base, source, 2, .4), expected)
    tied = np.array([3., 3., 1., 0.])
    expected, _ = reference_statistic(tied, source, 2, .4)
    np.testing.assert_array_equal(unrestricted_scores(tied, source, 2, .4), expected)


def test_binomial_survival_underflow_is_clipped_to_tiny():
    n = 10000
    base = np.arange(n, dtype=float)
    source = np.arange(n)
    source[-1000:] = 0
    scores = unrestricted_scores(base, source, n)
    assert binom.sf(998, 1000, .1) == 0.
    assert np.isfinite(scores).all()
    expected = -2. * np.log(1. / (n + 1.))
    expected -= 2. * np.log(np.finfo(float).tiny)
    assert scores[-1] == expected


@pytest.mark.parametrize("seed", [0, 1, 2, 8])
@pytest.mark.parametrize("rate,multiplier", [(.1, 2), (.2, 1), (.37, 2.5), (.9, 3)])
def test_canonical_rows_exactly_match_frozen_ranking(seed, rate, multiplier):
    rng = np.random.default_rng(seed)
    base = rng.integers(-5, 10, size=103).astype(float)
    source = rng.integers(0, 13, size=len(base))
    statistic, _ = reference_statistic(base, source, 13, rate)
    expected = reference_confined(base, statistic, rate, multiplier)
    np.testing.assert_array_equal(unrestricted_scores(base, source, 13, rate), statistic)
    for ids in (None, np.arange(len(base)), 7 + 3 * np.arange(len(base))):
        np.testing.assert_array_equal(cc_egr_scores(base, source, 13, rate, multiplier, ids), expected)
    _, h3 = reference_statistic(base, source, 13, .1)
    np.testing.assert_array_equal(h3_scores(base, source, 13), reference_confined(base, h3))


@pytest.mark.parametrize("scorer", [cc_egr_scores, h3_scores])
def test_noncanonical_rows_use_base_then_id_ties_and_are_equivariant(scorer):
    rng = np.random.default_rng(2)
    base = rng.integers(0, 3, size=70).astype(float)
    source = rng.integers(0, 8, size=70)
    ids = rng.permutation(70) * 100 + 3
    original = scorer(base, source, 8, ids=ids)
    permutation = rng.permutation(70)
    shuffled = scorer(base[permutation], source[permutation], 8, ids=ids[permutation])
    np.testing.assert_array_equal(shuffled, original[permutation])
    graph, h3 = reference_statistic(base, source, 8, .1)
    statistic = graph if scorer is cc_egr_scores else h3
    np.testing.assert_array_equal(original, reference_confined(base, statistic, ids=ids))
    # Unique sources make H3 identical; secondary base order must still prevail.
    np.testing.assert_array_equal(
        stable_order(h3_scores(base, np.arange(70), 70, ids=ids), ids), stable_order(base, ids),
    )


@pytest.mark.parametrize("rate,multiplier", [(.1, 2), (.05, 1), (.27, 2.5), (.8, 5)])
def test_confinement_exact_topk_and_auc_bound(rate, multiplier):
    rng = np.random.default_rng(12)
    for n in (3, 20, 101):
        base = rng.integers(0, 10, size=n).astype(float)
        source = rng.integers(0, 4, size=n)
        labels = rng.integers(0, 2, size=n)
        labels[:2] = [0, 1]
        ids = rng.permutation(n)
        routed = cc_egr_scores(base, source, 4, rate, multiplier, ids)
        before, after = stable_order(base, ids), stable_order(routed, ids)
        result = evaluate(labels, routed, ids, rate, base, multiplier)
        baseline = evaluate(labels, base, ids, rate, base, multiplier)
        k, c = result["k"], result["candidate_count"]
        assert k == max(1, int(np.ceil(rate * n)))
        assert c == min(n, max(k, int(np.ceil(multiplier * k))))
        assert len(after[:k]) == k and len(np.unique(routed)) == n
        assert set(before[:c]) == set(after[:c])
        np.testing.assert_array_equal(before[c:], after[c:])
        assert result["positions_changed"] <= c
        assert result["topk_members_changed"] <= min(k, c - k)
        assert result["attacks_captured"] == int(labels[after[:k]].sum())
        pc = int(labels[before[:c]].sum())
        nc = c - pc
        positives = int(labels.sum())
        bound = pc * nc / (positives * (n - positives))
        assert abs(result["auc"] - baseline["auc"]) <= bound + 1e-15


def test_metrics_strict_rank_ties_and_exact_budget():
    result = evaluate([0, 1, 1, 0], [0., 0., 0., 0.], [40, 10, 30, 20], alert_rate=.5)
    assert set(result) == {
        "auc", "ap", "precision", "recall", "f1", "attacks_captured", "n", "k",
        "candidate_count", "positions_changed", "topk_members_changed",
    }
    assert result["auc"] == .75
    assert result["ap"] == pytest.approx(5 / 6)
    assert result["precision"] == result["recall"] == result["f1"] == .5
    assert result["attacks_captured"] == 1
    assert result["k"] == 2 and result["candidate_count"] == 4
    assert result["positions_changed"] == result["topk_members_changed"] == 0


def test_metrics_movement_counts_entrants_not_symmetric_difference():
    result = evaluate([1, 0, 1, 0, 1], [5, 3, 4, 2, 1], np.arange(5), .4,
                      base=[5, 4, 3, 2, 1])
    assert result["positions_changed"] == 2
    assert result["topk_members_changed"] == 1
    assert result["attacks_captured"] == 2


def test_metrics_matches_frozen_sklearn_and_row_permutations():
    rng = np.random.default_rng(31)
    y = rng.integers(0, 2, 99)
    base, scores = rng.integers(0, 4, (2, 99)).astype(float)
    ids = rng.permutation(99)
    order = np.lexsort((ids, -scores))
    ranks = np.empty(99)
    ranks[order] = np.arange(99, 0, -1)
    result = evaluate(y, scores, ids, base=base)
    assert result["auc"] == float(roc_auc_score(y, ranks))
    assert result["ap"] == float(average_precision_score(y, ranks))
    perm = rng.permutation(99)
    assert evaluate(y[perm], scores[perm], ids[perm], base=base[perm]) == result


@pytest.mark.parametrize("kwargs", [
    {"epsilon": 0}, {"epsilon": -1}, {"epsilon": np.nan}, {"epsilon": np.inf},
    {"epsilon": True}, {"delta": 0}, {"delta": 1}, {"delta": np.nan},
    {"delta": np.inf}, {"feature_clip": 0}, {"feature_clip": np.nan},
    {"feature_clip": np.inf}, {"report_clip": -1}, {"report_clip": np.inf},
])
def test_invalid_detector_parameters(kwargs):
    with pytest.raises(ValueError):
        DetectorConfig(**kwargs)


@pytest.mark.parametrize("value", [0., -1., np.nan, np.inf, -np.inf, True, "1"])
def test_invalid_privacy_parameters(value):
    for call in (lambda: row_clip([[1., 2.]], value),
                 lambda: sigma_from_rho(value, 1.),
                 lambda: sigma_from_rho(1., value),
                 lambda: rho_from_epsilon_delta(value, 1e-6),
                 lambda: rho_from_epsilon_delta(1., value)):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("features", [[1., 2.], 1., np.zeros((2, 1, 1)), np.empty((2, 0))])
def test_invalid_feature_shapes(features):
    with pytest.raises(ValueError):
        row_clip(features, 3.)


@pytest.mark.parametrize("kwargs", [
    {"n_hosts": 0}, {"n_hosts": 4.5}, {"n_hosts": True},
    {"src": np.array([-1, 0, 1, 2])}, {"src": np.array([4, 0, 1, 2])},
    {"src": np.array([.5, 0, 1, 2])}, {"dst": np.array([[1, 2, 0, 0]])},
    {"dst": np.array([1, 2])}, {"labels": np.array([0, 1, 2, 0])},
    {"labels": np.array([0, 1, np.nan, 0])}, {"labels": np.array([[0, 1, 1, 0]])},
    {"labels": np.array([0, 1])}, {"features": np.zeros((3, 2))},
])
def test_invalid_windows(window, kwargs):
    with pytest.raises(ValueError):
        raw_report_sum(replace(window, **kwargs), DetectorConfig())


@pytest.mark.parametrize("host", [-1, 4, .5, True])
def test_invalid_host_selection(window, host):
    with pytest.raises(ValueError):
        host_report(window, host, DetectorConfig())
    with pytest.raises(ValueError):
        raw_report_sum(window, DetectorConfig(), {host})


@pytest.mark.parametrize("seed", [-1, .2, True, "4"])
def test_invalid_seed(window, seed):
    with pytest.raises(ValueError):
        make_release(window, DetectorConfig(), seed)


@pytest.mark.parametrize("kwargs", [
    {"prototypes": np.zeros((4, 33))}, {"prototypes": np.zeros(131)},
    {"prototypes": np.zeros(4)}, {"prototypes": np.full(132, np.nan)},
    {"sigma": 0}, {"sigma": np.inf}, {"rho": -1}, {"rho": np.nan},
])
def test_invalid_release(kwargs):
    values = dict(config=DetectorConfig(), prototypes=np.zeros(132), sigma=1., rho=.5)
    values.update(kwargs)
    with pytest.raises(ValueError):
        Release(**values)


def test_decoder_rejects_dimension_mismatch():
    release = make_release(random_window(), DetectorConfig(), seed=2)
    with pytest.raises(ValueError):
        predict(np.zeros((5, 31)), release)


@pytest.mark.parametrize("scores,ids", [
    ([np.nan], [0]), ([np.inf], [0]), ([[1., 2.]], [0, 1]),
    ([1., 2.], [0]), ([1., 2.], [0, 0]), ([1., 2.], [.1, .2]),
    ([1., 2.], [[0, 1]]), ([1., 2.], ["a", "b"]),
])
def test_invalid_order_inputs(scores, ids):
    with pytest.raises(ValueError):
        stable_order(scores, ids)


@pytest.mark.parametrize("base,source,n_hosts", [
    ([1., 2.], [0], 2), ([1., 2.], [[0, 1]], 2),
    ([1., 2.], [-1, 0], 2), ([1., 2.], [0, 2], 2),
    ([1., 2.], [0., .5], 2), ([1., 2.], [True, False], 2),
    ([1., 2.], [0, 1], 0), ([1., 2.], [0, 1], 2.5),
    ([np.nan], [0], 2), ([[1., 2.]], [0, 1], 2),
])
def test_invalid_ranking_inputs(base, source, n_hosts):
    for function in (cc_egr_scores, unrestricted_scores, h3_scores):
        with pytest.raises(ValueError):
            function(base, source, n_hosts)


@pytest.mark.parametrize("rate", [0., 1., -1., np.nan, np.inf, True])
def test_invalid_alert_rates(rate):
    with pytest.raises(ValueError):
        cc_egr_scores([1, 2], [0, 1], 2, alert_rate=rate)
    with pytest.raises(ValueError):
        unrestricted_scores([], [], 1, alert_rate=rate)
    with pytest.raises(ValueError):
        evaluate([0, 1], [1, 2], [0, 1], alert_rate=rate)


@pytest.mark.parametrize("multiplier", [.5, 0., -1., np.nan, np.inf, True])
def test_invalid_candidate_multipliers(multiplier):
    with pytest.raises(ValueError):
        cc_egr_scores([], [], 1, candidate_multiplier=multiplier)
    with pytest.raises(ValueError):
        evaluate([0, 1], [1, 2], [0, 1], candidate_multiplier=multiplier)


@pytest.mark.parametrize("y", [[], [0], [1], [0, 0], [1, 1], [0, 2], [0, np.nan], [[0, 1]]])
def test_metrics_rejects_single_class_and_invalid_labels(y):
    with pytest.raises(ValueError):
        evaluate(y, np.zeros(len(y)), np.arange(len(y)))


def test_metrics_rejects_mismatched_labels_and_base():
    with pytest.raises(ValueError):
        evaluate([0, 1], [1], [0])
    with pytest.raises(ValueError):
        evaluate([0, 1], [1, 2], [0, 1], base=[1])


def test_huge_finite_multiplier_caps_to_batch_size():
    base = np.arange(8, dtype=float)
    source = np.arange(8)
    np.testing.assert_array_equal(cc_egr_scores(base, source, 8, candidate_multiplier=1e308),
                                  cc_egr_scores(base, source, 8, candidate_multiplier=8))
