import importlib.util
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cc_egr.summarize import (bootstrap, macro_summary, paired_summary, validate_runs, capacity_table,
                             compare_expected, summarize_directory)


def write_manifest(folder):
    outputs = {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
               for p in folder.glob("*.csv")}
    (folder / "PROVENANCE.json").write_text(json.dumps({"outputs": outputs}), encoding="utf-8")


def runs():
    return pd.DataFrame([
        dict(protocol="unsw-main", data_id=unit, epsilon=1, seed=seed, method=method,
             auc=value, ap=value, f1=value)
        for unit, seeds, score in [("a", range(3), .2), ("b", range(1), .8)]
        for seed in seeds for method, value in [("matched_flat", score), ("cc_egr", score + .1)]
    ])


def test_macro_weights_units_not_seed_rows():
    _, summary = macro_summary(runs())
    flat = summary.set_index("method").loc["matched_flat"]
    assert flat.ap_mean == pytest.approx(.5)
    assert flat.ap_std == pytest.approx(np.std([.2, .8], ddof=1))
    assert flat.n_units == 2


def test_paired_effects_and_reproducible_bootstrap():
    a = paired_summary(runs())
    b = paired_summary(runs().sample(frac=1, random_state=9))
    pd.testing.assert_frame_equal(a, b)
    np.testing.assert_allclose(a.delta, .1)
    np.testing.assert_allclose(a.ci_low, .1)
    expected = np.random.default_rng(20260909).integers(0, 3, (10000, 3))
    values = np.array([-.2, .1, .4])
    _, low, high = bootstrap(values, 20260909)
    np.testing.assert_allclose([low, high], np.quantile(values[expected].mean(axis=1), [.025, .975]))
    assert np.isnan(bootstrap([.2], 1)[1])


def test_reject_duplicate_nonfinite_and_unpaired():
    frame = runs()
    with pytest.raises(ValueError, match="Duplicate"):
        validate_runs(pd.concat([frame, frame.iloc[:1]]))
    frame.loc[0, "ap"] = np.inf
    with pytest.raises(ValueError, match="Nonfinite"):
        validate_runs(frame)
    with pytest.raises(ValueError, match="Unpaired"):
        paired_summary(runs().iloc[1:])


def normalizer():
    path = Path(__file__).parents[1] / "scripts/build_reference_results.py"
    spec = importlib.util.spec_from_file_location("reference_builder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_main_uses_corrected_metrics_and_averages_ten_nulls():
    module = normalizer()
    key = dict(data_id="a", family="analysis", raw_shard=2, epsilon=1, seed=0)
    corrected = pd.DataFrame([{**key, "method": method, "historical_auc": .99,
        "historical_ap": .99, "historical_f1": .99, "corrected_auc": .4,
        "corrected_ap": .3, "f1_10": .2, "precision_10": .2, "recall_10": .2,
        "n_test": 100, "target_k_10": 10}
        for method in ["flat_matched_decoder", "budget_local_source_route", "full_source_query_route"]])
    row = {**key, "auc": .4, "ap": .3, "f1": .2, "precision": .2, "recall": .2,
           "attacks_captured": 2, "n": 100, "k": 10, "candidate_count": 20}
    simple = pd.DataFrame([{**row, "method": method} for method in ["budget_local_source_route", "H3_normalized_count"]])
    null = pd.DataFrame([{**row, "shuffle_id": i, "ap": i / 10} for i in range(10)])
    result = module.normalize_main(corrected, simple, null).set_index("method")
    assert set(result.index) == {"matched_flat", "cc_egr", "h3", "unrestricted", "shuffled"}
    assert result.loc["cc_egr", "ap"] == .3
    assert result.loc["shuffled", "ap"] == pytest.approx(.45)
    assert result.loc["shuffled", "shuffle_count"] == 10
    assert "historical_ap" not in result
    with pytest.raises(ValueError, match="ten shuffles"):
        module.normalize_main(corrected, simple, null.iloc[:-1])


def test_capacity_has_six_unique_settings_and_frozen_intervals():
    frame = runs()
    candidates = pd.concat([frame[frame.method == "cc_egr"].assign(alert_rate=.1, candidate_multiplier=m) for m in (1, 2, 3, 4)])
    alerts = pd.concat([frame.assign(alert_rate=r, candidate_multiplier=2) for r in (.05, .1, .2)])
    result = capacity_table(candidates, alerts)
    assert len(result) == 6 and result.is_main.sum() == 1
    assert not result.duplicated(["alert_rate", "candidate_multiplier"]).any()
    frozen = pd.DataFrame([dict(comparison=c, metric=m, resampling="scene", delta=.1, ci_low=-.3, ci_high=.5)
                          for c in result.comparison for m in ("auc", "ap", "f1")])
    result = capacity_table(candidates, alerts, frozen)
    assert result.ap_ci_low.eq(-.3).all()
    assert result.interval_origin.eq("frozen").all()


def test_expected_comparison_rejects_missing_methods():
    _, summary = macro_summary(runs())
    assert compare_expected(summary, summary).matches.all()
    assert not compare_expected(summary.iloc[:1], summary).matches.all()


def test_summary_cli_artifacts_and_reference_comparison(tmp_path):
    source, expected, out = tmp_path / "runs", tmp_path / "expected", tmp_path / "reports"
    source.mkdir()
    expected.mkdir()
    frame = runs()
    frame.to_csv(source / "combined_runs.csv", index=False)
    frame.to_csv(expected / "combined_runs.csv", index=False)
    _, summary = macro_summary(frame)
    summary.to_csv(expected / "expected_summary.csv", index=False)
    write_manifest(expected)
    status = summarize_directory(source, out, expected)
    assert status["frozen_summary_matches"] and status["frozen_per_seed_matches"]
    assert not status["formal_complete"]
    assert str(tmp_path) not in json.dumps(status)
    assert (out / "paired_comparisons.csv").is_file()
    frame.loc[0, "ap"] += .01
    frame.to_csv(source / "combined_runs.csv", index=False)
    assert not summarize_directory(source, out, expected)["frozen_per_seed_matches"]


@pytest.mark.parametrize("artifact", ["combined_runs.csv", "expected_summary.csv"])
def test_reference_hash_tampering_is_rejected_before_output(tmp_path, artifact):
    source, out = tmp_path / "reference", tmp_path / "report"
    source.mkdir()
    frame = runs()
    frame.to_csv(source / "combined_runs.csv", index=False)
    macro_summary(frame)[1].to_csv(source / "expected_summary.csv", index=False)
    write_manifest(source)
    with (source / artifact).open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        summarize_directory(source, out)
    assert not out.exists()


def test_missing_reference_manifest_is_rejected(tmp_path):
    runs().to_csv(tmp_path / "combined_runs.csv", index=False)
    macro_summary(runs())[1].to_csv(tmp_path / "expected_summary.csv", index=False)
    with pytest.raises(ValueError, match="Missing reference"):
        summarize_directory(tmp_path, tmp_path / "out")


def test_partial_smoke_compares_only_actual_cells(tmp_path):
    source, expected, out = tmp_path / "runs", tmp_path / "reference", tmp_path / "reports"
    source.mkdir()
    expected.mkdir()
    frame = runs()
    frame.to_csv(expected / "combined_runs.csv", index=False)
    macro_summary(frame)[1].to_csv(expected / "expected_summary.csv", index=False)
    write_manifest(expected)
    actual = frame[(frame.data_id == "a") & (frame.seed == 0)]
    actual.to_csv(source / "combined_runs.csv", index=False)
    status = summarize_directory(source, out, expected)
    assert not status["formal_complete"]
    assert status["frozen_per_seed_matches"] and status["frozen_summary_matches"]
    assert status["comparison_scope"] == "actual_cells"
    comparison = pd.read_csv(out / "per_seed_comparison.csv")
    assert comparison.missing_rows.eq(0).all() and comparison.compared_rows.eq(2).all()
    actual.assign(data_id="not_in_reference").to_csv(source / "combined_runs.csv", index=False)
    assert not summarize_directory(source, out, expected)["frozen_per_seed_matches"]


def test_reads_completed_runner_sensitivity_and_checks_hash(tmp_path):
    source, out = tmp_path / "runs", tmp_path / "reports"
    job = source / "jobs" / "a__eps1__seed00"
    job.mkdir(parents=True)
    frame = runs().query("data_id == 'a' and seed == 0")
    frame.to_csv(source / "combined_runs.csv", index=False)
    settings = [("candidate", .1, m) for m in (1, 2, 3, 4)]
    settings += [("alert", r, 2) for r in (.05, .1, .2)]
    sensitivity = pd.concat([frame.assign(sweep=sweep, alert_rate=rate, multiplier=mult)
                             for sweep, rate, mult in settings])
    path = job / "sensitivity.csv"
    sensitivity.to_csv(path, index=False)
    record = {"identity": {"job": "a"}, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (job / "sensitivity.complete.json").write_text(json.dumps(record), encoding="utf-8")
    (job / "complete.json").write_text(json.dumps({"identity": record["identity"]}), encoding="utf-8")
    status = summarize_directory(source, out)
    assert not status["formal_complete"]
    assert len(pd.read_csv(out / "candidate_sweep.csv")) == 4
    assert len(pd.read_csv(out / "alert_sweep.csv")) == 6
    assert len(pd.read_csv(out / "capacity_table.csv")) == 6
    with path.open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="Sensitivity artifact hash mismatch"):
        summarize_directory(source, out)


def test_reference_artifacts_match_frozen_summaries():
    root = Path(__file__).parents[1] / "reference_results"
    if not (root / "combined_runs.csv").is_file():
        pytest.skip("Reference artifacts not built")
    frame = pd.read_csv(root / "combined_runs.csv")
    assert len(frame) == 24400
    _, summary = macro_summary(frame)
    assert compare_expected(summary, pd.read_csv(root / "expected_summary.csv")).matches.all()
    provenance = json.loads((root / "PROVENANCE.json").read_text(encoding="utf-8"))
    assert all(p["source"].startswith("research/") and len(p["sha256"]) == 64 for p in provenance["sources"])
    assert set(frame.method) == {"matched_flat", "cc_egr", "h3", "unrestricted", "shuffled"}
