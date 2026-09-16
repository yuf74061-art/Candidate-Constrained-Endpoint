"""Normalize only approved frozen CSV measurements into public reference artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cc_egr.summarize import METHODS, METRICS, coverage, macro_summary, compare_expected, validate_runs

METHOD_MAP = {
    "flat_matched_decoder": "matched_flat", "budget_local_source_route": "cc_egr",
    "H3_normalized_count": "h3", "full_source_query_route": "unrestricted",
    "shuffled_10_mean": "shuffled",
}
R = "research/"
CORRECTION = R + "cc_egr_measurement_correction_20260908/results_verified/"
COMPLETION = R + "cc_egr_final_experiment_completion_20260908/results/"
TEMPORAL = R + "cc_egr_temporal_validation_20260911/results/"
FIGURES = R + "cc_egr_figures_final_20260913/data/"
SOURCES = {
    "corrected": CORRECTION + "EXACT_TOPK_CORRECTED_RESULTS.csv",
    "simple": COMPLETION + "simple_heuristic_baselines.csv",
    "null": COMPLETION + "multi_shuffle_endpoint_null.csv",
    "candidate": COMPLETION + "candidate_ratio_sensitivity.csv",
    "alert": COMPLETION + "alert_budget_sensitivity.csv",
    "sweep_intervals": COMPLETION + "PAIRED_COMPARISONS.csv",
    "temporal": TEMPORAL + "combined_runs.csv",
    "ctu": FIGURES + "ctu13/combined_runs.csv",
    "figure_a": FIGURES + "original/confinement_deltas.csv",
    "figure_b": FIGURES + "temporal/temporal_epsilon_intervals.csv",
    "expected_main": FIGURES + "original/main_results.csv",
    "expected_temporal": TEMPORAL + "summary.csv",
    "expected_ctu": FIGURES + "ctu13/summary.csv",
    "eligibility_temporal": TEMPORAL + "SCENE_ELIGIBILITY.csv",
    "eligibility_ctu": FIGURES + "ctu13/SCENE_ELIGIBILITY.csv",
}
KEY = ["data_id", "epsilon", "seed"]
RUN_COLUMNS = ["protocol", "data_id", "family", "raw_shard", "epsilon", "seed", "method",
               *METRICS, "n", "k", "candidate_count", "alert_rate", "candidate_multiplier", "shuffle_count"]


def canonical(frame: pd.DataFrame, protocol: str) -> pd.DataFrame:
    frame = frame.copy()
    if not set(frame.method) <= set(METHOD_MAP):
        raise ValueError("Unexpected source method")
    frame["method"] = frame.method.map(METHOD_MAP)
    frame["protocol"] = protocol
    if "alert_rate" not in frame:
        frame["alert_rate"] = .1
    if "candidate_multiplier" not in frame:
        frame["candidate_multiplier"] = 2
    frame["shuffle_count"] = np.where(frame.method == "shuffled", 10, 0)
    return frame[RUN_COLUMNS].copy()


def normalize_main(corrected: pd.DataFrame, simple: pd.DataFrame, null: pd.DataFrame) -> pd.DataFrame:
    selected = corrected[corrected.method.isin(["flat_matched_decoder", "budget_local_source_route",
                                              "full_source_query_route"])].copy()
    selected = selected.rename(columns={"corrected_auc": "auc", "corrected_ap": "ap", "f1_10": "f1",
                                        "precision_10": "precision", "recall_10": "recall",
                                        "n_test": "n", "target_k_10": "k"})
    selected["attacks_captured"] = selected.precision * selected.k
    selected["candidate_count"] = np.minimum(selected.n, 2 * selected.k)
    # The manuscript uses corrected scores, not the similarly named historical columns.
    joined = selected[selected.method == "budget_local_source_route"].merge(
        simple[simple.method == "budget_local_source_route"], on=KEY, suffixes=("_a", "_b"), validate="one_to_one")
    if len(joined) != (selected.method == "budget_local_source_route").sum():
        raise ValueError("Missing corrected-main reproduction rows")
    for metric in ("auc", "ap", "f1"):
        np.testing.assert_allclose(joined[metric + "_a"], joined[metric + "_b"], atol=1e-10, rtol=0)
    if null.duplicated([*KEY, "shuffle_id"]).any():
        raise ValueError("Duplicate shuffle rows")
    groups = null.groupby(KEY, sort=True)
    if not groups.shuffle_id.apply(lambda x: set(x) == set(range(10))).all():
        raise ValueError("Each release requires exactly ten shuffles")
    metadata = ["family", "raw_shard", "n", "k", "candidate_count"]
    if not groups[metadata].nunique(dropna=False).eq(1).all().all():
        raise ValueError("Shuffle metadata differs within a release")
    averaged = groups[list(METRICS)].mean().join(groups[metadata].first()).reset_index()
    averaged["method"] = "shuffled_10_mean"
    cols = [*KEY, "family", "raw_shard", "method", *METRICS, "n", "k", "candidate_count"]
    h3 = simple[simple.method == "H3_normalized_count"]
    assembled = pd.concat([selected[cols], h3[cols], averaged[cols]], ignore_index=True)
    return canonical(assembled, "unsw-main")


def frozen_figure_intervals(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    a = a[["method", "metric", "delta", "ci_low", "ci_high"]].copy()
    a["method"] = a.method.map(METHOD_MAP)
    a["protocol"], a["panel"], a["control"] = "unsw-main", "a", "matched_flat"
    a["epsilon"], a["bootstrap_seed"] = np.nan, 20260909
    b = b[["epsilon", "metric", "delta", "ci_low", "ci_high"]].copy()
    b["protocol"], b["panel"] = "unsw-temporal", "b"
    b["method"], b["control"], b["bootstrap_seed"] = "cc_egr", "matched_flat", 20260911
    result = pd.concat([a, b], ignore_index=True)
    result["n_units"], result["bootstrap_draws"] = 25, 10000
    result["scale"] = "fraction_difference"
    return result[["protocol", "panel", "method", "control", "epsilon", "metric", "delta", "ci_low",
                   "ci_high", "n_units", "bootstrap_seed", "bootstrap_draws", "scale"]]


def expected_summary(frames: dict) -> pd.DataFrame:
    rows = []
    for key, protocol in (("expected_main", "unsw-main"), ("expected_temporal", "unsw-temporal"),
                          ("expected_ctu", "ctu-temporal")):
        frame = frames[key]
        for _, source in frame.iterrows():
            row = dict(protocol=protocol, method=METHOD_MAP[source.method],
                       n_units=int(source["n_scenes"] if key == "expected_main" else source["auc_count"]))
            for metric in ("auc", "ap", "f1"):
                row[metric + "_mean"] = source[metric + "_mean"]
                row[metric + "_std"] = source[metric + ("_scene_sd" if key == "expected_main" else "_std")]
            rows.append(row)
    return pd.DataFrame(rows)


def build(source: Path, output: Path) -> dict:
    source, output = Path(source), Path(output)
    frames, provenance = {}, []
    for key, relative in SOURCES.items():
        path = source / relative
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        frames[key] = pd.read_csv(path)
        provenance.append(dict(id=key, source=relative, sha256=digest, rows=len(frames[key])))
    main = normalize_main(frames["corrected"], frames["simple"], frames["null"])
    runs = pd.concat([main, canonical(frames["temporal"], "unsw-temporal"),
                      canonical(frames["ctu"], "ctu-temporal")], ignore_index=True)
    validate_runs(runs)
    if not coverage(runs).formal_complete.all():
        raise ValueError("Frozen result grid is incomplete")
    for _, cell in runs.groupby(["protocol", "data_id", "epsilon", "seed"]):
        if set(cell.method) != set(METHODS):
            raise ValueError("Methods do not share complete release configurations")
    for protocol, key in (("unsw-main", "eligibility_temporal"), ("unsw-temporal", "eligibility_temporal"),
                          ("ctu-temporal", "eligibility_ctu")):
        eligibility = frames[key]
        eligible_ids = set(eligibility.loc[eligibility.status == "ELIGIBLE", "data_id"])
        if set(runs.loc[runs.protocol == protocol, "data_id"]) != eligible_ids:
            raise ValueError("Result units differ from frozen eligibility")
    expected = expected_summary(frames)
    _, measured = macro_summary(runs)
    if not compare_expected(measured, expected).matches.all():
        raise ValueError("Normalized macro means/SD do not match frozen summaries")
    candidates = frames["candidate"].rename(columns={"multiplier": "candidate_multiplier"})
    candidates = canonical(candidates, "unsw-main")
    alerts = canonical(frames["alert"], "unsw-main")
    for frame, setting, allowed, methods in ((candidates, "candidate_multiplier", {1, 2, 3, 4}, {"cc_egr"}),
                                            (alerts, "alert_rate", {.05, .1, .2}, {"cc_egr", "matched_flat"})):
        if set(frame[setting]) != allowed or set(frame.method) != methods:
            raise ValueError("Unexpected sweep settings or methods")
        for _, group in frame.groupby([setting, "method"]):
            validate_runs(group)
            if set(map(tuple, group[KEY].to_numpy())) != set(map(tuple, main[KEY].to_numpy())):
                raise ValueError("Incomplete sweep release configurations")
    intervals = frames["sweep_intervals"]
    intervals = intervals[(intervals.resampling == "scene")
                          & intervals.comparison.str.match(r"^(candidate_[1234]k|budget_(5|10|20))_vs_flat$")
                          & intervals.metric.isin(["auc", "ap", "f1"])].copy()
    intervals = intervals[["comparison", "metric", "resampling", "n_units", "delta", "ci_low", "ci_high"]]
    intervals["protocol"], intervals["method"], intervals["control"] = "unsw-main", "cc_egr", "matched_flat"
    intervals["bootstrap_seed"], intervals["bootstrap_draws"] = 20260908, 10000
    if len(intervals) != 21 or intervals.duplicated(["comparison", "metric"]).any():
        raise ValueError("Incomplete frozen sweep intervals")
    figure_intervals = frozen_figure_intervals(frames["figure_a"], frames["figure_b"])
    if len(figure_intervals) != 20 or figure_intervals.method.isna().any():
        raise ValueError("Incomplete frozen Figure 2 intervals")
    for row in figure_intervals.itertuples(index=False):
        subset = runs[runs.protocol == row.protocol]
        if pd.notna(row.epsilon):
            subset = subset[subset.epsilon == row.epsilon]
        unit = subset.groupby(["data_id", "method"])[row.metric].mean()
        delta = unit.xs(row.method, level="method") - unit.xs(row.control, level="method")
        if not np.isclose(delta.mean(), row.delta, atol=1e-12, rtol=0):
            raise ValueError("Figure 2 point differs from frozen measurements")
    eligibility_columns = ["data_id", "family", "raw_shard", "status", "reason", "train_n", "train_benign",
                           "train_attack", "validation_n", "validation_benign", "validation_attack", "test_n",
                           "test_benign", "test_attack", "purged_train", "purged_validation"]
    eligibility = pd.concat([frames[key][eligibility_columns].assign(protocol=protocol)
        for key, protocol in (("eligibility_temporal", "unsw-temporal"), ("eligibility_ctu", "ctu-temporal"))], ignore_index=True)
    artifacts = {"combined_runs.csv": runs.sort_values(["protocol", *KEY, "method"]),
                 "candidate_sweep.csv": candidates, "alert_sweep.csv": alerts,
                 "frozen_sweep_intervals.csv": intervals, "figure2_intervals.csv": figure_intervals,
                 "expected_summary.csv": expected, "scene_eligibility.csv": eligibility}
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in artifacts.items():
        frame.to_csv(output / name, index=False, lineterminator="\n")
    manifest = dict(schema_version=1, sources=provenance,
                    normalizer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    normalization="build_evidence mapping: corrected main/flat/unrestricted, simple H3, ten-null metric mean",
                    methods=list(METHODS), metric_scale="fractions; multiply differences by 100 for percentage points",
                    excluded="raw data, endpoints, host environment, logs, credentials, runtime, absolute paths",
                    expected_comparability=dict(metric_atol=1e-12, rtol=0, cache_bytes=False, runtime=False),
                    outputs={name: dict(rows=len(frame), sha256=hashlib.sha256((output / name).read_bytes()).hexdigest())
                             for name, frame in artifacts.items()})
    (output / "PROVENANCE.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original project directory containing research/")
    parser.add_argument("--output", type=Path, default=Path("reference_results"))
    args = parser.parse_args(argv)
    manifest = build(args.source, args.output)
    print(json.dumps({name: meta["rows"] for name, meta in manifest["outputs"].items()}, indent=2))


if __name__ == "__main__":
    main()
