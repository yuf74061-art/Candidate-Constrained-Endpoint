"""Unit-macro summaries of canonical CC-EGR measurements, without training."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("matched_flat", "cc_egr", "h3", "unrestricted", "shuffled")
METRICS = ("auc", "ap", "precision", "recall", "f1", "attacks_captured")
KEYS = ["protocol", "data_id", "epsilon", "seed"]
PROTOCOLS = ("unsw-main", "unsw-temporal", "ctu-temporal")
BOOTSTRAP_SEEDS = {"unsw-main": 20260909, "unsw-temporal": 20260911,
                   "ctu-temporal": 20260911}
EXPECTED_UNITS = {"unsw-main": 25, "unsw-temporal": 25, "ctu-temporal": 11}
REFERENCE_FILES = {"combined_runs.csv", "candidate_sweep.csv", "alert_sweep.csv",
                   "frozen_sweep_intervals.csv", "figure2_intervals.csv",
                   "expected_summary.csv", "scene_eligibility.csv"}


def verify_reference_manifest(folder: Path, required: bool = False) -> bool:
    """Check every declared artifact before reading any reference measurements."""
    folder = Path(folder)
    manifest = folder / "PROVENANCE.json"
    if not manifest.is_file():
        if required or (folder / "expected_summary.csv").is_file():
            raise ValueError("Missing reference PROVENANCE.json")
        return False
    record = json.loads(manifest.read_text(encoding="utf-8"))
    outputs = record.get("outputs", {})
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError("Reference manifest has no output hashes")
    for name in REFERENCE_FILES:
        if (folder / name).is_file() and name not in outputs:
            raise ValueError(f"Untracked reference artifact: {name}")
    for name, metadata in outputs.items():
        if name not in REFERENCE_FILES or not isinstance(metadata, dict):
            raise ValueError("Invalid reference artifact entry")
        path = folder / name
        checksum = metadata.get("sha256")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Reference artifact hash mismatch: {name}")
    return True


def validate_runs(runs: pd.DataFrame) -> None:
    required = [*KEYS, "method", "auc", "ap", "f1"]
    missing = set(required) - set(runs.columns)
    if missing or runs.empty:
        raise ValueError(f"Empty measurements or missing columns: {sorted(missing)}")
    if runs[required].isna().any().any():
        raise ValueError("Missing result keys or metrics")
    if not set(runs.method) <= set(METHODS):
        raise ValueError("Unknown canonical method")
    if not set(runs.protocol) <= set(PROTOCOLS):
        raise ValueError("Unknown protocol")
    if runs.duplicated([*KEYS, "method"]).any():
        raise ValueError("Duplicate method/configuration rows")
    metrics = [m for m in METRICS if m in runs]
    if not np.isfinite(runs[metrics].to_numpy(float)).all():
        raise ValueError("Nonfinite metrics")
    for metric in set(metrics) - {"attacks_captured"}:
        if not runs[metric].between(0, 1).all():
            raise ValueError(f"Metric outside [0, 1]: {metric}")


def macro_summary(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average seeds and budgets within a unit before equal-weight unit means."""
    validate_runs(runs)
    metrics = [m for m in METRICS if m in runs]
    units = runs.groupby(["protocol", "data_id", "method"], sort=True)[metrics].mean().reset_index()
    summary = units.groupby(["protocol", "method"], sort=True)[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary["n_units"] = units.groupby(["protocol", "method"]).size()
    return units, summary.reset_index()


def bootstrap(values, seed: int, draws: int = 10000) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Bootstrap needs finite unit effects")
    mean = float(values.mean())
    if len(values) < 2:
        return mean, float("nan"), float("nan")
    indices = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
    return mean, float(low), float(high)


def paired_summary(runs: pd.DataFrame) -> pd.DataFrame:
    validate_runs(runs)
    metrics = [m for m in METRICS if m in runs]
    rows = []
    for protocol, group in runs.groupby("protocol", sort=True):
        left = group[group.method == "cc_egr"]
        if left.empty:
            raise ValueError("Paired summary requires cc_egr")
        for control in METHODS:
            if control == "cc_egr" or control not in set(group.method):
                continue
            right = group[group.method == control]
            joined = left.merge(right, on=KEYS, suffixes=("_left", "_right"), validate="one_to_one")
            if len(joined) != len(left) or len(joined) != len(right):
                raise ValueError(f"Unpaired configurations: {protocol}/{control}")
            for metric in metrics:
                delta = joined[KEYS].copy()
                delta["value"] = joined[metric + "_left"] - joined[metric + "_right"]
                values = delta.groupby("data_id", sort=True).value.mean().to_numpy()
                mean, low, high = bootstrap(values, BOOTSTRAP_SEEDS[protocol])
                rows.append(dict(protocol=protocol, method="cc_egr", control=control,
                                 metric=metric, delta=mean, ci_low=low, ci_high=high,
                                 n_units=len(values), bootstrap_seed=BOOTSTRAP_SEEDS[protocol],
                                 bootstrap_draws=10000))
    return pd.DataFrame(rows)


def coverage(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for protocol, group in runs.groupby("protocol", sort=True):
        cells = group.groupby(["data_id", "epsilon", "method"])
        complete = (group.data_id.nunique() == EXPECTED_UNITS[protocol]
                    and set(group.method) == set(METHODS)
                    and set(group.epsilon) == {1, 2, 4, 8}
                    and cells.seed.apply(lambda s: set(s) == set(range(20))).all()
                    and len(group) == EXPECTED_UNITS[protocol] * 80 * 5)
        rows.append(dict(protocol=protocol, n_units=group.data_id.nunique(),
                         configurations=group[KEYS].drop_duplicates().shape[0],
                         rows=len(group), expected_units=EXPECTED_UNITS[protocol],
                         expected_rows=EXPECTED_UNITS[protocol] * 400,
                         formal_complete=bool(complete)))
    return pd.DataFrame(rows)


def capacity_table(candidate: pd.DataFrame, alert: pd.DataFrame,
                   frozen: pd.DataFrame | None = None) -> pd.DataFrame:
    """Six distinct settings: four candidate sizes and two non-main budgets."""
    rows = []
    settings = [(0.1, m, f"candidate_{m}k_vs_flat") for m in (1, 2, 3, 4)]
    settings += [(r, 2, f"budget_{int(r * 100)}_vs_flat") for r in (.05, .2)]
    for rate, multiplier, comparison in settings:
        source = candidate if rate == .1 else alert
        left = source[(source.method == "cc_egr") & (source.alert_rate == rate)
                      & (source.candidate_multiplier == multiplier)]
        right = alert[(alert.method == "matched_flat") & (alert.alert_rate == rate)]
        if left.empty or right.empty:
            raise ValueError(f"Missing capacity setting: {comparison}")
        joined = left.merge(right, on=KEYS, suffixes=("_left", "_right"), validate="one_to_one")
        if len(joined) != len(left) or len(joined) != len(right):
            raise ValueError(f"Unpaired capacity setting: {comparison}")
        row = dict(protocol="unsw-main", comparison=comparison, alert_rate=rate,
                   candidate_multiplier=multiplier, nominal_candidate_fraction=rate * multiplier,
                   is_main=(rate == .1 and multiplier == 2),
                   n_units=left.data_id.nunique(), interval_origin="recomputed")
        for metric in ("auc", "ap", "f1"):
            deltas = joined[["data_id"]].assign(value=joined[metric + "_left"] - joined[metric + "_right"])
            values = deltas.groupby("data_id", sort=True).value.mean().to_numpy()
            mean, low, high = bootstrap(values, 20260908)
            if frozen is not None:
                found = frozen[(frozen.comparison == comparison) & (frozen.metric == metric)
                               & (frozen.resampling == "scene")]
                if len(found) != 1:
                    raise ValueError(f"Missing frozen interval: {comparison}/{metric}")
                record = found.iloc[0]
                if not np.isclose(mean, record.delta, atol=1e-12, rtol=0):
                    raise ValueError("Capacity point differs from frozen measurement")
                low, high = float(record.ci_low), float(record.ci_high)
                row["interval_origin"] = "frozen"
            row.update({metric + "_delta": mean, metric + "_ci_low": low, metric + "_ci_high": high})
        rows.append(row)
    return pd.DataFrame(rows)


def compare_expected(summary: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    keys = ["protocol", "method"]
    joined = summary.merge(expected, on=keys, how="outer", suffixes=("_actual", "_expected"),
                           validate="one_to_one", indicator=True)
    rows = []
    for _, row in joined.iterrows():
        for column in ("auc_mean", "ap_mean", "f1_mean", "auc_std", "ap_std", "f1_std"):
            a, b = row.get(column + "_actual", np.nan), row.get(column + "_expected", np.nan)
            same_units = row.n_units_actual == row.n_units_expected
            singleton_sd = (column.endswith("_std") and same_units and row.n_units_actual == 1
                            and pd.isna(a) and pd.isna(b))
            ok = bool(row["_merge"] == "both" and same_units and
                      (singleton_sd or (np.isfinite(a) and np.isfinite(b)
                                        and np.isclose(a, b, rtol=0, atol=1e-12))))
            rows.append(dict(protocol=row.protocol, method=row.method, statistic=column,
                             actual=a, expected=b, absolute_error=abs(a - b), matches=ok))
    return pd.DataFrame(rows)


def read_runs(folder: Path) -> pd.DataFrame:
    if folder.is_file():
        return pd.read_csv(folder)
    for name in ("combined_runs.csv", "runs.csv"):
        if (folder / name).is_file():
            return pd.read_csv(folder / name)
    frames = []
    for protocol in PROTOCOLS:
        for name in ("combined_runs.csv", "runs.csv"):
            path = folder / protocol / name
            if path.is_file():
                frame = pd.read_csv(path)
                if "protocol" not in frame:
                    frame["protocol"] = protocol
                frames.append(frame)
                break
    if not frames:
        raise ValueError("No combined_runs.csv or runs.csv found")
    return pd.concat(frames, ignore_index=True)


def read_sensitivity(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Read completed runner sweeps; normalize without modifying the run directory."""
    paths = sorted(folder.glob("jobs/*/sensitivity.csv"))
    for protocol in PROTOCOLS:
        paths.extend(sorted((folder / protocol).glob("jobs/*/sensitivity.csv")))
    if not paths:
        return None
    frames = []
    for path in paths:
        marker = path.with_name("sensitivity.complete.json")
        if not marker.is_file():
            raise ValueError("Sensitivity file lacks a completion marker")
        record = json.loads(marker.read_text(encoding="utf-8"))
        if record.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Sensitivity artifact hash mismatch")
        completed = path.with_name("complete.json")
        if not completed.is_file():
            raise ValueError("Sensitivity job lacks completed main measurements")
        main_record = json.loads(completed.read_text(encoding="utf-8"))
        if "identity" not in record or record["identity"] != main_record.get("identity"):
            raise ValueError("Sensitivity identity does not match the completed job")
        frame = pd.read_csv(path).rename(columns={"multiplier": "candidate_multiplier"})
        if len(frame) != 14 or frame[KEYS].drop_duplicates().shape[0] != 1:
            raise ValueError("Incomplete sensitivity job")
        expected = {("candidate", .1, m, method) for m in (1, 2, 3, 4)
                    for method in ("matched_flat", "cc_egr")}
        expected |= {("alert", r, 2, method) for r in (.05, .1, .2)
                     for method in ("matched_flat", "cc_egr")}
        found = set(frame[["sweep", "alert_rate", "candidate_multiplier", "method"]].itertuples(index=False, name=None))
        if found != expected or set(frame.protocol) != {"unsw-main"}:
            raise ValueError("Unexpected sensitivity settings")
        for _, group in frame.groupby(["sweep", "alert_rate", "candidate_multiplier"]):
            validate_runs(group)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    if frame.duplicated([*KEYS, "sweep", "alert_rate", "candidate_multiplier", "method"]).any():
        raise ValueError("Duplicate sensitivity configurations")
    columns = [*KEYS, "method", *[m for m in METRICS if m in frame], "alert_rate", "candidate_multiplier"]
    columns += [c for c in ("family", "raw_shard", "n", "k", "candidate_count") if c in frame]
    candidate = frame[(frame.sweep == "candidate") & (frame.method == "cc_egr")][columns].copy()
    alert = frame[frame.sweep == "alert"][columns].copy()
    return candidate, alert


def summarize_directory(input_dir: Path, output_dir: Path, reference: Path | None = None) -> dict:
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    reference = Path(reference) if reference is not None else input_dir
    external_reference = reference.resolve() != input_dir.resolve()
    input_verified = verify_reference_manifest(input_dir)
    reference_verified = (verify_reference_manifest(reference, required=True)
                          if external_reference else input_verified)
    runs = read_runs(input_dir)
    units, summary = macro_summary(runs)
    paired = paired_summary(runs)
    completeness = coverage(runs)
    tables = {"unit_means.csv": units, "summary.csv": summary,
              "paired_comparisons.csv": paired, "coverage.csv": completeness}
    expected = reference / "expected_summary.csv"
    if expected.is_file():
        expected_frame = pd.read_csv(expected)
        if external_reference:
            expected_frame = expected_frame[expected_frame.protocol.isin(runs.protocol.unique())]
        tables["expected_comparison.csv"] = compare_expected(summary, expected_frame)
    if external_reference:
        expected_runs = read_runs(reference)
        expected_runs = expected_runs[expected_runs.protocol.isin(runs.protocol.unique())]
        validate_runs(expected_runs)
        compare_keys = [*KEYS, "method"]
        metric_columns = [m for m in METRICS if m in runs and m in expected_runs]
        joined = runs[compare_keys + metric_columns].merge(
            expected_runs[compare_keys + metric_columns], on=compare_keys, how="left",
            suffixes=("_actual", "_expected"), validate="one_to_one", indicator=True)
        comparisons = []
        for protocol, group in joined.groupby("protocol", sort=True):
            for metric in metric_columns:
                error = (group[metric + "_actual"] - group[metric + "_expected"]).abs()
                missing = int((group["_merge"] != "both").sum())
                comparisons.append(dict(protocol=protocol, metric=metric, missing_rows=missing,
                    compared_rows=len(group), max_absolute_error=error.max(),
                    matches=bool(missing == 0 and error.le(1e-12).all())))
        tables["per_seed_comparison.csv"] = pd.DataFrame(comparisons)
        if not completeness.formal_complete.all():
            requested = expected_runs.merge(runs[compare_keys], on=compare_keys, validate="one_to_one")
            selected_summary = macro_summary(requested)[1] if len(requested) else summary.iloc[:0]
            tables["expected_comparison.csv"] = compare_expected(summary, selected_summary)
    candidates, alerts = input_dir / "candidate_sweep.csv", input_dir / "alert_sweep.csv"
    intervals = input_dir / "frozen_sweep_intervals.csv"
    if candidates.is_file() and alerts.is_file():
        tables["capacity_table.csv"] = capacity_table(pd.read_csv(candidates), pd.read_csv(alerts),
            pd.read_csv(intervals) if intervals.is_file() else None)
    elif candidates.is_file() or alerts.is_file():
        raise ValueError("Both normalized sweep files are required")
    else:
        sensitivity = read_sensitivity(input_dir)
        if sensitivity is not None:
            tables["candidate_sweep.csv"], tables["alert_sweep.csv"] = sensitivity
            tables["capacity_table.csv"] = capacity_table(*sensitivity)
    frozen_figure = input_dir / "figure2_intervals.csv"
    if frozen_figure.is_file():
        tables["figure2_intervals.csv"] = pd.read_csv(frozen_figure)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output_dir / name, index=False, lineterminator="\n")
    status = dict(formal_complete=bool(completeness.formal_complete.all()),
                  protocols=sorted(runs.protocol.unique()), metric_tolerance=1e-12,
                  aggregation="seeds/budgets within unit, equal weight across units; sample SD ddof=1",
                  intervals="descriptive paired unit bootstrap, 10000 draws; no multiple-test adjustment",
                  byte_identical_cache_expected=False, runtime_parity_expected=False)
    status["reference_hashes_verified"] = reference_verified
    status["comparison_scope"] = ("formal_grid" if completeness.formal_complete.all() else "actual_cells")
    if "expected_comparison.csv" in tables:
        status["frozen_summary_matches"] = bool(tables["expected_comparison.csv"].matches.all())
    if "per_seed_comparison.csv" in tables:
        status["frozen_per_seed_matches"] = bool(tables["per_seed_comparison.csv"].matches.all())
    provenance = reference / "PROVENANCE.json"
    if provenance.is_file():
        status["reference_provenance_sha256"] = hashlib.sha256(provenance.read_bytes()).hexdigest()
    status["output_sha256"] = {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                               for name in tables}
    (output_dir / "SUMMARY_STATUS.json").write_text(json.dumps(status, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return status


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Compare a fresh run with canonical reference results")
    args = parser.parse_args(argv)
    status = summarize_directory(args.input, args.output, args.reference)
    print(json.dumps(status, indent=2))
    if status.get("frozen_summary_matches") is False or status.get("frozen_per_seed_matches") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
