"""Frozen experiment runner. Outputs are local benchmark artifacts, not DP releases."""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import csv
import hashlib
import json
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from .data import chronological_split, enforce_endpoint_caps, flow_frame_to_window, strict_indices
from .detector import DetectorConfig, Release, make_release, predict
from .metrics import evaluate
from .ranking import cc_egr_scores, h3_scores, stable_order, unrestricted_scores

METHODS = ("matched_flat", "cc_egr", "h3", "unrestricted", "shuffled")
EPSILONS = (1, 2, 4, 8)
SEEDS = tuple(range(20))
PROTOCOLS = ("unsw-main", "unsw-temporal", "ctu-temporal")


class IntegrityError(RuntimeError):
    """Existing inputs or completed outputs do not match their recorded identity."""


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n")
    temporary.replace(path)


class RunLock:
    """One writer per output directory; operating-system locks survive no crash."""

    def __init__(self, output):
        self.path = Path(output) / ".runner.lock"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        self.handle.seek(0, 2)
        if self.handle.tell() == 0:
            self.handle.write(b"0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.handle.close()
            raise IntegrityError("Another runner is using this output directory") from error
        return self

    def __exit__(self, *args):
        self.handle.close()


def frozen_identity(protocol):
    files = sorted(Path(__file__).parent.glob("*.py"))
    return {
        "protocol": protocol,
        "implementation": {p.name: sha(p) for p in files},
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "threads": 1,
        },
        "epsilons": list(EPSILONS), "seeds": list(SEEDS), "methods": list(METHODS),
        "feature_dim": 32, "feature_seed": 2718, "endpoint_cap": 256,
        "feature_clip": 3.0, "report_clip": 4.0, "delta": 1e-6,
        "alert_rate": 0.1, "candidate_multiplier": 2,
        "shuffle_repeats": 10, "release_seed_rule": "811+1009*seed+100*epsilon",
    }


def freeze_output(output, protocol):
    identity = frozen_identity(protocol)
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != identity:
        raise IntegrityError("Output belongs to different code, environment or protocol; use a new directory")
    if not path.exists():
        if any(output.glob("jobs/*/runs.csv")):
            raise IntegrityError("Results exist without a run manifest")
        atomic_json(identity, path)
    return sha(path)


def load_scene(prepared, scene, protocol):
    path = (prepared / scene["file"]).resolve()
    if not path.is_relative_to(prepared.resolve()):
        raise IntegrityError("Prepared file escapes its data directory")
    if not path.is_file() or sha(path) != scene["sha256"]:
        raise IntegrityError(f"Prepared file missing or changed for {scene['data_id']}")
    # Historical CTU sampled in memory; its new CSV cache must preserve those floats.
    # UNSW already used the default CSV parser in the frozen experiments.
    frame = pd.read_csv(path, float_precision="round_trip" if protocol == "ctu-temporal" else None)
    if "raw_row_id" in frame and frame.raw_row_id.duplicated().any():
        raise IntegrityError("Duplicate raw record IDs")
    window = flow_frame_to_window(frame, feature_dim=32, max_outbound=256,
                                  max_inbound=256, feature_seed=2718)
    t = frame.timestamp.to_numpy(float)
    durations = frame.duration.to_numpy(float)
    if protocol == "unsw-main":
        train, validation, test = chronological_split(frame, protocol="temporal_stratified")
        train = enforce_endpoint_caps(window, train, t)
        validation, test = np.sort(validation), np.sort(test)
        meta = {}
    else:
        train, validation, test, meta = strict_indices(t, durations)
        if len(train):
            train = np.sort(enforce_endpoint_caps(window, train, t))
    report = {"data_id": scene["data_id"], "family": scene["family"],
              "raw_shard": int(scene["raw_shard"]), "scene_ordinal": int(scene["scene_ordinal"]),
              "source_sha256": scene["sha256"], **meta}
    reasons = []
    for name, ids in (("train", train), ("validation", validation), ("test", test)):
        y = window.labels[ids]
        report.update({name + "_n": int(len(ids)), name + "_benign": int((y == 0).sum()),
                       name + "_attack": int((y == 1).sum())})
        if not len(ids) or set(np.unique(y)) != {0, 1}:
            reasons.append(name + "_empty_or_single_class")
    if protocol != "unsw-main" and not reasons:
        ends = t + np.maximum(durations, 0)
        if not (ends[train].max() < t[validation].min() and ends[validation].max() < t[test].min()):
            raise IntegrityError("Strict temporal boundaries are violated")
    report["split_sha256"] = array_sha(window.src, window.dst, window.features,
                                        window.labels, train, validation, test)
    report["status"] = "INELIGIBLE" if reasons else "ELIGIBLE"
    report["reason"] = ";".join(reasons)
    return report, window, train, test


def assert_confinement(base, scores, ids, rate=0.1, multiplier=2):
    n = len(base)
    k = max(1, int(np.ceil(rate * n)))
    c = min(n, int(np.ceil(multiplier * k)))
    before, after = stable_order(base, ids), stable_order(scores, ids)
    if set(before[:c]) != set(after[:c]) or not np.array_equal(before[c:], after[c:]):
        raise IntegrityError("Candidate-confinement invariant failed")


def completed(folder, identity):
    marker = folder / "complete.json"
    if not marker.exists():
        return False
    record = json.loads(marker.read_text(encoding="utf-8"))
    if record["identity"] != identity:
        raise IntegrityError("Completed job identity changed")
    for name, checksum in record["files"].items():
        path = folder / name
        if not path.is_file() or sha(path) != checksum:
            raise IntegrityError(f"Completed artifact changed: {folder.name}/{name}")
    rows = pd.read_csv(folder / "runs.csv")
    if len(rows) != len(METHODS) or set(rows.method) != set(METHODS):
        raise IntegrityError("Incomplete method coverage in completed job")
    if not np.isfinite(rows[["auc", "ap", "f1"]].to_numpy()).all():
        raise IntegrityError("Non-finite completed metrics")
    null = pd.read_csv(folder / "shuffles.csv")
    if len(null) != 10 or set(null.shuffle_id) != set(range(10)):
        raise IntegrityError("Incomplete shuffle coverage")
    return True


def cached_release(folder, identity, window, train, epsilon, seed):
    folder.mkdir(parents=True, exist_ok=True)
    cache, marker = folder / "release.npz", folder / "release.json"
    config = DetectorConfig(epsilon=float(epsilon))
    if cache.exists() or marker.exists():
        if not cache.exists() or not marker.exists():
            raise IntegrityError("Incomplete release cache; inspect before removing its partial files")
        record = json.loads(marker.read_text(encoding="utf-8"))
        if record["identity"] != identity or sha(cache) != record["sha256"]:
            raise IntegrityError("Cached release was changed or belongs to a different job")
        with np.load(cache, allow_pickle=False) as value:
            release = Release(config=config, prototypes=value["prototypes"],
                              sigma=float(value["sigma"]), rho=float(value["rho"]))
        return release, record["seconds"]
    start = time.perf_counter()
    release = make_release(window.subset(train), config, seed=811 + seed * 1009 + epsilon * 100)
    seconds = time.perf_counter() - start
    temporary = cache.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, prototypes=release.prototypes, sigma=release.sigma, rho=release.rho)
    temporary.replace(cache)
    atomic_json({"identity": identity, "sha256": sha(cache), "seconds": seconds}, marker)
    return release, seconds


def execute_job(output, protocol, scene, window, train, test, epsilon, seed, token, sensitivity=False):
    job = f"{scene['data_id']}__eps{epsilon}__seed{seed:02d}"
    folder = output / "jobs" / job
    identity = {"manifest": token, "split_sha256": scene["split_sha256"],
                "source_sha256": scene["source_sha256"], "data_id": scene["data_id"],
                "epsilon": epsilon, "seed": seed}
    already_done = completed(folder, identity)
    if already_done and (not sensitivity or (folder / "sensitivity.complete.json").exists()):
        if sensitivity:
            record = json.loads((folder / "sensitivity.complete.json").read_text())
            if record["identity"] != identity or record["sha256"] != sha(folder / "sensitivity.csv"):
                raise IntegrityError("Sensitivity output changed")
        return "SKIP"
    release, seconds = cached_release(folder, identity, window, train, epsilon, seed)
    x, src, y = window.features[test], window.src[test], window.labels[test]
    base = predict(x, release)
    common = {"protocol": protocol, "data_id": scene["data_id"], "family": scene["family"],
              "raw_shard": scene["raw_shard"], "epsilon": epsilon, "seed": seed,
              "split_sha256": scene["split_sha256"], "base_score_sha256": array_sha(base),
              "release_payload_sha256": array_sha(release.prototypes),
              "release_seconds": seconds, "released_scalars": int(release.prototypes.size),
              "test_prevalence": float(y.mean())}
    if not already_done:
        rows = []
        calls = {
            "matched_flat": lambda: base,
            "cc_egr": lambda: cc_egr_scores(base, src, window.n_hosts, ids=test),
            "h3": lambda: h3_scores(base, src, window.n_hosts, ids=test),
            "unrestricted": lambda: unrestricted_scores(base, src, window.n_hosts),
        }
        for method, function in calls.items():
            start = time.perf_counter()
            score = function()
            elapsed = time.perf_counter() - start
            if method in ("cc_egr", "h3"):
                assert_confinement(base, score, test)
            rows.append({**common, "method": method, "rerank_seconds": elapsed,
                         **evaluate(y, score, test, base=base)})
        null = []
        entropy = 20260908 if protocol == "unsw-main" else 20260911
        for shuffle_id in range(10):
            rng = np.random.default_rng([entropy, scene["raw_shard"], scene["scene_ordinal"],
                                         epsilon, seed, shuffle_id])
            start = time.perf_counter()
            score = cc_egr_scores(base, rng.permutation(src), window.n_hosts, ids=test)
            elapsed = time.perf_counter() - start
            assert_confinement(base, score, test)
            null.append({**evaluate(y, score, test, base=base), "rerank_seconds": elapsed})
        rows.append({**common, "method": "shuffled",
                     **{key: float(np.mean([r[key] for r in null])) for key in null[0]}})
        atomic_csv(rows, folder / "runs.csv")
        atomic_csv([{**common, "shuffle_id": i, **r} for i, r in enumerate(null)], folder / "shuffles.csv")
        names = ("runs.csv", "shuffles.csv", "release.npz", "release.json")
        atomic_json({"identity": identity, "files": {name: sha(folder / name) for name in names}},
                    folder / "complete.json")
        completed(folder, identity)
    if sensitivity:
        rows = []
        settings = [("candidate", .1, m) for m in (1, 2, 3, 4)]
        settings += [("alert", rate, 2) for rate in (.05, .1, .2)]
        for sweep, rate, multiplier in settings:
            score = cc_egr_scores(base, src, window.n_hosts, alert_rate=rate,
                                  candidate_multiplier=multiplier, ids=test)
            assert_confinement(base, score, test, rate, multiplier)
            for method, value in (("matched_flat", base), ("cc_egr", score)):
                rows.append({**common, "method": method, "sweep": sweep,
                             "alert_rate": rate, "multiplier": multiplier,
                             **evaluate(y, value, test, rate, base=base, candidate_multiplier=multiplier)})
        atomic_csv(rows, folder / "sensitivity.csv")
        atomic_json({"identity": identity, "sha256": sha(folder / "sensitivity.csv")},
                    folder / "sensitivity.complete.json")
    return "DONE"


def append_failure(output, job, error):
    path = output / "failures.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if not exists:
            writer.writerow(["time", "job_id", "error"])
        writer.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), job, str(error)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", action="append", help="Exact data_id; repeat to select multiple units")
    parser.add_argument("--epsilons", type=int, nargs="+", default=list(EPSILONS), choices=EPSILONS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), choices=SEEDS)
    parser.add_argument("--sensitivity", action="store_true", help="Frozen UNSW-main sweeps; reuse releases")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.sensitivity and args.protocol != "unsw-main":
        parser.error("The paper's sensitivity sweeps use unsw-main only")
    manifest = json.loads((args.prepared / "manifest.json").read_text(encoding="utf-8"))
    expected_dataset = "ctu" if args.protocol == "ctu-temporal" else "unsw"
    if manifest["dataset"] != expected_dataset:
        parser.error("Prepared dataset does not match protocol")
    scenes = manifest["scenes"]
    if args.scene:
        unknown = set(args.scene) - {s["data_id"] for s in scenes}
        if unknown:
            parser.error(f"Unknown scene IDs: {sorted(unknown)}")
        scenes = [s for s in scenes if s["data_id"] in args.scene]
    if not scenes:
        parser.error("No prepared scenes")
    args.output.mkdir(parents=True, exist_ok=True)
    with RunLock(args.output):
        token = freeze_output(args.output, args.protocol)
        reports, matrix, failures = [], [], 0
        status = {"state": "RUNNING", "completed": 0, "skipped": 0, "failed": 0,
                  "epsilons": sorted(set(args.epsilons)), "seeds": sorted(set(args.seeds)),
                  "selected_scenes": [s["data_id"] for s in scenes],
                  "note": "Counts describe this invocation, not necessarily the full paper matrix"}
        log_dir = args.output / "logs"
        log_dir.mkdir(exist_ok=True)
        for scene in scenes:
            report, window, train, test = load_scene(args.prepared, scene, args.protocol)
            reports.append(report)
            atomic_csv(reports, args.output / "eligibility.csv")
            if report["status"] != "ELIGIBLE":
                print(f"INELIGIBLE {report['data_id']} {report['reason']}", flush=True)
                continue
            for epsilon in sorted(set(args.epsilons)):
                for seed in sorted(set(args.seeds)):
                    job = f"{scene['data_id']}__eps{epsilon}__seed{seed:02d}"
                    matrix.append({"data_id": scene["data_id"], "epsilon": epsilon, "seed": seed})
                    if args.prepare_only:
                        continue
                    try:
                        result = execute_job(args.output, args.protocol, report, window, train, test,
                                             epsilon, seed, token, args.sensitivity)
                        status["skipped" if result == "SKIP" else "completed"] += 1
                        message = f"{result} {job}"
                        (log_dir / (job + ".log")).write_text(message + "\n", encoding="utf-8")
                    except IntegrityError:
                        raise
                    except Exception as error:
                        failures += 1
                        status["failed"] = failures
                        append_failure(args.output, job, error)
                        (log_dir / (job + ".log")).write_text(traceback.format_exc(), encoding="utf-8")
                        message = f"FAILED {job}; see its log"
                    print(message, flush=True)
                    atomic_json(status, args.output / "status.json")
        atomic_csv(matrix, args.output / "matrix.csv")
        status.update(state="PREPARED" if args.prepare_only else ("INCOMPLETE" if failures else "COMPLETE_SELECTION"),
                      eligible=sum(r["status"] == "ELIGIBLE" for r in reports),
                      considered=len(reports), expected_jobs=len(matrix))
        atomic_json(status, args.output / "status.json")
        if not args.prepare_only:
            files = sorted(args.output.glob("jobs/*/runs.csv"))
            files = [p for p in files if p.with_name("complete.json").exists()]
            if files:
                atomic_csv(pd.concat([pd.read_csv(p) for p in files], ignore_index=True), args.output / "combined_runs.csv")
        print(json.dumps(status), flush=True)
        return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
