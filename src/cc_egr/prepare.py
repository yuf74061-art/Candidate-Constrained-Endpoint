"""Prepare frozen CC-EGR scenes without downloading or redistributing raw data.

UNSW: raw-root/UNSW-NB15_{2,3,4}.csv, extracted locally from the original ZIPs.
The consolidated adapters are research/budget_local_query_route_20260907/
unsw_adapter_shard{2,3,4}.py in biguard_endpoint_host_dp_20260902. Their raw
hashes, counts, family order, RNG streams, CSV columns and pandas defaults are
preserved. Scene ordinals are zero-based within each UNSW shard.

CTU: raw-root/{1,...,13}/ with exactly one .binetflow directly in each folder.
Sampling follows research/cc_egr_figures_final_20260913/source_snapshot/
run_ctu13_validation.py: seed 1729, rate .10, 4000 records except 7=630,
11=3020. That snapshot did not contain raw CTU checksums: the first preparation
records them and every resume verifies them. CTU scene ordinals are 1..13.

manifest.json contains schema_version, dataset, complete, prepared_shards,
raw_sources and scenes. A partial UNSW run can be extended in any shard order;
the resulting manifest is always ordered by shard then original family order.
All file names are relative to raw-root or output, never machine-local paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .data import FLOW_COLUMNS, NUMERIC_COLUMNS, _binary_labels, _finite, load_ctu13_sample

MAX_RECORDS = 4000
ATTACK_RATE = 0.10
SELECTION_SEEDS = {2: 1729, 3: 1729, 4: 1729}
RAW_SHA256 = {
    2: "6130ad02873cc6069ae695cf2844f2e8c2e9a9a1b7532dd82ab8f202757cacf8",
    3: "ae990a96c3dfcd425ce2801aadb1727a34d5e0ae6d8215dbcdae60dedfaef640",
    4: "cdf563692d51d405541dd659ddcdad9fa01f001f05fe9fc4b67f00ca12fbc96a",
}
_BASE_FAMILIES = (
    "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic",
    "Reconnaissance", "Shellcode",
)
FAMILIES = {2: _BASE_FAMILIES, 3: (*_BASE_FAMILIES, "Worms"), 4: _BASE_FAMILIES}
EXPECTED_ROWS = {2: 700001, 3: 700001, 4: 440044}
EXPECTED_BENIGN = {2: 647252, 3: 542576, 4: 351150}
EXPECTED_ATTACKS = {
    2: {"Analysis": 608, "Backdoor": 370, "DoS": 4637, "Exploits": 11103,
        "Fuzzers": 4668, "Generic": 27883, "Reconnaissance": 3116,
        "Shellcode": 324, "Worms": 40},
    3: {"Analysis": 873, "Backdoor": 759, "DoS": 5642, "Exploits": 16574,
        "Fuzzers": 9137, "Generic": 118198, "Reconnaissance": 5582,
        "Shellcode": 593, "Worms": 67},
    4: {"Analysis": 670, "Backdoor": 666, "DoS": 4907, "Exploits": 11439,
        "Fuzzers": 5390, "Generic": 61878, "Reconnaissance": 3530,
        "Shellcode": 371, "Worms": 43},
}
CTU_SAMPLE_N = {s: (630 if s == 7 else 3020 if s == 11 else 4000) for s in range(1, 14)}
UNSW_COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes",
    "sttl", "dttl", "sloss", "dloss", "service", "sload", "dload", "spkts", "dpkts",
    "swin", "dwin", "stcpb", "dtcpb", "smean", "dmean", "trans_depth",
    "response_body_len", "sjit", "djit", "stime", "ltime", "sinpkt", "dinpkt",
    "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl",
    "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src", "ct_srv_dst",
    "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "attack_cat", "label",
]
USE_COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes",
    "dbytes", "service", "spkts", "dpkts", "stime", "attack_cat", "label",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scene_capacity(attack_count: int) -> tuple[int, int]:
    attacks = min(int(round(MAX_RECORDS * ATTACK_RATE)), attack_count)
    return attacks * 9, attacks


def _chunks(raw_path: Path):
    return pd.read_csv(raw_path, header=None, names=UNSW_COLUMNS, usecols=USE_COLUMNS,
                       chunksize=100_000, low_memory=False, encoding="utf-8-sig")


def _validate_unsw_source(raw_path: Path, shard: int) -> None:
    if sha256(raw_path) != RAW_SHA256[shard]:
        raise RuntimeError("UNSW-NB15 source checksum mismatch")
    rows = benign = 0
    attacks: dict[str, int] = {}
    for chunk in _chunks(raw_path):
        rows += len(chunk)
        labels = _binary_labels(chunk["label"])
        benign += int((labels == 0).sum())
        malicious = chunk.loc[labels == 1, "attack_cat"].fillna("").astype(str).str.strip()
        for family, count in malicious.value_counts().items():
            attacks[family] = attacks.get(family, 0) + int(count)
    if (rows != EXPECTED_ROWS[shard] or benign != EXPECTED_BENIGN[shard]
            or attacks != EXPECTED_ATTACKS[shard]):
        raise RuntimeError(f"Unexpected UNSW-NB15 counts: rows={rows}, benign={benign}, attacks={attacks}")


def _add_reservoir(reservoir, record, seen, capacity, rng) -> int:
    seen += 1
    if len(reservoir) < capacity:
        reservoir.append(record)
    else:
        replacement = int(rng.integers(0, seen))
        if replacement < capacity:
            reservoir[replacement] = record
    return seen


def _record(row, raw_row_id: int, shard: int) -> dict:
    def number(value) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not np.isfinite(result):
            raise ValueError("UNSW numeric fields must be finite")
        return result

    return {
        "raw_row_id": raw_row_id,
        "timestamp": number(row.stime),
        "src_host": str(row.srcip).lstrip("\ufeff"),
        "dst_host": str(row.dstip),
        "src_port": number(row.sport),
        "dst_port": number(row.dsport),
        "duration": number(row.dur),
        "src_bytes": number(row.sbytes),
        "dst_bytes": number(row.dbytes),
        "src_pkts": number(row.spkts),
        "dst_pkts": number(row.dpkts),
        "proto": str(row.proto),
        "service": str(row.service),
        "state": str(row.state),
        "history": "-",
        "source_file": f"UNSW-NB15_{shard}.csv",
        "label": int(row.label),
    }


def _scene_specs(dataset: str, shard: int) -> list[dict]:
    families = FAMILIES[shard] if dataset == "unsw" else ("ctu13",)
    scenes = []
    for ordinal, family in enumerate(families):
        slug = family.lower().replace(" ", "_")
        data_id = f"unsw_nb15_s{shard}_{slug}" if dataset == "unsw" else f"ctu13_s{shard:02d}"
        if dataset == "unsw":
            benign, attack = scene_capacity(EXPECTED_ATTACKS[shard][family])
        else:
            attack = max(1, int(round(CTU_SAMPLE_N[shard] * ATTACK_RATE)))
            benign = CTU_SAMPLE_N[shard] - attack
        scenes.append(dict(data_id=data_id, family=family, raw_shard=shard,
                           scene_ordinal=ordinal if dataset == "unsw" else shard,
                           file=data_id + ".csv", rows=benign + attack, benign=benign, attack=attack))
    return scenes


def _unsw_frames(raw_path: Path, shard: int):
    _validate_unsw_source(raw_path, shard)
    families = FAMILIES[shard]
    capacities = {family: scene_capacity(EXPECTED_ATTACKS[shard][family]) for family in families}
    reservoirs = {family: {0: [], 1: []} for family in families}
    seen = {family: {0: 0, 1: 0} for family in families}
    rng = {family: np.random.default_rng(SELECTION_SEEDS[shard] + index * 1009)
           for index, family in enumerate(families)}
    raw_row_id = 0
    for chunk in _chunks(raw_path):
        _binary_labels(chunk["label"])
        for row in chunk.itertuples(index=False):
            label = int(row.label)
            if label == 0:
                family = families[raw_row_id % len(families)]
            else:
                family = str(row.attack_cat).strip()
                if family not in reservoirs:
                    raw_row_id += 1
                    continue
            capacity = capacities[family][label]
            seen[family][label] = _add_reservoir(
                reservoirs[family][label], _record(row, raw_row_id, shard),
                seen[family][label], capacity, rng[family],
            )
            raw_row_id += 1
    all_ids: set[int] = set()
    for spec in _scene_specs("unsw", shard):
        family = spec["family"]
        if (len(reservoirs[family][0]) != spec["benign"]
                or len(reservoirs[family][1]) != spec["attack"]):
            raise RuntimeError(f"Insufficient records for {family}")
        frame = pd.DataFrame(reservoirs[family][0] + reservoirs[family][1])
        frame = frame.sort_values(["timestamp", "raw_row_id"], kind="mergesort").reset_index(drop=True)
        ids = set(frame.raw_row_id.astype(int))
        if all_ids.intersection(ids):
            raise RuntimeError("Prepared scenes reuse raw records")
        all_ids.update(ids)
        yield spec, frame[["raw_row_id", *FLOW_COLUMNS]]


def _raw_source(dataset: str, raw_root: Path, shard: int) -> dict:
    if dataset == "unsw":
        path = raw_root / f"UNSW-NB15_{shard}.csv"
    else:
        files = sorted((raw_root / str(shard)).glob("*.binetflow"))
        if len(files) != 1 or not files[0].is_file():
            raise RuntimeError(f"CTU scenario {shard}: expected exactly one .binetflow")
        path = files[0]
    digest = sha256(path)
    if dataset == "unsw" and digest != RAW_SHA256[shard]:
        raise RuntimeError(f"UNSW-NB15 shard {shard} source checksum mismatch")
    result = dict(raw_shard=shard, file=path.relative_to(raw_root).as_posix(), sha256=digest,
                  selection_seed=SELECTION_SEEDS[shard] if dataset == "unsw" else 1729,
                  attack_rate=ATTACK_RATE,
                  max_records=MAX_RECORDS if dataset == "unsw" else CTU_SAMPLE_N[shard])
    if dataset == "unsw":
        result.update(family_order=list(FAMILIES[shard]), expected_rows=EXPECTED_ROWS[shard],
                      expected_benign=EXPECTED_BENIGN[shard], expected_attacks=EXPECTED_ATTACKS[shard],
                      family_seed_stride=1009, nonoverlapping_raw_rows=True,
                      excluded_attack_families={k: v for k, v in EXPECTED_ATTACKS[shard].items()
                                                if k not in FAMILIES[shard]})
    return result


def _manifest(dataset: str, sources: list[dict], scenes: list[dict]) -> dict:
    sources = sorted(sources, key=lambda s: s["raw_shard"])
    shards = [s["raw_shard"] for s in sources]
    return dict(schema_version=1, dataset=dataset,
                complete=shards == (list((2, 3, 4)) if dataset == "unsw" else list(range(1, 14))),
                prepared_shards=shards, raw_sources=sources,
                scenes=sorted(scenes, key=lambda s: (s["raw_shard"], s["scene_ordinal"])))


def _verify_existing(manifest: dict, dataset: str, output: Path, sources: dict[int, dict]) -> None:
    try:
        saved_sources = manifest["raw_sources"]
        shards = manifest["prepared_shards"]
        if not shards or shards != sorted(set(shards)):
            raise ValueError("duplicate or empty shard inventory")
        current = [sources[shard] for shard in shards]
        if saved_sources != current:
            raise ValueError("raw source checksum or sampling configuration changed")
        expected = []
        for source in current:
            for spec in _scene_specs(dataset, source["raw_shard"]):
                expected.append({**spec, "raw_file": source["file"], "raw_sha256": source["sha256"]})
        scenes = manifest["scenes"]
        if len(scenes) != len(expected):
            raise ValueError("incomplete scene inventory")
        for scene, spec in zip(scenes, expected):
            if any(scene.get(key) != value for key, value in spec.items()):
                raise ValueError("scene identity/order or sampling configuration changed")
            path = output / spec["file"]
            if not path.is_file() or sha256(path) != scene["sha256"]:
                raise ValueError(f"prepared scene is missing or changed: {spec['file']}")
        if manifest != _manifest(dataset, current, scenes):
            raise ValueError("manifest schema, dataset or completeness changed")
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"Invalid prepared manifest: {error}") from error


def prepare(dataset: str, raw_root: Path, output: Path, *, shard: int | None = None) -> dict:
    """Verify/resume or add scenes; never overwrite existing prepared CSVs.

All previously manifested raw sources must remain available, even with --shard.
An exclusive lock prevents concurrent manifest updates. New CSVs are staged,
then linked without replacement, followed by an atomic manifest replacement.
"""
    if dataset not in {"unsw", "ctu"}:
        raise ValueError("dataset must be unsw or ctu")
    if shard is not None and (dataset != "unsw" or shard not in (2, 3, 4)):
        raise ValueError("shard must be 2, 3 or 4 and is only supported for UNSW")
    selected = [shard] if shard is not None else (list((2, 3, 4)) if dataset == "unsw" else list(range(1, 14)))
    raw_root, output = Path(raw_root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".prepare.lock"
    try:
        lock_handle = lock.open("x", encoding="ascii")
    except FileExistsError as error:
        raise RuntimeError("Preparation lock exists; check for an active/interrupted preparation") from error
    try:
        with lock_handle:
            return _prepare_locked(dataset, raw_root, output, selected)
    finally:
        lock.unlink()


def _prepare_locked(dataset: str, raw_root: Path, output: Path, selected: list[int]) -> dict:
    manifest_path = output / "manifest.json"
    existing = None
    prior = []
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing["dataset"] != dataset:
                raise ValueError("dataset mismatch")
            prior = existing["prepared_shards"]
            allowed = (2, 3, 4) if dataset == "unsw" else tuple(range(1, 14))
            if not isinstance(prior, list) or any(type(s) is not int or s not in allowed for s in prior):
                raise ValueError("invalid shard inventory")
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(f"Invalid prepared manifest: {error}") from error
    sources = {s: _raw_source(dataset, raw_root, s) for s in sorted(set(selected) | set(prior))}
    if existing is not None:
        _verify_existing(existing, dataset, output, sources)
    known_files = {s["file"] for s in existing["scenes"]} if existing else set()
    extra = {p.name for p in output.glob("*.csv")} - known_files
    if extra:
        raise RuntimeError(f"Unmanifested prepared data; refusing to overwrite: {sorted(extra)}")
    missing = sorted(set(selected) - set(prior))
    if not missing:
        return existing
    scenes = list(existing["scenes"]) if existing else []
    added = []
    with TemporaryDirectory(prefix=".prepare-", dir=output) as staging:
        staging = Path(staging)
        for s in missing:
            source = sources[s]
            path = raw_root / source["file"]
            if dataset == "unsw":
                frames = _unsw_frames(path, s)
            else:
                frame = load_ctu13_sample(path, max_records=CTU_SAMPLE_N[s], attack_rate=ATTACK_RATE, seed=1729)
                frames = [(_scene_specs("ctu", s)[0], frame)]
            for spec, frame in frames:
                target = staging / spec["file"]
                frame.to_csv(target, index=False)
                scene = {**spec, "raw_file": source["file"], "raw_sha256": source["sha256"],
                         "source_hosts": int(frame.src_host.nunique()),
                         "destination_hosts": int(frame.dst_host.nunique()),
                         "timestamp_min": float(frame.timestamp.min()),
                         "timestamp_max": float(frame.timestamp.max()), "sha256": sha256(target)}
                scenes.append(scene)
                added.append(spec["file"])
        # Detect source edits during streaming before publishing any new scenes.
        for source in sources.values():
            if sha256(raw_root / source["file"]) != source["sha256"]:
                raise RuntimeError("Raw source checksum changed during preparation")
        result = _manifest(dataset, list(sources.values()), scenes)
        temporary_manifest = staging / "manifest.json"
        temporary_manifest.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        published = []
        try:
            for name in added:
                os.link(staging / name, output / name)
                published.append(output / name)
            temporary_manifest.replace(manifest_path)
        except BaseException:
            for path in published:
                path.unlink()
            raise
    return result


def prepare_unsw(raw_root: Path, output: Path, *, shard: int | None = None) -> dict:
    return prepare("unsw", raw_root, output, shard=shard)


def prepare_ctu(raw_root: Path, output: Path) -> dict:
    return prepare("ctu", raw_root, output)


def load_scene(prepared_dir: Path, data_id: str) -> pd.DataFrame:
    """Read CSV with the original pandas defaults, then return FLOW_COLUMNS."""
    prepared_dir = Path(prepared_dir)
    manifest = json.loads((prepared_dir / "manifest.json").read_text(encoding="utf-8"))
    matches = [s for s in manifest["scenes"] if s["data_id"] == data_id]
    if len(matches) != 1 or any(c in data_id for c in "/\\:"):
        raise ValueError("Unknown or invalid data_id")
    scene = matches[0]
    if scene["file"] != data_id + ".csv":
        raise RuntimeError("Invalid scene file")
    path = prepared_dir / scene["file"]
    if sha256(path) != scene["sha256"]:
        raise RuntimeError("Prepared scene checksum mismatch")
    frame = pd.read_csv(path, float_precision="round_trip" if manifest["dataset"] == "ctu" else None)
    if "raw_row_id" in frame and frame.raw_row_id.duplicated().any():
        raise RuntimeError("Duplicate immutable source record IDs")
    labels = _binary_labels(frame["label"])
    if set(labels) != {0, 1}:
        raise RuntimeError("Prepared scene must contain both classes")
    _finite(frame[["timestamp", *NUMERIC_COLUMNS]].to_numpy(float), "prepared numeric fields")
    return frame[FLOW_COLUMNS].copy()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=("unsw", "ctu"))
    parser.add_argument("--raw-root", required=True, type=Path,
                        help="UNSW: three original CSV names; CTU: scenario folders 1..13, one .binetflow each")
    parser.add_argument("--output", required=True, type=Path, help="prepared CSVs and dataset manifest.json")
    parser.add_argument("--shard", type=int, choices=(2, 3, 4),
                        help="UNSW only: prepare one shard (default: all three); verify the entire existing manifest")
    args = parser.parse_args(argv)
    if args.dataset == "ctu" and args.shard is not None:
        parser.error("--shard is only supported for --dataset unsw")
    print(json.dumps(prepare(args.dataset, args.raw_root, args.output, shard=args.shard), indent=2))


if __name__ == "__main__":
    main()
