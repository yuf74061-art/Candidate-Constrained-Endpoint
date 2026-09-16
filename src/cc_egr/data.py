"""Frozen flow preprocessing and temporal splits for standalone CC-EGR.

Ported from biguard_endpoint_host_dp_20260902/src/biguard_dp/{data,real_data}.py
and research/cc_egr_temporal_validation_20260911/run_validation.py. Valid-input
arithmetic, host ordering, hash buckets, reservoir draws and stable sorting are
unchanged. Additional checks reject malformed labels and nonfinite inputs.
CTU input is a .binetflow file or a directory containing .binetflow files.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "DirectedSecurityWindow", "make_bounded_features", "flow_frame_to_window",
    "chronological_split", "enforce_endpoint_caps", "strict_indices",
    "load_ctu13_sample",
]


@dataclass(frozen=True)
class DirectedSecurityWindow:
    n_hosts: int
    src: np.ndarray
    dst: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    max_outbound: int
    max_inbound: int

    @property
    def n_events(self) -> int:
        return int(len(self.labels))

    @property
    def incident_bound(self) -> int:
        return int(self.max_outbound + self.max_inbound)

    def without_host(self, host: int) -> "DirectedSecurityWindow":
        keep = (self.src != host) & (self.dst != host)
        return self.subset(np.flatnonzero(keep))

    def subset(self, event_idx: np.ndarray) -> "DirectedSecurityWindow":
        event_idx = np.asarray(event_idx, dtype=int)
        return DirectedSecurityWindow(
            n_hosts=self.n_hosts,
            src=self.src[event_idx],
            dst=self.dst[event_idx],
            features=self.features[event_idx],
            labels=self.labels[event_idx],
            max_outbound=self.max_outbound,
            max_inbound=self.max_inbound,
        )


FLOW_COLUMNS = [
    "timestamp", "src_host", "dst_host", "src_port", "dst_port", "duration",
    "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "proto", "service",
    "state", "history", "source_file", "label",
]
NUMERIC_COLUMNS = [
    "src_port", "dst_port", "duration", "src_bytes", "dst_bytes",
    "src_pkts", "dst_pkts",
]
CTU_COLUMNS = [
    "StartTime", "Dur", "Proto", "SrcAddr", "Sport", "DstAddr", "Dport",
    "State", "TotPkts", "TotBytes", "SrcBytes", "Label",
]


def _binary_labels(values) -> np.ndarray:
    labels = np.asarray(pd.to_numeric(values, errors="raise"), dtype=float)
    if labels.ndim != 1 or not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must be finite binary values 0 or 1")
    return labels.astype(int)


def _finite(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _number(value: object) -> float:
    text = "" if value is None else str(value).strip()
    if text in {"", "-", "(empty)", "nan", "NaN"}:
        return 0.0
    try:
        result = float(int(text, 0))
    except (TypeError, ValueError):
        try:
            result = float(text)
        except (TypeError, ValueError):
            return 0.0
    if not np.isfinite(result):
        raise ValueError("CTU numeric fields must be finite")
    return result


def _reservoir_add(reservoirs, seen, capacities, record, label, rng) -> None:
    seen[label] += 1
    capacity = capacities[label]
    if len(reservoirs[label]) < capacity:
        reservoirs[label].append(record)
        return
    replacement = int(rng.integers(0, seen[label]))
    if replacement < capacity:
        reservoirs[label][replacement] = record


def _class_capacities(max_records: int, attack_rate: float) -> dict[int, int]:
    if not isinstance(max_records, (int, np.integer)) or max_records < 20:
        raise ValueError("max_records must be an integer of at least 20")
    if not 0.0 < attack_rate < 1.0:
        raise ValueError("attack_rate must lie in (0, 1)")
    attacks = max(1, int(round(max_records * attack_rate)))
    return {0: max_records - attacks, 1: attacks}


def _ctu_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    paths = sorted(path.rglob("*.binetflow"))
    if not paths:
        raise FileNotFoundError(f"no CTU-13 .binetflow files found under {path}")
    return paths


def load_ctu13_sample(
    path: Path, *, max_records: int, attack_rate: float, seed: int,
) -> pd.DataFrame:
    """Class reservoirs over Normal/Botnet flows; Background is excluded.

Missing numeric placeholders retain the original zero conversion. Labels must
identify Normal, Botnet or Background; ambiguous/missing labels are rejected.
"""
    capacities = _class_capacities(max_records, attack_rate)
    reservoirs = {0: [], 1: []}
    seen = {0: 0, 1: 0}
    rng = np.random.default_rng(seed)
    for source in _ctu_paths(Path(path)):
        for chunk in pd.read_csv(source, usecols=CTU_COLUMNS, chunksize=200_000, low_memory=False):
            text_labels = chunk["Label"].astype(str)
            normal = text_labels.str.contains("Normal", case=False, regex=False, na=False)
            botnet = text_labels.str.contains("Botnet", case=False, regex=False, na=False)
            background = text_labels.str.contains("Background", case=False, regex=False, na=False)
            if ((normal.astype(int) + botnet.astype(int) + background.astype(int)) != 1).any():
                raise ValueError("malformed CTU label: expected Normal, Botnet or Background")
            keep = text_labels.str.contains("Normal|Botnet", case=False, regex=True, na=False)
            for row in chunk.loc[keep].itertuples(index=False):
                label = int("botnet" in str(row.Label).lower())
                src_bytes = _number(row.SrcBytes)
                total_bytes = _number(row.TotBytes)
                timestamp = float(pd.Timestamp(row.StartTime).timestamp())
                if not np.isfinite(timestamp):
                    raise ValueError("CTU timestamps must be finite")
                record = {
                    "timestamp": timestamp,
                    "src_host": str(row.SrcAddr),
                    "dst_host": str(row.DstAddr),
                    "src_port": _number(row.Sport),
                    "dst_port": _number(row.Dport),
                    "duration": _number(row.Dur),
                    "src_bytes": src_bytes,
                    "dst_bytes": max(0.0, total_bytes - src_bytes),
                    "src_pkts": _number(row.TotPkts),
                    "dst_pkts": 0.0,
                    "proto": str(row.Proto),
                    "service": "-",
                    "state": str(row.State),
                    "history": "-",
                    "source_file": source.name,
                    "label": label,
                }
                _reservoir_add(reservoirs, seen, capacities, record, label, rng)
    for label in (0, 1):
        if len(reservoirs[label]) < capacities[label]:
            raise RuntimeError(
                f"CTU-13 needs {capacities[label]} class-{label} records, "
                f"but only {len(reservoirs[label])} were available"
            )
    frame = pd.DataFrame(reservoirs[0] + reservoirs[1], columns=FLOW_COLUMNS)
    return frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def _signed_bucket(token: str, buckets: int, seed: int) -> tuple[int, float]:
    digest = hashlib.blake2b(f"{seed}|{token}".encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, byteorder="little", signed=False)
    return value % buckets, 1.0 if (value >> 8) & 1 else -1.0


def make_bounded_features(frame: pd.DataFrame, *, feature_dim: int, seed: int) -> np.ndarray:
    if feature_dim < 16:
        raise ValueError("feature_dim must be at least 16")
    _finite(frame[NUMERIC_COLUMNS].to_numpy(float), "numeric features")
    src_bytes = np.maximum(frame["src_bytes"].to_numpy(float), 0.0)
    dst_bytes = np.maximum(frame["dst_bytes"].to_numpy(float), 0.0)
    src_pkts = np.maximum(frame["src_pkts"].to_numpy(float), 0.0)
    dst_pkts = np.maximum(frame["dst_pkts"].to_numpy(float), 0.0)
    numeric = np.column_stack(
        [
            np.log1p(np.maximum(frame["src_port"].to_numpy(float), 0.0)) / np.log1p(65535.0),
            np.log1p(np.maximum(frame["dst_port"].to_numpy(float), 0.0)) / np.log1p(65535.0),
            np.log1p(np.maximum(frame["duration"].to_numpy(float), 0.0)) / np.log1p(86400.0),
            np.log1p(src_bytes) / np.log1p(1e9),
            np.log1p(dst_bytes) / np.log1p(1e9),
            np.log1p(src_bytes + dst_bytes) / np.log1p(2e9),
            np.log1p(src_pkts) / np.log1p(1e7),
            np.log1p(dst_pkts) / np.log1p(1e7),
            np.tanh((src_bytes - dst_bytes) / np.maximum(src_bytes + dst_bytes, 1.0)),
            np.tanh((src_pkts - dst_pkts) / np.maximum(src_pkts + dst_pkts, 1.0)),
        ]
    )
    features = np.zeros((len(frame), feature_dim), dtype=float)
    features[:, : numeric.shape[1]] = np.clip(numeric, -1.0, 1.0)
    buckets = feature_dim - numeric.shape[1]
    categorical = frame[["proto", "service", "state", "history"]].astype(str)
    for row_index, values in enumerate(categorical.itertuples(index=False, name=None)):
        for field_index, value in enumerate(values):
            bucket, sign = _signed_bucket(f"{field_index}:{value}", buckets, seed)
            features[row_index, numeric.shape[1] + bucket] += sign
    return _finite(np.tanh(features), "bounded features")


def flow_frame_to_window(
    frame: pd.DataFrame, *, feature_dim: int, max_outbound: int,
    max_inbound: int, feature_seed: int,
) -> DirectedSecurityWindow:
    labels = _binary_labels(frame["label"])
    _finite(frame["timestamp"].to_numpy(float), "timestamps")
    hosts = sorted(set(frame["src_host"].astype(str)) | set(frame["dst_host"].astype(str)))
    host_to_id = {host: index for index, host in enumerate(hosts)}
    return DirectedSecurityWindow(
        n_hosts=len(hosts),
        src=frame["src_host"].astype(str).map(host_to_id).to_numpy(int),
        dst=frame["dst_host"].astype(str).map(host_to_id).to_numpy(int),
        features=make_bounded_features(frame, feature_dim=feature_dim, seed=feature_seed),
        labels=labels,
        max_outbound=max_outbound,
        max_inbound=max_inbound,
    )


def chronological_split(
    frame: pd.DataFrame, *, protocol: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    timestamps = _finite(frame["timestamp"].to_numpy(float), "timestamps")
    labels = _binary_labels(frame["label"])
    if protocol == "temporal":
        ordered = np.argsort(timestamps, kind="mergesort")
        train_end = max(1, int(0.60 * len(ordered)))
        val_end = max(train_end + 1, int(0.80 * len(ordered)))
        return ordered[:train_end], ordered[train_end:val_end], ordered[val_end:]
    if protocol != "temporal_stratified":
        raise ValueError("protocol must be temporal or temporal_stratified")
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for label in (0, 1):
        selected = np.flatnonzero(labels == label)
        selected = selected[np.argsort(timestamps[selected], kind="mergesort")]
        train_end = max(1, int(0.60 * len(selected)))
        val_end = max(train_end + 1, int(0.80 * len(selected)))
        train_parts.append(selected[:train_end])
        val_parts.append(selected[train_end:val_end])
        test_parts.append(selected[val_end:])
    return np.concatenate(train_parts), np.concatenate(val_parts), np.concatenate(test_parts)


def enforce_endpoint_caps(
    window: DirectedSecurityWindow, event_idx: np.ndarray, timestamps: np.ndarray,
) -> np.ndarray:
    timestamps = _finite(timestamps, "timestamps")
    outbound = np.zeros(window.n_hosts, dtype=int)
    inbound = np.zeros(window.n_hosts, dtype=int)
    kept: list[int] = []
    ordered = np.asarray(event_idx, dtype=int)
    ordered = ordered[np.argsort(timestamps[ordered], kind="mergesort")]
    for event in ordered:
        source = int(window.src[event])
        destination = int(window.dst[event])
        if outbound[source] >= window.max_outbound or inbound[destination] >= window.max_inbound:
            continue
        kept.append(int(event))
        outbound[source] += 1
        inbound[destination] += 1
    if not kept:
        raise RuntimeError("endpoint caps removed every training event")
    return np.asarray(kept, dtype=int)


def strict_indices(timestamps, durations):
    """Frozen 60/80 time cutoffs, strict interval purge, original row indices."""
    t = np.asarray(timestamps, dtype=float)
    durations = np.asarray(durations, dtype=float)
    if t.ndim != 1 or durations.shape != t.shape:
        raise ValueError("Invalid time/duration input: expected equal-length vectors")
    if len(t) < 3 or not np.isfinite(t).all() or not np.isfinite(durations).all():
        raise ValueError("Invalid time/duration input")
    order = np.argsort(t, kind="stable")
    a, b = t[order[int(.6*len(t))]], t[order[int(.8*len(t))]]
    end = t + np.maximum(durations, 0)
    raw_train, raw_val = (t < a), (t >= a) & (t < b)
    train = np.flatnonzero(raw_train & (end < a))
    val = np.flatnonzero(raw_val & (end < b))
    test = np.flatnonzero(t >= b)
    return train, val, test, dict(cutoff60=float(a), cutoff80=float(b),
        purged_train=int(raw_train.sum()-len(train)), purged_validation=int(raw_val.sum()-len(val)))
