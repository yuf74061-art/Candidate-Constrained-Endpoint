"""Portable synthetic fixtures only: no raw datasets or real host addresses."""
from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cc_egr import data
from cc_egr import prepare as prep


def flow_frame(n=12):
    return pd.DataFrame({
        "timestamp": np.arange(n, dtype=float),
        "src_host": ["host-c", "host-a", "host-b"] * (n // 3),
        "dst_host": ["host-a", "host-b", "host-a"] * (n // 3),
        "src_port": np.arange(n) * 10.0,
        "dst_port": 443.0,
        "duration": np.arange(n) / 4.0,
        "src_bytes": np.arange(n) * 11.0,
        "dst_bytes": np.arange(n)[::-1] * 7.0,
        "src_pkts": np.arange(n) + 1.0,
        "dst_pkts": 0.0,
        "proto": "tcp", "service": "-", "state": "CON", "history": "-",
        "source_file": "synthetic.csv", "label": [0, 1] * (n // 2),
    }, columns=data.FLOW_COLUMNS)


def window(frame):
    return data.flow_frame_to_window(frame, feature_dim=32, max_outbound=2,
                                     max_inbound=3, feature_seed=2718)


def write_unsw(path, shard):
    rows = []
    families = list(prep.EXPECTED_ATTACKS[shard])
    for i in range(600):
        record = dict.fromkeys(prep.UNSW_COLUMNS, 0)
        record.update(srcip="host-a" if i % 2 else "host-c", dstip="host-b",
                      sport="0x0050" if i % 3 else "80", dsport=443,
                      proto="tcp", state="CON", dur=(i % 17) * .125,
                      sbytes=i * 3, dbytes=i % 7, spkts=i % 5, dpkts=1,
                      service="NA" if i % 2 else "-", stime=1700000000 + (i * 7) % 91,
                      attack_cat=families[(i // 11) % len(families)] if i % 11 == 0 else "",
                      label=int(i % 11 == 0))
        rows.append(record)
    frame = pd.DataFrame(rows, columns=prep.UNSW_COLUMNS)
    frame.to_csv(path, header=False, index=False, encoding="utf-8-sig")
    return frame


@pytest.fixture
def unsw_sources(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(prep, "MAX_RECORDS", 20)
    for shard in (2, 3, 4):
        path = raw / f"UNSW-NB15_{shard}.csv"
        frame = write_unsw(path, shard)
        monkeypatch.setitem(prep.RAW_SHA256, shard, prep.sha256(path))
        monkeypatch.setitem(prep.EXPECTED_ROWS, shard, len(frame))
        monkeypatch.setitem(prep.EXPECTED_BENIGN, shard, int(frame.label.eq(0).sum()))
        attacks = frame.loc[frame.label.eq(1), "attack_cat"].value_counts().to_dict()
        monkeypatch.setitem(prep.EXPECTED_ATTACKS, shard, attacks)
    return raw


def write_ctu(path):
    rows = []
    for i in range(180):
        label = "Background" if i % 9 == 0 else "Botnet" if i % 3 == 0 else "Normal"
        rows.append(dict(StartTime=str(pd.Timestamp("2011-01-01") + pd.Timedelta(seconds=(i * 7) % 61)),
                         Dur=(i % 17) * .125, Proto="tcp", SrcAddr="host-a",
                         Sport="0x0050" if i % 2 else "-", DstAddr="host-b", Dport=443,
                         State="CON", TotPkts=i + 1, TotBytes=i * 11, SrcBytes=i * 7,
                         Label="flow=" + label))
    frame = pd.DataFrame(rows, columns=data.CTU_COLUMNS)
    frame.to_csv(path, index=False)
    return frame


def test_frozen_constants():
    assert prep.RAW_SHA256 == {
        2: "6130ad02873cc6069ae695cf2844f2e8c2e9a9a1b7532dd82ab8f202757cacf8",
        3: "ae990a96c3dfcd425ce2801aadb1727a34d5e0ae6d8215dbcdae60dedfaef640",
        4: "cdf563692d51d405541dd659ddcdad9fa01f001f05fe9fc4b67f00ca12fbc96a",
    }
    assert prep.EXPECTED_ROWS == {2: 700001, 3: 700001, 4: 440044}
    assert prep.EXPECTED_BENIGN == {2: 647252, 3: 542576, 4: 351150}
    for shard in (2, 3, 4):
        assert prep.EXPECTED_BENIGN[shard] + sum(prep.EXPECTED_ATTACKS[shard].values()) == prep.EXPECTED_ROWS[shard]
    assert prep.SELECTION_SEEDS == {2: 1729, 3: 1729, 4: 1729}
    assert prep.FAMILIES[2] == prep.FAMILIES[4] == (
        "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode")
    assert prep.FAMILIES[3] == (*prep.FAMILIES[2], "Worms")
    assert prep.CTU_SAMPLE_N == {s: 630 if s == 7 else 3020 if s == 11 else 4000 for s in range(1, 14)}
    assert prep.scene_capacity(370) == (3330, 370)
    assert prep.scene_capacity(593) == (3600, 400)
    assert prep.scene_capacity(67) == (603, 67)


def test_ctu_prepared_csv_roundtrip_preserves_floats(tmp_path):
    frame = flow_frame()
    frame["src_bytes"] = 2870.9345855554197
    frame["dst_bytes"] = .12000000000000001
    path = tmp_path / "ctu13_s01.csv"
    frame.to_csv(path, index=False)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "dataset": "ctu", "scenes": [{"data_id": "ctu13_s01", "file": path.name,
                                       "sha256": prep.sha256(path)}],
    }))
    recovered = prep.load_scene(tmp_path, "ctu13_s01")
    np.testing.assert_array_equal(frame[data.NUMERIC_COLUMNS].to_numpy(float),
                                  recovered[data.NUMERIC_COLUMNS].to_numpy(float))


def test_window_mapping_subset_and_ducktyping():
    frame = flow_frame()
    w = window(frame)
    assert isinstance(w, data.DirectedSecurityWindow)
    assert (w.n_hosts, w.n_events, w.incident_bound) == (3, 12, 5)
    np.testing.assert_array_equal(w.src, [2, 0, 1] * 4)
    np.testing.assert_array_equal(w.dst, [0, 1, 0] * 4)
    np.testing.assert_array_equal(w.subset(np.array([4, 1])).features, w.features[[4, 1]])
    assert w.without_host(0).n_events == 0
    assert w.without_host(0).n_hosts == 3
    with pytest.raises(FrozenInstanceError):
        w.n_hosts = 2
    duck = SimpleNamespace(n_hosts=w.n_hosts, src=w.src, dst=w.dst,
                           max_outbound=w.max_outbound, max_inbound=w.max_inbound)
    kept = data.enforce_endpoint_caps(duck, np.arange(12), frame.timestamp.to_numpy())
    np.testing.assert_array_equal(kept, [0, 1, 2, 3, 4])


def test_bounded_feature_values_and_no_mutation():
    frame = flow_frame()
    saved = frame.copy(deep=True)
    x = data.make_bounded_features(frame, feature_dim=32, seed=2718)
    assert x.shape == (12, 32)
    assert np.isfinite(x).all() and (np.abs(x) < 1).all()
    expected_numeric = np.array([
        0, np.log1p(443) / np.log1p(65535), 0, 0,
        np.log1p(77) / np.log1p(1e9), np.log1p(77) / np.log1p(2e9),
        np.log1p(1) / np.log1p(1e7), 0, np.tanh(-1), np.tanh(1),
    ])
    np.testing.assert_array_equal(x[0, :10], np.tanh(expected_numeric))
    expected_categorical = np.zeros(22)
    expected_categorical[[3, 4, 11, 18]] = np.tanh(1.)
    np.testing.assert_array_equal(x[0, 10:], expected_categorical)
    pd.testing.assert_frame_equal(saved, frame)
    np.testing.assert_array_equal(x, window(frame).features)
    with pytest.raises(ValueError, match="at least 16"):
        data.make_bounded_features(frame, feature_dim=15, seed=2718)


@pytest.mark.parametrize("label", [.5, 2, -1, np.nan, np.inf, "bad"])
def test_bad_labels_are_not_truncated_or_dropped(label):
    frame = flow_frame().astype({"label": object})
    frame.loc[0, "label"] = label
    with pytest.raises((ValueError, TypeError)):
        window(frame)
    with pytest.raises((ValueError, TypeError)):
        data.chronological_split(frame, protocol="temporal_stratified")


@pytest.mark.parametrize("column", ["timestamp", *data.NUMERIC_COLUMNS])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_flow_fields(column, bad):
    frame = flow_frame()
    frame.loc[0, column] = bad
    with pytest.raises(ValueError, match="finite"):
        window(frame)


def test_chronological_splits_keep_original_order_and_small_inputs():
    frame = pd.DataFrame({"timestamp": [5, 0, 0, 4, 3, 2, 1, 6, 8, 7], "label": [0, 1] * 5})
    temporal = data.chronological_split(frame, protocol="temporal")
    stratified = data.chronological_split(frame, protocol="temporal_stratified")
    for actual, expected in zip(temporal, ([1, 2, 6, 5, 4, 3], [0, 7], [9, 8])):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(stratified, ([2, 6, 4, 1, 5, 3], [0, 7], [8, 9])):
        np.testing.assert_array_equal(actual, expected)
    for n in (0, 1, 2):
        split = data.chronological_split(frame.iloc[:n], protocol="temporal_stratified")
        np.testing.assert_array_equal(np.sort(np.concatenate(split)), np.arange(n))
    with pytest.raises(ValueError, match="protocol"):
        data.chronological_split(frame, protocol="random")


def test_strict_cutoffs_purge_ties_and_negative_durations():
    t = np.array([8, 0, 6, 1, 5, 3, 6, 9, 7, 2], dtype=float)
    durations = np.array([100, 0, 2, -5, 1, 0, 0, 0, 0, 4], dtype=float)
    train, val, test, meta = data.strict_indices(t, durations)
    np.testing.assert_array_equal(train, [1, 3, 5])
    np.testing.assert_array_equal(val, [6, 8])
    np.testing.assert_array_equal(test, [0, 7])
    assert meta == dict(cutoff60=6., cutoff80=8., purged_train=2, purged_validation=1)
    assert np.max(t[train] + np.maximum(durations[train], 0)) < np.min(t[val])
    assert np.max(t[val] + np.maximum(durations[val], 0)) < np.min(t[test])
    train, val, test, meta = data.strict_indices(np.ones(5), np.zeros(5))
    assert len(train) == len(val) == 0
    np.testing.assert_array_equal(test, np.arange(5))


@pytest.mark.parametrize("t,d", [([1, 2], [0, 0]), ([0, 1, np.nan], [0, 0, 0]),
                                 ([0, 1, 2], [0, np.inf, 0]), ([0, 1, 2], [0]),
                                 ([[0, 1, 2]], [[0, 0, 0]])])
def test_strict_rejects_invalid_inputs(t, d):
    with pytest.raises(ValueError, match="Invalid time/duration"):
        data.strict_indices(t, d)


def test_caps_stable_ties_and_empty_error():
    w = SimpleNamespace(n_hosts=3, src=np.array([0, 0, 1, 2]), dst=np.array([2, 1, 2, 0]),
                        max_outbound=1, max_inbound=1)
    np.testing.assert_array_equal(data.enforce_endpoint_caps(w, np.array([1, 0, 2, 3]), np.zeros(4)), [1, 2, 3])
    with pytest.raises(RuntimeError, match="every training event"):
        data.enforce_endpoint_caps(w, np.array([], dtype=int), np.zeros(4))
    with pytest.raises(ValueError, match="finite"):
        data.enforce_endpoint_caps(w, np.arange(4), np.full(4, np.nan))


def test_unsw_sampling_serialization_and_reread(unsw_sources, tmp_path):
    out = tmp_path / "prepared"
    manifest = prep.prepare_unsw(unsw_sources, out)
    assert manifest["complete"] is True and manifest["dataset"] == "unsw"
    assert len(manifest["scenes"]) == 25
    all_ids = {2: set(), 3: set(), 4: set()}
    digests = {s: hashlib.sha256() for s in (2, 3, 4)}
    for scene in manifest["scenes"]:
        shard = scene["raw_shard"]
        family = prep.FAMILIES[shard][scene["scene_ordinal"]]
        assert scene["data_id"] == f"unsw_nb15_s{shard}_{family.lower()}"
        assert scene["raw_file"] == f"UNSW-NB15_{shard}.csv"
        assert scene["raw_sha256"] == prep.sha256(unsw_sources / scene["raw_file"])
        frame = pd.read_csv(out / scene["file"])
        digests[shard].update((out / scene["file"]).read_bytes().replace(b"\r\n", b"\n"))
        assert list(frame.columns) == ["raw_row_id", *data.FLOW_COLUMNS]
        assert frame.label.value_counts().to_dict() == {0: 18, 1: 2}
        assert frame.timestamp.is_monotonic_increasing
        pd.testing.assert_frame_equal(frame, frame.sort_values(["timestamp", "raw_row_id"]).reset_index(drop=True))
        ids = set(frame.raw_row_id)
        assert not (all_ids[shard] & ids)
        all_ids[shard].update(ids)
        pd.testing.assert_frame_equal(prep.load_scene(out, scene["data_id"]), frame[data.FLOW_COLUMNS])
        assert frame.service.isna().any()
        assert set(frame.src_port) <= {0., 80.}
        assert np.isfinite(window(frame).features).all()
    # Captured from the three unmodified legacy adapters on write_unsw's fixture.
    assert {s: h.hexdigest() for s, h in digests.items()} == {
        2: "ad2333df5724706da175acd07a42cef49d0dc36cecec8363586348d840faaf5d",
        3: "f81c45211aac6fed23edf32b9af507862970c1c5658b91dfcd21a32a0be0d8ac",
        4: "54eb24b417390555f5e771fe5d71ce6daacc124bc97382ab516c51b940db499a",
    }
    assert str(tmp_path) not in json.dumps(manifest)


def test_partial_shards_extend_without_overwriting_and_match_all(unsw_sources, tmp_path):
    out = tmp_path / "partial"
    first = prep.prepare_unsw(unsw_sources, out, shard=4)
    assert first["prepared_shards"] == [4] and not first["complete"]
    frozen = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir() if p.suffix == ".csv"}
    second = prep.prepare_unsw(unsw_sources, out, shard=2)
    assert second["prepared_shards"] == [2, 4] and not second["complete"]
    final = prep.prepare_unsw(unsw_sources, out, shard=3)
    for name, (payload, mtime) in frozen.items():
        assert (out / name).read_bytes() == payload
        assert (out / name).stat().st_mtime_ns == mtime
    other = tmp_path / "all"
    assert prep.prepare_unsw(unsw_sources, other) == final
    manifest_bytes = (out / "manifest.json").read_bytes()
    mtime = (out / "manifest.json").stat().st_mtime_ns
    assert prep.prepare_unsw(unsw_sources, out, shard=2) == final
    assert (out / "manifest.json").read_bytes() == manifest_bytes
    assert (out / "manifest.json").stat().st_mtime_ns == mtime


def test_selected_shard_does_not_require_unprepared_raws(unsw_sources, tmp_path):
    (unsw_sources / "UNSW-NB15_3.csv").unlink()
    (unsw_sources / "UNSW-NB15_4.csv").unlink()
    result = prep.prepare_unsw(unsw_sources, tmp_path / "out", shard=2)
    assert len(result["scenes"]) == 8 and not result["complete"]


def test_raw_hash_is_checked_before_any_parsing(tmp_path, monkeypatch):
    (tmp_path / "UNSW-NB15_2.csv").write_text("synthetic", encoding="ascii")
    def forbidden(*args, **kwargs):
        pytest.fail("parsed before checking frozen checksum")
    monkeypatch.setattr(prep, "_chunks", forbidden)
    with pytest.raises(RuntimeError, match="checksum"):
        prep.prepare_unsw(tmp_path, tmp_path / "out", shard=2)
    assert not list((tmp_path / "out").iterdir())


@pytest.mark.parametrize("change", ["raw", "prepared", "missing_raw", "missing_prepared"])
def test_resume_checks_every_existing_shard(unsw_sources, tmp_path, change):
    out = tmp_path / "out"
    manifest = prep.prepare_unsw(unsw_sources, out, shard=4)
    previous = (out / "manifest.json").read_bytes()
    target = (unsw_sources / "UNSW-NB15_4.csv" if "raw" in change else out / manifest["scenes"][0]["file"])
    if change.startswith("missing"):
        target.unlink()
    else:
        with target.open("ab") as handle:
            handle.write(b"changed")
    with pytest.raises((RuntimeError, FileNotFoundError)):
        prep.prepare_unsw(unsw_sources, out, shard=2)
    assert (out / "manifest.json").read_bytes() == previous
    assert not list(out.glob("unsw_nb15_s2_*.csv"))


@pytest.mark.parametrize("key,value", [("file", "../escape.csv"), ("data_id", "wrong"),
                                       ("family", "wrong"), ("scene_ordinal", 9),
                                       ("raw_shard", 3), ("rows", 5), ("raw_sha256", "wrong")])
def test_resume_rejects_scene_manifest_edits(unsw_sources, tmp_path, key, value):
    out = tmp_path / "out"
    manifest = prep.prepare_unsw(unsw_sources, out, shard=2)
    manifest["scenes"][0][key] = value
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest"):
        prep.prepare_unsw(unsw_sources, out, shard=2)


@pytest.mark.parametrize("change", ["drop", "duplicate", "reorder", "complete", "seed", "dataset"])
def test_resume_rejects_inventory_edits(unsw_sources, tmp_path, change):
    out = tmp_path / "out"
    manifest = prep.prepare_unsw(unsw_sources, out, shard=2)
    if change == "drop":
        manifest["scenes"].pop()
    elif change == "duplicate":
        manifest["scenes"][1] = manifest["scenes"][0]
    elif change == "reorder":
        manifest["scenes"].reverse()
    elif change == "complete":
        manifest["complete"] = True
    elif change == "seed":
        manifest["raw_sources"][0]["selection_seed"] += 1
    else:
        manifest["dataset"] = "ctu"
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest"):
        prep.prepare_unsw(unsw_sources, out, shard=2)


def test_orphan_data_is_not_overwritten(unsw_sources, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    orphan = out / "unsw_nb15_s2_analysis.csv"
    orphan.write_text("leave this alone", encoding="ascii")
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        prep.prepare_unsw(unsw_sources, out, shard=2)
    assert orphan.read_text() == "leave this alone"
    assert not (out / "manifest.json").exists()


def test_failed_addition_preserves_existing_manifest(unsw_sources, tmp_path, monkeypatch):
    out = tmp_path / "out"
    prep.prepare_unsw(unsw_sources, out, shard=4)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    original = prep._unsw_frames
    def failing(path, shard):
        if shard == 3:
            raise RuntimeError("synthetic failure")
        yield from original(path, shard)
    monkeypatch.setattr(prep, "_unsw_frames", failing)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        prep.prepare_unsw(unsw_sources, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_manifest_publication_failure_rolls_back_only_new_files(unsw_sources, tmp_path, monkeypatch):
    out = tmp_path / "out"
    prep.prepare_unsw(unsw_sources, out, shard=4)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    original = Path.replace
    def failing(path, target):
        if target == out / "manifest.json":
            raise OSError("synthetic publication failure")
        return original(path, target)
    monkeypatch.setattr(Path, "replace", failing)
    with pytest.raises(OSError, match="publication failure"):
        prep.prepare_unsw(unsw_sources, out, shard=2)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_raw_change_during_streaming_is_not_published(unsw_sources, tmp_path, monkeypatch):
    out = tmp_path / "out"
    original = prep._unsw_frames
    def changing(path, shard):
        yield from original(path, shard)
        with path.open("ab") as handle:
            handle.write(b"\n")
    monkeypatch.setattr(prep, "_unsw_frames", changing)
    with pytest.raises(RuntimeError, match="changed during preparation"):
        prep.prepare_unsw(unsw_sources, out, shard=2)
    assert not list(out.iterdir())


def test_source_counts_and_families_remain_frozen(unsw_sources, tmp_path, monkeypatch):
    monkeypatch.setitem(prep.EXPECTED_ROWS, 2, 999)
    with pytest.raises(RuntimeError, match="Unexpected UNSW-NB15 counts"):
        prep.prepare_unsw(unsw_sources, tmp_path / "out", shard=2)
    assert not list((tmp_path / "out").iterdir())


def test_existing_lock_is_not_removed_or_ignored(unsw_sources, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    lock = out / ".prepare.lock"
    lock.write_text("another preparation", encoding="ascii")
    with pytest.raises(RuntimeError, match="lock exists"):
        prep.prepare_unsw(unsw_sources, out, shard=2)
    assert lock.read_text() == "another preparation"
    assert not (out / "manifest.json").exists()


@pytest.mark.parametrize("column,value", [("label", .5), ("label", 2), ("label", np.nan),
                                          ("dur", np.inf), ("stime", np.nan)])
def test_bad_unsw_source_fields(unsw_sources, tmp_path, monkeypatch, column, value):
    path = unsw_sources / "UNSW-NB15_2.csv"
    frame = pd.read_csv(path, header=None, names=prep.UNSW_COLUMNS)
    frame[column] = frame[column].astype(float)
    frame.loc[0, column] = value
    frame.to_csv(path, index=False, header=False)
    monkeypatch.setitem(prep.RAW_SHA256, 2, prep.sha256(path))
    with pytest.raises(ValueError):
        prep.prepare_unsw(unsw_sources, tmp_path / "out", shard=2)
    assert not list((tmp_path / "out").iterdir())


def test_ctu_loader_determinism_columns_and_conversion(tmp_path):
    path = tmp_path / "synthetic.binetflow"
    write_ctu(path)
    frame = data.load_ctu13_sample(path, max_records=20, attack_rate=.1, seed=1729)
    assert list(frame.columns) == data.FLOW_COLUMNS
    assert frame.label.value_counts().to_dict() == {0: 18, 1: 2}
    assert frame.timestamp.is_monotonic_increasing
    assert set(frame.src_port) == {0., 80.}
    assert set(frame.source_file) == {"synthetic.binetflow"}
    np.testing.assert_array_equal(frame.dst_bytes, frame.src_bytes / 7 * 4)
    # Captured from the unchanged legacy CTU loader on write_ctu's fixture.
    payload = frame.to_csv(index=False).replace("\r\n", "\n").encode()
    assert hashlib.sha256(payload).hexdigest() == "dc2caa66818e0d633064dffa025a3fe2bfefeccdb24bc388f5f27d96498d56eb"
    pd.testing.assert_frame_equal(frame, data.load_ctu13_sample(tmp_path, max_records=20, attack_rate=.1, seed=1729))
    assert not frame.equals(data.load_ctu13_sample(path, max_records=20, attack_rate=.1, seed=1730))


@pytest.mark.parametrize("column,value", [("Label", "bad"), ("Label", "Normal-Botnet"),
                                          ("Label", np.nan), ("Dur", np.inf), ("StartTime", "NaT")])
def test_ctu_invalid_fields(tmp_path, column, value):
    path = tmp_path / "synthetic.binetflow"
    frame = write_ctu(path)
    frame.loc[1, column] = value
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        data.load_ctu13_sample(path, max_records=20, attack_rate=.1, seed=1729)


def test_ctu_missing_and_insufficient_sources(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_ctu13_sample(tmp_path, max_records=20, attack_rate=.1, seed=1729)
    path = tmp_path / "synthetic.binetflow"
    frame = write_ctu(path)
    frame.loc[frame.Label.str.contains("Normal")].to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="class-1"):
        data.load_ctu13_sample(path, max_records=20, attack_rate=.1, seed=1729)
    for count, rate in [(19, .1), (20, 0), (20, 1), (20, np.nan)]:
        with pytest.raises(ValueError):
            data.load_ctu13_sample(path, max_records=count, attack_rate=rate, seed=1729)


def test_ctu_dataset_layout_and_resume(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    for s in range(1, 14):
        folder = raw / str(s)
        folder.mkdir(parents=True)
        write_ctu(folder / "synthetic.binetflow")
        monkeypatch.setitem(prep.CTU_SAMPLE_N, s, 20)
    manifest = prep.prepare_ctu(raw, out)
    assert manifest["dataset"] == "ctu" and manifest["complete"] is True
    for ordinal, scene in enumerate(manifest["scenes"], 1):
        assert scene["data_id"] == f"ctu13_s{ordinal:02d}"
        assert scene["raw_shard"] == scene["scene_ordinal"] == ordinal
        assert scene["family"] == "ctu13"
        assert scene["raw_file"] == f"{ordinal}/synthetic.binetflow"
        actual = pd.read_csv(out / scene["file"])
        assert list(actual) == data.FLOW_COLUMNS
        source = raw / scene["raw_file"]
        expected = data.load_ctu13_sample(source, max_records=20, attack_rate=.1, seed=1729)
        assert (out / scene["file"]).read_bytes() == expected.to_csv(index=False).encode()
    assert str(tmp_path) not in json.dumps(manifest)
    assert prep.prepare_ctu(raw, out) == manifest
    with (raw / "13" / "synthetic.binetflow").open("a") as handle:
        handle.write("\n")
    with pytest.raises(RuntimeError, match="raw source checksum"):
        prep.prepare_ctu(raw, out)


def test_ctu_layout_requires_one_file_per_scenario(tmp_path):
    with pytest.raises(RuntimeError, match="exactly one"):
        prep.prepare_ctu(tmp_path, tmp_path / "out")
    folder = tmp_path / "1"
    folder.mkdir()
    write_ctu(folder / "one.binetflow")
    write_ctu(folder / "two.binetflow")
    with pytest.raises(RuntimeError, match="exactly one"):
        prep.prepare_ctu(tmp_path, tmp_path / "out")


def test_cli_shard_and_help(unsw_sources, tmp_path, capsys):
    prep.main(["--dataset", "unsw", "--raw-root", str(unsw_sources),
               "--output", str(tmp_path / "out"), "--shard", "2"])
    assert json.loads(capsys.readouterr().out)["prepared_shards"] == [2]
    with pytest.raises(SystemExit) as error:
        prep.main(["--help"])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert "UNSW-NB15_{2,3,4}.csv" in help_text and ".binetflow" in help_text
    with pytest.raises(SystemExit) as error:
        prep.main(["--dataset", "ctu", "--raw-root", str(unsw_sources),
                   "--output", str(tmp_path / "ctu"), "--shard", "2"])
    assert error.value.code == 2
