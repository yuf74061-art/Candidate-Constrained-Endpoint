from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cc_egr.data import DirectedSecurityWindow
from cc_egr.run import IntegrityError, execute_job, freeze_output, main, sha


def example():
    rng = np.random.default_rng(2)
    n = 200
    window = DirectedSecurityWindow(10, np.arange(n) % 10, (np.arange(n) + 1) % 10,
                                    rng.normal(size=(n, 32)), (np.arange(n) % 10 == 0).astype(int), 256, 256)
    scene = dict(data_id="toy", family="toy", raw_shard=2, scene_ordinal=0,
                 source_sha256="source", split_sha256="split")
    return scene, window, np.arange(120), np.arange(160, n)


def test_job_resumes_without_new_release_and_rejects_tampering(tmp_path, monkeypatch):
    scene, window, train, test = example()
    args = (tmp_path, "unsw-main", scene, window, train, test, 4, 0, "manifest")
    assert execute_job(*args) == "DONE"
    folder = tmp_path / "jobs/toy__eps4__seed00"
    before = sha(folder / "release.npz")
    monkeypatch.setattr("cc_egr.run.make_release", lambda *a, **k: pytest.fail("Unexpected new release"))
    assert execute_job(*args) == "SKIP"
    assert execute_job(*args, sensitivity=True) == "DONE"
    assert sha(folder / "release.npz") == before
    assert execute_job(*args, sensitivity=True) == "SKIP"
    rows = pd.read_csv(folder / "runs.csv")
    assert len(rows) == 5
    assert len(pd.read_csv(folder / "shuffles.csv")) == 10
    with (folder / "release.npz").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(IntegrityError, match="artifact changed"):
        execute_job(*args)


def test_output_environment_is_frozen(tmp_path, monkeypatch):
    token = freeze_output(tmp_path, "unsw-main")
    assert token == freeze_output(tmp_path, "unsw-main")
    with pytest.raises(IntegrityError):
        freeze_output(tmp_path, "unsw-temporal")


def test_runner_continues_after_normal_failure(tmp_path, monkeypatch):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    scene, window, train, test = example()
    (prepared / "manifest.json").write_text(json.dumps({"dataset": "unsw", "scenes": [scene]}))
    scene["status"] = "ELIGIBLE"
    monkeypatch.setattr("cc_egr.run.load_scene", lambda *a: (scene, window, train, test))
    calls = []

    def job(*args, **kwargs):
        calls.append(args[7])
        if args[7] == 0:
            raise RuntimeError("simulated failure")
        return "DONE"

    monkeypatch.setattr("cc_egr.run.execute_job", job)
    out = tmp_path / "out"
    result = main(["--protocol", "unsw-main", "--prepared", str(prepared), "--output", str(out),
                   "--epsilons", "4", "--seeds", "0", "1"])
    assert result == 1
    assert calls == [0, 1]
    assert len(pd.read_csv(out / "failures.csv")) == 1
    status = json.loads((out / "status.json").read_text())
    assert status["state"] == "INCOMPLETE"
    assert status["completed"] == status["failed"] == 1


def test_prepared_ctu_preserves_in_memory_feature_values(tmp_path):
    from cc_egr.data import flow_frame_to_window
    from cc_egr.run import load_scene

    n = 120
    frame = pd.DataFrame({
        "timestamp": np.arange(n, dtype=float), "src_host": "host-a", "dst_host": "host-b",
        "src_port": 80, "dst_port": 443, "duration": .1,
        "src_bytes": 2870.9345855554197, "dst_bytes": .12000000000000001,
        "src_pkts": 10., "dst_pkts": 5., "proto": "tcp", "service": "-",
        "state": "CON", "history": "-", "label": (np.arange(n) % 10 == 0).astype(int),
    })
    path = tmp_path / "ctu.csv"
    frame.to_csv(path, index=False)
    scene = dict(data_id="ctu13_s01", family="ctu13", raw_shard=1, scene_ordinal=1,
                 file="ctu.csv", sha256=sha(path))
    _, recovered, _, _ = load_scene(tmp_path, scene, "ctu-temporal")
    direct = flow_frame_to_window(frame, feature_dim=32, max_outbound=256,
                                  max_inbound=256, feature_seed=2718)
    np.testing.assert_array_equal(recovered.features, direct.features)
