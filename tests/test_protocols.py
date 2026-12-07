import json
import numpy as np
import pytest

from deltacode.codenet import Groups
from deltacode.pbs import read_plan, receipt_valid, atomic_json, file_digest
from deltacode.selection import CompactBasis


def test_normalization_groups_are_transitive():
    groups = Groups()
    groups.union("a", "c")
    groups.union("c", "b")
    assert groups.find("a") == groups.find("b") == groups.find("c")


def test_selection_ignores_outcomes_and_does_not_refit_at_transform():
    train = [[1, 2, 4, 1], [2, 4, 3, 1], [4, 8, 4, 1]]
    selector = CompactBasis(budget=2).fit(train, [0, 0, 1])
    assert selector.selected_ == [0, 2]
    np.testing.assert_equal(selector.transform([[10, 2, 18, 100]]), [[10, 18]])
    assert selector.audit_[1] == (1, "redundant", 0)


def test_gpu_plan_rejects_oversized_reservations(tmp_path):
    path = tmp_path / "plan.json"
    stage = dict(name="gpu", kind="gpu", gpus=3, cpus=1, wall_hours=2,
                 outputs=["results/out"], command=["true"])
    path.write_text(json.dumps(dict(revision="test", stages=[stage])))
    with pytest.raises(ValueError, match="GPU allocation"):
        read_plan(path)


def test_receipt_detects_corrupt_output(tmp_path, monkeypatch):
    import deltacode.pbs as pbs
    monkeypatch.setattr(pbs, "ROOT", tmp_path)
    monkeypatch.setattr(pbs, "STATE", tmp_path)
    result = tmp_path / "out"
    result.write_text("valid")
    atomic_json(tmp_path / "test.receipt.json", {"id": "test", "outputs": {"out": file_digest(result)}})
    stage = {"id": "test", "outputs": ["out"]}
    assert receipt_valid(stage)
    result.write_text("stale")
    assert not receipt_valid(stage)


def test_gpu_capacity_requires_single_node_fit(monkeypatch):
    from deltacode import pbs
    nodes = {
        "a": {"state": "free", "resources_available": {"Qlist": "gpuq", "ngpus": 2, "ncpus": 8},
              "resources_assigned": {"ngpus": 1, "ncpus": 4}},
        "b": {"state": "down", "resources_available": {"Qlist": "gpuq", "ngpus": 2, "ncpus": 8}},
    }
    monkeypatch.setattr(pbs, "command", lambda *args: json.dumps({"nodes": nodes}))
    capacity = pbs.available_gpu_nodes()
    assert pbs.eligible_gpu_node({"gpus": 1, "cpus": 3}, capacity) == {"gpus": 1, "cpus": 4}
    assert pbs.eligible_gpu_node({"gpus": 2, "cpus": 3}, capacity) is None
