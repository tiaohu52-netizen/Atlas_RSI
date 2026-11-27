from itertools import combinations
from types import SimpleNamespace

import pytest

from atlas_runtime.forward_cache_plan import plan_workload, select_records
from atlas_runtime.forward_observe import run_observation


def _brute_force(inventory, workload, repeats, budget):
    evaluated = set()
    for count in range(len(inventory) + 1):
        for selection in map(set, combinations(inventory, count)):
            sizes = {}
            payload_bytes = 0
            for key in selection:
                sizes.update(inventory[key]["blobs"])
                payload_bytes += inventory[key]["index_bytes"]
            total = sum(sizes.values()) + payload_bytes
            if total > budget:
                continue
            forwards = 0
            for key, groups in workload.items():
                if groups is None or any(all(choice - selection for choice in choices) for choices in groups):
                    forwards += repeats[key]
            evaluated.add((total, forwards))
    return {point for point in evaluated if not any(
        other != point and other[0] <= point[0] and other[1] <= point[1] for other in evaluated)}


@pytest.mark.parametrize("budget", [0, 35, 85, 110, 180])
def test_shared_blob_frontier_matches_independent_enumeration(budget):
    inventory = {name: {"index_bytes": size, "blobs": blobs} for name, size, blobs in [
        ("a", 7, {}), ("b", 9, {}), ("raw_a", 5, {"shared": 80}), ("raw_b", 6, {"shared": 80}),
        ("rank_a", 20, {}), ("rank_b", 25, {})]}
    workload = {"rank": [[{"a", "rank_a"}, {"a", "raw_a"}]],
                "both exact": [[{"a", "raw_a"}], [{"b", "raw_b"}]],
                "rank b": [[{"b", "rank_b"}, {"b", "raw_b"}]], "absent": None}
    repeats = {"rank": 5, "both exact": 2, "rank b": 3, "absent": 7}
    plan = select_records(inventory, workload, repeats, max_bytes=budget, max_states=5000)
    points = {(one["retained_bytes"], one["predicted_forward_calls"]) for one in plan["frontier"]}
    assert plan["frontier_complete"]
    assert points == _brute_force(inventory, workload, repeats, budget)
    if budget >= 107:
        assert plan["selected"]["retained_bytes"] == 107
        assert plan["selected"]["shared_blob_bytes"] == 80
        assert plan["selected"]["predicted_forward_calls"] == 7


def test_budget_exhaustion_only_reports_examined_points():
    inventory = {"record": {"index_bytes": 5, "blobs": {}}}
    plan = select_records(inventory, {"q": [[{"record"}]]}, {"q": 2}, max_bytes=5, max_states=1)
    assert not plan["frontier_complete"]
    assert plan["states_admitted"] == 1
    assert plan["selected"]["predicted_forward_calls"] == 2


def test_seeded_cache_agrees_with_frozen_workload_and_measured_disk_bytes(tmp_path):
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Identity()
            self.b = torch.nn.Identity()

        def forward(self, input_ids):
            return self.a(input_ids.float()) + self.b(input_ids.float())

    source, dest = tmp_path / "corpus", tmp_path / "seed"
    loaded = SimpleNamespace(model=Model().eval(),
                             forward_cache_contract={"pure": True, "revision": "same exact values v1"})
    worker = SimpleNamespace(load=lambda *args: loaded, device="cpu")
    raw = {name: {"module": name, "retain": "bytes"} for name in ("a", "b")}
    base = {"model": "pure", "input_ids": [1, 2], "max_retained_bytes": 16, "consumers": raw}
    populated = run_observation(loaded, dict(base, cache={"root": str(source)}), "cpu")
    assert populated["model_forward_calls"] == 1
    rank = dict(base, consumers={"a-rank": {"module": "a", "summary": ["rank"]}})
    unseen = dict(base, input_ids=[2, 1])
    report = plan_workload(worker, {"cache": {"root": str(source)}, "seed_root": str(dest), "queries": [
        {"id": "both exact", "request": base}, {"id": "rank", "request": rank, "repeats": 2},
        {"id": "unseen", "request": unseen, "repeats": 3}]})
    selected = report["selected"]
    assert report["frontier_complete"]
    assert selected["shared_blob_bytes"] == 8
    assert selected["predicted_forward_calls"] == 3
    assert selected["retained_bytes"] == sum(path.stat().st_size for path in dest.rglob("*") if path.is_file())
    replay = [run_observation(loaded, dict(query, cache=report["seeded_cache"]), "cpu")
              for query in [base, rank, rank, unseen, unseen, unseen]]
    assert [result["model_forward_calls"] for result in replay] == [0, 0, 0, 1, 1, 1]
    assert all(result["cache"]["writes"] == 0 for result in replay)
    assert replay[1]["consumers"]["a-rank"]["summary"]["rank"]["origin"] == "retained"
