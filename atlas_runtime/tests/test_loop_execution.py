"""Cache storage identity, source-level uncertainty and bounded full-reference scoring."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from atlas_runtime.loop_cache_witness import cache_snapshot
from atlas_runtime.loop_graph_inputs import PrivateCache
from atlas_runtime.loop_graph_candidates import proposals
from atlas_runtime.loop_graph_profile import invalidate_writes
from atlas_runtime.loop_graph_reference import complete_panel, stream_reference
from atlas_runtime.loop_replay import speed_summary
from atlas_runtime.weight_row_equivalence import scan_matrix


class Layers:
    def __init__(self, cache, physical, virtual):
        self.cache, self.physical, self.virtual = cache, physical, virtual

    def __getitem__(self, i):
        assert i == self.physical
        return self.cache.layers[self.virtual]


def test_exact_storage_rows_require_equal_bytes_and_keep_the_sign_bit():
    # Each row is one half-precision scalar. Positive and negative zero have different bits.
    data = bytes.fromhex("0000 0080 003c 0080 003c 0000")
    m = scan_matrix(data, 0, len(data), 6, 1)
    assert m["positive_zero_bit_rows"] == [0, 5]
    assert m["equal_nonzero_rows"] == [[3, 1], [4, 2]]
    assert m["shareable_values"] == 4 and m["shareable_payload_bytes"] == 8


def test_candidate_budget_discovers_all_subsets_from_measured_regions():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(2))
    model.norm = torch.nn.Identity()
    layout = {"layers.0": ("linear", None), "layers.1": ("mlp", None), "norm": ("residual", None)}
    measured = {
        model.layers[0]: "linear_attention",
        model.layers[1]: "ffn",
        model.norm: "layer_norm",
    }
    plans = SimpleNamespace(text=model, plans={2: ([0, 1, 0, 1], None)})
    profile = {
        "evidence": {
            "groups": {
                name: {"milliseconds_per_token": v}
                for name, v in (("ffn", 2.0), ("linear_attention", 5.0), ("layer_norm", 1.0))
            }
        }
    }
    with patch("atlas_runtime.loop_graph_candidates.module_groups", return_value=measured):
        all_sets, detail = proposals(model, plans, layout, profile, {"loop_count": 2})
        limited, _ = proposals(
            model, plans, layout, profile, {"loop_count": 2, "candidate_budget": 4}
        )
    assert len(all_sets) == detail["available_subsets"] == 7
    assert list(limited) == ["linear", "mlp", "residual", "linear+mlp+residual"]
    assert detail["attributed_ms_per_token"] == {"linear": 5.0, "mlp": 2.0, "residual": 1.0}


class Visit:
    def __init__(self, cache, physical, virtual):
        self.cache = cache
        self.layers = Layers(cache, physical, virtual)

    def has_previous_state(self, index, state_idx):
        return True


def test_diagnostic_and_private_graph_use_the_actual_mapping_backed_slot():
    def slot(x):
        return SimpleNamespace(
            record_past=False,
            conv_states={0: torch.tensor([x], dtype=torch.bfloat16)},
            recurrent_states={0: torch.eye(3) * x},
        )

    actual = SimpleNamespace(layers=[slot(1), slot(2)])
    read = cache_snapshot(actual)
    assert read["bytes"] == {"conv_states": 4, "recurrent_states": 72}
    view = Visit(actual, 3, 1)
    private = PrivateCache(view)
    state = private.inputs(view)
    private.read(state)
    private.view.layers[3].recurrent_states[0].add_(2)
    assert cache_snapshot(actual) == read
    private.write(state)
    assert cache_snapshot(actual)["sha256"] != read["sha256"]
    assert torch.equal(actual.layers[0].recurrent_states[0], torch.eye(3))


def test_singleton_strata_have_a_speed_point_estimate_and_no_sampling_interval():
    row = dict(
        panel="a",
        group="b",
        reference=dict(decode_seconds=[0.2], prefill_seconds=0.5),
        optimized=dict(decode_seconds=[0.1], prefill_seconds=0.5),
    )
    protocol = dict(bootstrap_draws=100, bootstrap_seed=1, confidence=0.95)
    s = speed_summary([row], protocol)
    assert s["geometric_decode_speedup"] == pytest.approx(2) and s["paired_ci"] is None
    assert speed_summary([row, row], protocol)["paired_ci"] == pytest.approx([2, 2])


def test_invalidation_clears_only_actual_written_regions():
    class Region:
        def __init__(self):
            self.graph = object()
            self.versions = (1,)
            self.calls = Counter()

        def counted(self, k):
            self.calls[k] += 1

    a, b, tied, root = Region(), Region(), Region(), Region()
    engine = SimpleNamespace(regions={"model.layers.1": a, "model.layers.10": b, "output": tied, "":root})
    invalidate_writes(engine, [{"parameter":"model.layers.10.weight","changed":False}])
    assert root.graph is not None
    invalidate_writes(
        engine,
        [{"parameter": "model.layers.1.ffn.weight", "aliases":["output.weight"]}],
    )
    assert a.graph is None and a.versions is None and a.calls["weight_invalidations"] == 1
    assert b.graph is not None and not b.calls
    assert root.graph is None and tied.graph is None
    assert root.calls["weight_invalidations"] == tied.calls["weight_invalidations"] == 1
    model = torch.nn.Module()
    model.one = torch.nn.Linear(2,2)
    model.other = torch.nn.Linear(2,2)
    model.other.weight = model.one.weight
    second = Region()
    invalidate_writes(SimpleNamespace(model=model, regions={"other":second}), [{"parameter":"one.weight"}])
    assert second.graph is None


def test_full_reference_choice_excludes_all_timed_sources():
    cases = [dict(id=str(i), unit=str(i), panel="a", group="b") for i in range(5)]
    audit = {"evidence": {"primer": cases[1], "pairs": [cases[2]]}}
    actual = complete_panel(cases, dict(per_stratum=3, seed="test"), audit)
    assert {r["id"] for r in actual} == {"0", "3", "4"}


class TestCache:
    __test__ = False

    def __init__(self, ids):
        h = ids.reshape(1, 1, -1, 1).float()
        self.layers = [SimpleNamespace(keys=h, values=h.clone())]

    def get_seq_length(self):
        return self.layers[0].keys.shape[-2]


class Model(torch.nn.Module):
    def forward(
        self, input_ids, past_key_values=None, use_cache=True, return_dict=True, logits_to_keep=1
    ):
        before = (
            past_key_values.layers[0].keys.flatten().to(torch.long)
            if past_key_values
            else input_ids.new_empty(0)
        )
        ids = torch.cat((before, input_ids.flatten()))
        last = ids.sum().float()
        return SimpleNamespace(
            logits=torch.stack((last, -last, last * 0)).reshape(1, 1, 3),
            past_key_values=TestCache(ids),
        )


def test_reference_chunks_preserve_every_target_and_every_requested_cache_position():
    model = Model()
    case = dict(prefix_ids=[0, 1], target_ids=[1, 0, 2, 2, 1])
    score, w = stream_reference(model, "cpu", case, 1, [0, 0.5, 1])
    other, v = stream_reference(model, "cpu", case, 4, [0, 0.5, 1])
    assert w == v and w["shape"] == [5, 3] and w["cache_length"] == 6
    assert [e["position"] for e in w["cache_states"]] == [0, 2, 4]
    assert len(score["position_nll_nats"]) == 5
    assert score["position_nll_nats"] == pytest.approx(other["position_nll_nats"])
