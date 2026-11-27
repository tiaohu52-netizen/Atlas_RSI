from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.attention_coordinate_algebra import classify
from atlas_runtime.attention_coordinates import study
from atlas_runtime.attention_identifiability import certificate
from atlas_runtime.attention_query_witness import measure as physical_query
from atlas_runtime.model_identity import state_sha256


def test_exact_basis_probes_separate_all_finite_candidates_from_offset_zero_impostors():
    result = classify(dict(forms={"self": [[1, 0], [0, 1]], "cross": [[0, -1], [1, 0]]},
                           entries=[-1, 0, 1], observed_forms=["self"], budget=81))
    assert result["examined"] == result["family_size"] == 81
    assert result["invertible"] == 48 and result["universal"] == 8
    assert result["limited_panel_passes"] == 48
    assert result["commutant_dimension"] == 2
    assert result["rounds"][-1]["remaining"] == 8
    assert result["counterexample"]["observation"]["form"] == "cross"


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.words = torch.nn.Embedding(11, 3)
        self.a = torch.nn.Linear(3, 6)
        self.b = torch.nn.Linear(2, 3)
        self.c = torch.nn.Linear(3, 11)

    def forward(self, input_ids, use_cache=False):
        x = self.words(input_ids)
        q, k, v = self.a(x).chunk(3, dim=-1)
        scores = q @ k.transpose(-2, -1)
        scores = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), float("-inf"))
        return SimpleNamespace(logits=self.c(x + self.b(scores.softmax(-1) @ v)))


def point(path, indices):
    return {"module": path, "indices": indices}


def test_fixed_key_softmax_resolves_or_realizes_affine_ambiguity():
    k = [[-1], [0], [1]]
    tied = certificate(k, k, [[-1], [0], [1]])
    assert tied["simplex_witness"]["tv"] == "1/2"
    assert tied["reachable_identifiability"] == "unique_by_key_mean"
    symmetric = certificate(k, [[1], [0], [1]], [[-1], [1]])
    assert symmetric["reachable_identifiability"] == "ambiguous_by_query_witness"
    pair = symmetric["base_two_query_panel"]["collision"]
    assert pair["tv"] == "3/7" and pair["mean"] == ["5/7"]
    full = certificate([[1,0],[0,1],[0,0]], [[1],[2],[1]])
    assert full["reachable_identifiability"] == "ambiguous_by_full_score_rank"


def test_actual_rank_one_query_edit_swaps_two_equal_values_and_restores_parent():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(187)
    config = GPTNeoXConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=1,
                           intermediate_size=24, vocab_size=19, max_position_embeddings=32,
                           rotary_pct=1.)
    net = GPTNeoXForCausalLM(config).eval()
    module = "gpt_neox.layers.0.attention"
    with torch.no_grad():
        net.get_submodule(module).query_key_value.weight.mul_(4)
    cfg = net.get_submodule(module).config
    parent = state_sha256(net, 2048)
    q = dict(expected_parent=parent, fingerprint_chunk_bytes=2048,
             documents=[dict(id="a",tokens=[1,2,3,1,4])],
             query_witness=dict(query=point(module+".query_key_value", list(range(8))),
                 writer=point(module+".dense", list(range(8))), layer=0, kv_head=0, query_head=0,
                 attention_module=module,attention_output=1,cache_axes=[0,1,2,3],scaling_attribute="scaling",
                 rotary=dict(argument="position_embeddings",pairs=[[i,i+4] for i in range(4)]),implementation="eager"))
    result = physical_query(SimpleNamespace(model=net,graph_execution=None), q, "cpu")
    row = result["documents"][0]
    assert row["status"] == "measured" and row["target_tv"] > .0001
    assert row["attention_l1_error"] < 1e-6 and row["parent_vs_actual_head_max_abs"] < 1e-6
    assert row["stored_keys_and_values_equal"] and row["parent_boundary_replayed"]
    assert net.get_submodule(module).config is cfg and state_sha256(net,2048) == parent


def request(parent):
    return dict(expected_parent=parent, bindings={
        "q": [point("a", [0, 1])], "k": point("a", [2, 3]),
        "v": point("a", [4, 5]), "o": [point("b", [0, 1])]},
        transforms={"plain": {"qk": [[1, 1], [0, 1]], "ov": [[0, -1], [1, 0]]}},
        edit={"role": "v", "coordinate": 1, "input_column": 1, "delta": 1.25},
        documents=[dict(id="a", tokens=[0, 3, 5, 2, 1])], fingerprint_chunk_bytes=256)


def test_transports_real_weights_and_edit_in_a_renamed_fused_projection():
    torch.manual_seed(77)
    net = Head().double().eval()
    parent = state_sha256(net, 256)
    req = request(parent)
    output = study(SimpleNamespace(model=net, graph_execution=None), req, "cpu")
    checks = output["documents"][0]["transforms"]["plain"]
    assert checks["parent"]["max_abs_logit_delta"] < 1e-12
    assert checks["moved_edit"]["max_abs_logit_delta"] < 1e-12
    assert checks["old_edit_address"]["max_abs_logit_delta"] > .001
    assert checks["original_edit"]["max_abs_logit_delta"] > .001
    assert checks["unpaired"]["max_abs_logit_delta"] > .001
    assert state_sha256(net, 256) == parent


def test_declared_transposed_affine_storage_reproduces_the_same_physical_experiment():
    class Transposed(torch.nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.array = torch.nn.Parameter(linear.weight.detach().T.contiguous())
            self.offset = torch.nn.Parameter(linear.bias.detach().clone())

        def forward(self, x):
            return x @ self.array + self.offset

    torch.manual_seed(44)
    net = Head().double().eval()
    loaded = SimpleNamespace(model=net,graph_execution=None)
    req = request(state_sha256(net,256))
    old = study(loaded,req,"cpu")
    net.a,net.b = Transposed(net.a),Transposed(net.b)
    for role in ("q","k","v","o"):
        binding = req["bindings"][role]
        for mapping in binding if isinstance(binding,list) else [binding]:
            mapping.update(output_axis=1,weight_attribute="array",bias_attribute="offset")
    req["expected_parent"] = state_sha256(net,256)
    new = study(loaded,req,"cpu")
    for arm, prev in old["documents"][0]["transforms"]["plain"].items():
        measured = new["documents"][0]["transforms"]["plain"][arm]
        assert measured["max_abs_logit_delta"] == pytest.approx(prev["max_abs_logit_delta"],abs=1e-12)
    assert new["restored_parent"] and state_sha256(net,256)==req["expected_parent"]


def test_restores_after_overlap_or_forward_error():
    net = Head().eval()
    parent = state_sha256(net, 128)
    req = request(parent)
    req["bindings"]["k"] = point("a", [1, 2])
    loaded = SimpleNamespace(model=net, graph_execution=None)
    with pytest.raises(ValueError, match="overlap"):
        study(loaded, req, "cpu")
    assert state_sha256(net, 128) == parent
    req = request(parent)
    original = net.forward
    calls = 0
    def fail(input_ids, use_cache=False):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise ValueError("interruption")
        return original(input_ids, use_cache)
    net.forward = fail
    with pytest.raises(ValueError, match="interruption"):
        study(loaded, req, "cpu")
    assert state_sha256(net, 128) == parent

