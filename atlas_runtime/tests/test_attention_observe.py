"""Check that one ordinary forward yields the actual SDPA operands and call semantics."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from atlas_runtime.attention_observation_contract import decode_tensor, verify_event, verify_observation
from atlas_runtime import attention_observe
from atlas_runtime.attention_observe import AttentionScope, run_attention_observation
from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.research_context import checkpoint_fingerprint


def loaded(model):
    return SimpleNamespace(model=model.eval(), meta={"adapter": "fixture"}, manifest={})


def attention_inputs(x):
    return x.roll(1, -1).transpose(1, 2), x.neg().transpose(1, 2), x.flip((-1,)).transpose(1, 2)


class Calls(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("delta", torch.tensor(1.0), persistent=False)
        self.forwards = 0

    def forward(self, x, **kwargs):
        self.forwards += 1
        query, key, value = attention_inputs(x)
        mask = torch.tensor([[True, False, True], [True, True, False], [False, True, True]])
        a = F.scaled_dot_product_attention(query, key, value, mask, 0.0, False, scale=0.125)
        b = torch.ops.aten.scaled_dot_product_attention.default(
            query=query, key=key + self.delta, value=value, is_causal=True)
        query.add_(1_000)
        a.zero_()  # The optional output retention must already hold the returned bits.
        return a + b


def request(*, start=0):
    return {"model": "synth:dense", "frame": {"kwargs": {
        "x": {"$tensor": {"dtype": "float32", "shape": [1, 3, 2, 4],
                         "values": [x / 8 for x in range(start, start + 24)]}},
    }}, "retain": ["query", "key", "value", "output"]}


def test_actual_function_and_aten_calls_snapshot_qkv_and_output_exactly_once():
    model = Calls()
    frame = request()
    scope = AttentionScope(loaded(model), frame, "cpu")
    returned = scope.invoke(model)
    report = scope.report()
    assert model.forwards == report["model_forward_calls"] == 1
    assert report["status"] == "observed"
    assert report["revision"] == report["subject"]["revision"] == state_sha256(model, 4096, include_nonpersistent=True)
    assert report["frame_id"] == report["subject"]["frame"]
    assert report["subject"]["checkpoint"] is None and report["subject"]["device"] == "cpu"
    first, second = report["events"]
    assert report["total_attention_calls"] == 2
    assert [event["ordinal"] for event in (first, second)] == [0, 1]
    assert first["boundary"] == "torch.nn.functional.scaled_dot_product_attention"
    assert second["boundary"] == "aten::scaled_dot_product_attention"
    assert first["scale"] == first["scale_argument"] == 0.125
    assert second["scale"] == 0.5 and second["scale_argument"] is None
    assert second["is_causal"] and second["causal_alignment"] == "upper_left"
    assert first["event_id"] != second["event_id"]
    assert first["mask"]["kind"] == "boolean" and second["mask"]["kind"] == "none"
    for event in (first, second):
        verify_event(event)
        assert event["subject"] == report["subject"]
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4) / 8
    q, k, v = attention_inputs(x)
    assert first["tensors"]["query"]["stride"] == list(q.stride())
    assert first["tensors"]["query"]["layout"] == {"batch_axes": [0], "head_axis": -3,
                                                   "position_axis": -2, "feature_axis": -1}
    for name, want in (("query", q), ("key", k), ("value", v)):
        torch.testing.assert_close(decode_tensor(first["tensors"][name]), want, rtol=0, atol=0)
    torch.testing.assert_close(decode_tensor(second["tensors"]["key"]), k + 1, rtol=0, atol=0)
    mask = decode_tensor(first["mask"]["tensor"])
    scores = (q.double() @ k.double().transpose(-2, -1)) * 0.125
    scores.masked_fill_(~mask, float("-inf"))
    reference = scores.softmax(-1) @ v.double()
    torch.testing.assert_close(decode_tensor(first["tensors"]["output"]).double(), reference, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(returned, decode_tensor(second["tensors"]["output"]), rtol=0, atol=0)
    with pytest.raises(ValueError, match="only one"):
        scope.invoke(model)


def test_identity_binds_frame_full_stored_revision_and_same_event_payload():
    model = Calls()
    surface = loaded(model)
    baseline = run_attention_observation(surface, request(), "cpu")
    same = run_attention_observation(surface, request(), "cpu")
    assert [e["event_id"] for e in baseline["events"]] == [e["event_id"] for e in same["events"]]
    changed_frame = run_attention_observation(surface, request(start=1), "cpu")
    assert baseline["revision"] == changed_frame["revision"]
    assert baseline["frame_id"] != changed_frame["frame_id"]
    expected = baseline["revision"]
    model.delta.add_(1)
    changed_revision = run_attention_observation(surface, request(), "cpu")
    assert baseline["frame_id"] == changed_revision["frame_id"]
    assert expected != changed_revision["revision"]
    with pytest.raises(ValueError, match="selected revision"):
        run_attention_observation(surface, dict(request(), expected_revision=expected), "cpu")
    with pytest.raises(ValueError, match="selected checkpoint"):
        run_attention_observation(surface, dict(request(), expected_checkpoint="sha256:" + "1" * 64), "cpu")
    assert model.forwards == 4

    one, two = baseline["events"]
    mixed = deepcopy(one)
    mixed["tensors"]["key"] = two["tensors"]["key"]
    with pytest.raises(ValueError, match="event differs"):
        verify_event(mixed)
    corrupt = deepcopy(one["mask"]["tensor"])
    data = corrupt["bytes"]["data_base64"]
    corrupt["bytes"]["data_base64"] = ("A" if data[0] != "A" else "B") + data[1:]
    with pytest.raises(ValueError, match="tensor differs"):
        decode_tensor(corrupt)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gqa_rectangular_logits_and_additive_mask(dtype):
    class Grouped(torch.nn.Module):
        def forward(self, kind):
            q = torch.arange(24, dtype=dtype).reshape(1, 4, 2, 3) / 16
            k = torch.arange(18, dtype=dtype).reshape(1, 2, 3, 3) / 16
            v = k.flip((-1,))[..., :2]
            mask = (torch.tensor([[0.0, 0.25, float("-inf")],
                                  [-0.25, 0.0, float("-inf")]], dtype=dtype) if kind == "bias" else None)
            return F.scaled_dot_product_attention(q, k, v, mask, is_causal=mask is None, enable_gqa=True)

    for kind in ("bias", "causal"):
        report = run_attention_observation(loaded(Grouped()), {"frame": {"args": [kind]},
                                           "retain": ["query", "key", "value", "output"]}, "cpu")
        event, = report["events"]
        assert event["status"] == "observed"
        assert event["score_shape"] == [1, 4, 2, 3] and event["kv_head_map"] == [0, 0, 1, 1]
        assert event["head_axis"] == -1 and event["enable_gqa"]
        q, k, v, out = (decode_tensor(event["tensors"][name]) for name in ("query", "key", "value", "output"))
        assert q.dtype == k.dtype == v.dtype == out.dtype == dtype
        dense = q.double() @ k.double().repeat_interleave(2, -3).transpose(-2, -1) * event["scale"]
        if kind == "bias":
            assert event["mask"]["kind"] == "additive"
            bias = decode_tensor(event["mask"]["tensor"])
            assert bias.dtype == dtype and bias[0, 2].isneginf()
            dense += bias.double()
        else:
            assert event["mask"]["kind"] == "none" and event["causal_alignment"] == "upper_left"
            visible = torch.arange(3) <= torch.arange(2)[:, None]
            dense.masked_fill_(~visible, float("-inf"))
        reference = dense.softmax(-1) @ v.double().repeat_interleave(2, -3)
        torch.testing.assert_close(out, reference.to(dtype), rtol=8e-3 if dtype == torch.bfloat16 else 1e-6,
                                   atol=4e-3 if dtype == torch.bfloat16 else 1e-7)


def test_budget_and_missing_ordinals_retained_atomically():
    model = Calls()
    surface = loaded(model)
    full = run_attention_observation(surface, request(), "cpu")
    first_size = full["events"][0]["retained_bytes"]
    small = run_attention_observation(surface, dict(request(), max_retained_bytes=first_size), "cpu")
    assert small["status"] == "partial" and small["retained_bytes"] == first_size
    one, two = small["events"]
    assert one["status"] == "observed" and two["status"] == "budget"
    assert two["retained_bytes"] == 0 and two["tensors"] == {}
    missing = run_attention_observation(surface, dict(request(), calls=[1, 4]), "cpu")
    assert missing["status"] == "partial"
    assert [event["ordinal"] for event in missing["events"]] == [1]
    assert missing["gaps"] == [{"kind": "calls_unobserved", "ordinals": [4]}]
    with pytest.raises(ValueError, match="either a frame"):
        run_attention_observation(surface, dict(request(), args=[]), "cpu")
    assert model.forwards == 3


def test_unsupported_bias_dropout_and_nonpersistent_state_change_fail_closed():
    from torch.nn.attention.bias import causal_lower_right

    class Different(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cursor", torch.zeros(1), persistent=False)

        def forward(self, mode):
            q = torch.ones((1, 1, 2, 2))
            k = torch.ones((1, 1, 3, 2))
            if mode == "change":
                self.cursor.add_(1)
            if mode == "manual":
                return (q @ k.transpose(-2, -1)).softmax(-1) @ k
            mask = (causal_lower_right(2, 3) if mode == "bias" else
                    torch.full((2, 3), float("inf")) if mode == "positive_infinity" else None)
            return F.scaled_dot_product_attention(q, k, k, mask, dropout_p=0.5 if mode == "dropout" else 0.0)

    surface = loaded(Different())
    for mode, reason in (("bias", "uninterpreted"), ("dropout", "dropout"), ("change", "state changed"),
                         ("positive_infinity", "positive infinity")):
        result = run_attention_observation(surface, {"frame": {"args": [mode]}}, "cpu")
        assert result["status"] == "unsupported" and result["model_forward_calls"] == 1
        assert reason in result["events"][0]["reason"]
        verify_event(result["events"][0])
        if mode == "change":
            assert result["state_before"] != result["state_after"] and result["revision"] is None
            assert result["subject"]["revision"] is None
    manual = run_attention_observation(surface, {"frame": {"args": ["manual"]}}, "cpu")
    assert manual["status"] == "unobserved" and manual["model_forward_calls"] == 1
    assert manual["events"] == [] and manual["gaps"][0]["kind"] == "boundary_unobserved"


def test_frame_order_is_bound_even_if_shapes_and_model_are_equal():
    model = loaded(Calls())
    first = request()
    second = deepcopy(first)
    x = first["frame"]["kwargs"]["x"]
    first["frame"]["kwargs"] = {"x": x, "one": 1, "two": 2}
    second["frame"]["kwargs"] = {"x": x, "two": 2, "one": 1}
    for_frame = [run_attention_observation(model, value, "cpu") for value in (first, second)]
    assert for_frame[0]["revision"] == for_frame[1]["revision"]
    assert for_frame[0]["frame_id"] != for_frame[1]["frame_id"]
    assert for_frame[0]["events"][0]["event_id"] != for_frame[1]["events"][0]["event_id"]


def test_mode_looks_for_actual_operator_instead_of_patchable_python_name(monkeypatch):
    def decoy(query, key, value):
        if torch.overrides.has_torch_function((query, key, value)):
            return torch.overrides.handle_torch_function(decoy, (query, key, value), query, key, value)
        return query + 1

    monkeypatch.setattr(F, "scaled_dot_product_attention", decoy)

    class Hidden(torch.nn.Module):
        def forward(self):
            tensor = torch.ones((2, 2))
            fake = F.scaled_dot_product_attention(tensor, tensor, tensor)
            return torch.ops.aten.scaled_dot_product_attention(fake, tensor, tensor)

    result = run_attention_observation(loaded(Hidden()), {"frame": {}}, "cpu")
    assert result["total_attention_calls"] == 1
    event, = result["events"]
    assert event["boundary"] == "aten::scaled_dot_product_attention"
    assert decode_tensor(event["tensors"]["query"]).tolist() == [[2.0, 2.0], [2.0, 2.0]]


def test_attached_forward_seals_selected_session_facts_and_preserves_grad_mode():
    model = Calls()
    context = {"session": "resident-1", "position": 11, "boundary": {"revision": 3, "position": 11}}
    scope = AttentionScope(loaded(model), request(), "cpu", subject_context=context)
    context["boundary"]["position"] = 12

    def existing_forward(**kwargs):
        assert torch.is_grad_enabled()
        return model(**kwargs)

    with torch.enable_grad():
        scope.invoke(existing_forward)
    report = scope.report()
    assert report["subject"]["position"] == report["subject"]["boundary"]["position"] == 11
    event = report["events"][0]
    verify_event(event)
    assert event["subject"] == report["subject"]
    with pytest.raises(ValueError, match="cannot replace"):
        AttentionScope(loaded(model), request(), "cpu", subject_context={"revision": "made-up"})


def test_observation_verifier_rechecks_event_and_raw_operand_integrity():
    surface = loaded(Calls())
    report = run_attention_observation(surface, request(), "cpu")
    verify_observation(report)
    mixed = deepcopy(report)
    mixed["events"][1]["ordinal"] = 0
    event = mixed["events"][1]
    event["event_id"] = digest({key: item for key, item in event.items() if key != "event_id"})
    with pytest.raises(ValueError, match="duplicate"):
        verify_observation(mixed)

    forged = deepcopy(report)
    event = forged["events"][0]
    event["tensors"]["query"]["bytes"]["sha256"] = "sha256:" + "1" * 64
    event["event_id"] = digest({key: item for key, item in event.items() if key != "event_id"})
    with pytest.raises(ValueError, match="tensor differs"):
        verify_observation(forged)
    bad_coordinates = deepcopy(report)
    event = bad_coordinates["events"][0]
    event["score_shape"][-1] += 1
    event["event_id"] = digest({key: item for key, item in event.items() if key != "event_id"})
    with pytest.raises(ValueError, match="recorded score coordinates"):
        verify_observation(bad_coordinates)
    with pytest.raises(ValueError, match="outside the observed frame"):
        verify_observation(dict(report, frame_id="other-frame", subject=dict(report["subject"], frame="other-frame")))

    metadata_only = run_attention_observation(surface, dict(request(), retain=[]), "cpu")
    verify_observation(metadata_only, require_available=False)
    with pytest.raises(ValueError, match="no verified attention call"):
        verify_observation(metadata_only)


def test_worker_rechecks_checkpoint_loaded_bytes_and_refuses_stale_residents(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))
    from worker_op_attention_observe import op_attention_observe

    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"initial checkpoint")
    spec = str(checkpoint)
    model = Calls()
    resident = loaded(model)

    class Worker:
        device = "cpu"

        def __init__(self):
            self.load_counts = {"hits": 0}
            self.resident = False
            self.replace_during_load = False

        def load(self, name, adapter):
            if self.resident:
                self.load_counts["hits"] += 1
            self.resident = True
            if self.replace_during_load:
                checkpoint.write_bytes(b"written while loading")
            return resident

        def unload(self, name, adapter):
            assert self.resident
            self.resident = False

    worker = Worker()
    expected = checkpoint_fingerprint(spec)
    frame = dict(request(), model=spec, expected_checkpoint=expected)
    worker.replace_during_load = True
    with pytest.raises(ValueError, match="changed while the model was loading"):
        op_attention_observe(worker, frame)
    assert model.forwards == 0 and not worker.resident

    worker.replace_during_load = False
    frame["expected_checkpoint"] = checkpoint_fingerprint(spec)
    first = op_attention_observe(worker, frame)[0]["done"]["output"]["value"]
    again = op_attention_observe(worker, frame)[0]["done"]["output"]["value"]
    assert first["subject"] == again["subject"] and model.forwards == 2
    checkpoint.write_bytes(b"new disk checkpoint with an old resident")
    frame["expected_checkpoint"] = checkpoint_fingerprint(spec)
    with pytest.raises(ValueError, match="no attestation for this checkpoint"):
        op_attention_observe(worker, frame)
    assert model.forwards == 2 and worker.resident
def test_contract_violations_are_undetermined_not_unimplemented():
    """输入不合观察契约 ⇒ 契约错误（undetermined），不是「Atlas 做不到」。"""
    q = torch.ones(1, 2, 3, 8)
    k = torch.ones(1, 2, 4, 6)
    v = torch.ones(1, 2, 4, 6)
    with pytest.raises(ValueError) as caught:
        attention_observe._coordinates(q, k, v, False)
    assert not isinstance(caught.value, NotImplementedError)
    assert "contract" in str(caught.value)
    assert type(caught.value).__name__ == "AttentionContractViolation"
    with pytest.raises(ValueError) as empty:
        attention_observe._coordinates(torch.ones(0, 3, 8), torch.ones(1, 3, 8),
                                       torch.ones(1, 3, 8), False)
    assert not isinstance(empty.value, NotImplementedError)


def test_contract_violation_keeps_the_event_fail_closed_with_a_named_reason():
    """契约不成立时事件仍然 fail-closed，但理由是「契约」而不是「未实现」。"""
    class Dropout(torch.nn.Module):
        def forward(self):
            q = torch.ones((1, 1, 2, 2))
            k = torch.ones((1, 1, 3, 2))
            return F.scaled_dot_product_attention(q, k, k, dropout_p=0.5)

    result = run_attention_observation(loaded(Dropout()), {"frame": {}}, "cpu")
    assert result["status"] == "unsupported" and result["model_forward_calls"] == 1
    reason = result["events"][0]["reason"]
    assert "contract" in reason and "not implemented" not in reason.lower()
    verify_event(result["events"][0])


def test_combined_causal_and_explicit_mask_keeps_a_needs_backend_refusal():
    """causal 标志与显式 mask 并用需要后端语义：这是 needs_backend，不是契约错误。"""
    class Combined(torch.nn.Module):
        def forward(self):
            q = torch.ones((1, 1, 3, 2))
            k = torch.ones((1, 1, 3, 2))
            return F.scaled_dot_product_attention(q, k, k, torch.zeros((3, 3)), is_causal=True)

    result = run_attention_observation(loaded(Combined()), {"frame": {}}, "cpu")
    assert result["status"] == "unsupported"
    assert result["events"][0]["reason"].startswith("needs_backend:")

def test_missing_forward_surface_stays_a_needs_backend_refusal():
    """真缺执行面（没有可调用 forward）仍然是 needs_backend：这条不能被改没。"""
    surface = SimpleNamespace(model=object(), meta={}, manifest={})
    with pytest.raises(NotImplementedError, match="needs_backend"):
        AttentionScope(surface, {"frame": {}}, "cpu").invoke()
