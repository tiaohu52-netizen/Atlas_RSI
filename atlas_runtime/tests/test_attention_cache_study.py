from copy import deepcopy
from decimal import Decimal, localcontext
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from atlas_runtime.attention_cache_bound import attention_cache_bound
from atlas_runtime.attention_cache_study import BOUND_SCHEMA, SUMMARY_SCHEMA, study, summarize
from atlas_runtime.attention_observe import run_attention_observation
from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.forward_observe_values import byte_payload, tensor_bytes


class _Attention(torch.nn.Module):
    def forward(self, query, key, value, mask=None, causal=False):
        return F.scaled_dot_product_attention(query, key, value, attn_mask=mask, is_causal=causal,
                                              enable_gqa=True, scale=.41)


def _capture(*, causal=False, budget=None):
    q = torch.arange(1, 25, dtype=torch.float32).reshape(1, 4, 2, 3) / 11
    k = torch.arange(-9, 9, dtype=torch.float32).reshape(1, 2, 3, 3).sin()
    v = torch.arange(-5, 7, dtype=torch.float32).reshape(1, 2, 3, 2).cos()
    mask = None if causal else [[0., .3, None], [None, None, None]]
    args = [{"$tensor": {"dtype": "float32", "values": t.tolist()}} for t in (q, k, v)]
    bias = None if mask is None else torch.tensor([[x if x is not None else -math.inf for x in row] for row in mask])
    model = _Attention()
    if bias is not None:
        class Masked(_Attention):
            def forward(self, query, key, value):
                return super().forward(query, key, value, bias)

        model = Masked()
    req = {"args": args, "kwargs": {"causal": True} if causal else {}, "retain": ["query", "key", "value", "output"]}
    if budget is not None:
        req["max_retained_bytes"] = budget
    report = run_attention_observation(SimpleNamespace(model=model.eval(), manifest={}, meta={}), req, "cpu")
    return report, q, k, v, bias


def _pair(q, k, v, k2, v2, bias):
    reference = (.41 * (k.double() @ q.double()) + bias.double()).softmax(0)
    altered = (.41 * (k2.double() @ q.double()) + bias.double()).softmax(0)
    difference = altered @ v2.double() - reference @ v.double()
    return (altered - reference).abs().sum().item() / 2, difference.norm().item()


def _grid(tensor):
    unit = tensor.abs().amax(dim=-1, keepdim=True) / 127
    return (tensor / unit).round().clamp(-127, 127) * unit


def test_parameterized_bound_is_outward_even_at_the_sharp_two_key_extremum():
    result = attention_cache_bound([[1.]], [[0.], [-1.5]], [[0., 0.], [3., 4.]], scale=1.,
                                   condition={"key_l2_upper": 1.5, "value_l2_upper": 5.})
    row = result["rows"][0]
    with localcontext() as ctx:
        ctx.prec = 75
        exp = Decimal("1.5").exp()
        exact_tv = (exp - 1) / (exp + 1)
        assert Decimal.from_float(row["conditional"]["tv_upper"]) >= exact_tv
        assert Decimal.from_float(row["conditional"]["context_l2_upper"]) >= 5 * exact_tv + 5
    assert 5. <= row["conditional"]["key_only_context_l2_upper"] < 5. + 1e-13
    assert "observed" not in row and "bound" not in row


def test_goal_reference_gqa_and_additive_visibility_match_independent_paired_replay():
    evidence, q, k, v, bias = _capture()
    result = study(evidence)
    assert result["schema"] == BOUND_SCHEMA and result["status"] == "defined"
    event, = result["events"]
    assert event["kernel"]["kv_head_map"] == [0, 0, 1, 1]
    assert event["mask_kind"] == "additive" and event["kernel"]["scale"] == .41
    assert event["comparison"]["kind"] == "reference_counterfactual"
    k2, v2 = _grid(k), _grid(v)
    assert event["comparison"]["tensors"]["key"]["changed_elements"] == int((k2 != k).sum()) > 0
    for row in event["result"]["rows"]:
        _, head, pos = row["coordinates"]
        if pos == 1:
            assert row["status"] == "undefined" and "bound" not in row and "observed" not in row
            continue
        expected_tv, expected_ctx = _pair(q[0, head, pos], k[0, head // 2], v[0, head // 2],
                                         k2[0, head // 2], v2[0, head // 2], bias[pos])
        assert row["visible_keys"] == 2
        assert row["observed"]["context_l2"] == pytest.approx(expected_ctx, abs=1e-14)
        assert row["observed"]["tv"] == pytest.approx(expected_tv, abs=1e-14)
        assert expected_ctx <= row["bound"]["context_l2_upper"]
        assert expected_tv <= row["bound"]["tv_upper"]
    summary = summarize(result)
    assert summary["schema"] == SUMMARY_SCHEMA and summary["visible_pairs"] == 8
    assert summary["defined_rows"] == summary["undefined_rows"] == 4
    assert summary["comparisons"]["reference_counterfactual"]["replay_maxima"]["context_l2"]["value"] > 0
    assert "context_l2_upper" not in summary["conditional_maxima"]


def test_rectangular_causal_range_and_conditional_only_need_no_decoded_counterpart():
    evidence, *_ = _capture(causal=True)
    result = study(evidence, comparison={"kind": "conditional_only"},
                   condition={"key_l2_upper": .3, "value_l2_upper": .2})
    for row in result["events"][0]["result"]["rows"]:
        position = row["coordinates"][-1]
        assert row["visible_keys"] == position + 1 and "observed" not in row
        if not position:
            assert row["conditional"]["tv_upper"] == 0.
            assert row["conditional"]["context_l2_upper"] == .2
    summary = summarize(result)
    assert summary["comparisons"] == {}
    assert summary["conditional_maxima"]["context_l2_upper"]["value"] > .2
    assert summary["visible_pairs"] == 12


def test_explicit_exact_byte_pair_requires_matching_event_and_supersedes_reference():
    evidence, _, k, v, _ = _capture()
    event, = evidence["events"]
    variant = {"key": k.mul(.5), "value": v.add(.1)}
    payload = {role: {**event["tensors"][role], "bytes": byte_payload(tensor_bytes(tensor))}
               for role, tensor in variant.items()}
    pair = {"reference_event_id": event["event_id"], "tensors": payload, "provenance": {"method": "separately decoded test tensors"}}
    comparison = {"kind": "decoded", "events": {event["event_id"]: pair}}
    result = study(evidence, comparison=comparison)
    receipt = result["events"][0]["comparison"]
    assert receipt["kind"] == "provided_decoded_pair" and receipt["origin"] == "caller_supplied"
    assert summarize(result)["comparisons"].keys() == {"provided_decoded_pair"}
    measured_pair = deepcopy(evidence)
    paired_event = measured_pair["events"][0]
    paired_event["decoded_cache"] = {key: pair[key] for key in ("tensors", "provenance")}
    paired_event.pop("event_id")
    paired_event["event_id"] = digest(paired_event)
    assert study(measured_pair)["events"][0]["comparison"]["origin"] == "kernel_observation"
    assert study(measured_pair, comparison={"kind": "symmetric_grid", "bits": 4})["events"][0]["comparison"]["kind"] == "reference_counterfactual"
    pair["reference_event_id"] = "different"
    with pytest.raises(ValueError, match="original kernel event"):
        study(evidence, comparison=comparison)
    mismatched = {**evidence, "frame_id": "other"}
    with pytest.raises(ValueError, match="frame"):
        study(mismatched)
    mismatched = {**evidence, "subject": {"frame": evidence["frame_id"], "revision": "different"}}
    with pytest.raises(ValueError, match="supplied subject differs"):
        study(mismatched)
    mismatched = {**evidence, "subject": {**evidence["subject"], "checkpoint": "different"}}
    with pytest.raises(ValueError, match="outside the observed frame"):
        study(mismatched)
    tampered = deepcopy(evidence)
    tampered["events"][0]["scale"] = 1
    with pytest.raises(ValueError):
        study(tampered)


def test_budget_and_invalid_radii_report_neither_zero_error_nor_a_model_result():
    evidence, *_ = _capture(budget=0)
    result = summarize(study(evidence))
    assert result["status"] == "unavailable" and result["comparisons"] == {}
    assert result["defined_rows"] == 0 and result["sources"][0]["observation_status"] == "budget"
    with pytest.raises(ValueError, match="both finite nonnegative"):
        study(evidence, condition={"key_l2_upper": .2})
