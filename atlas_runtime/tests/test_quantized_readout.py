import json
import struct

import pytest
import torch

from atlas_runtime.group_quant import decode, encode
from atlas_runtime.quantization_study import measure, sequence_ids
from atlas_runtime.specimens.quantized_readout import compare, pack_codes, unpack_codes
from atlas_runtime.specimen_obligations import run as obligation_run
from external.executors.specimen_quantization import ChannelScaledHead, artifact, train_grid


@pytest.mark.parametrize("bits", range(2, 9))
def test_codes_agree_with_scalar_bitstream_including_partial_last_byte(bits):
    lim = (1 << (bits - 1)) - 1
    q = torch.tensor([[-lim, 1, 0, -1, lim]], dtype=torch.int8)
    packed = pack_codes(q, bits)
    word = int.from_bytes(bytes(packed.tolist()), "little")
    assert [((word >> (bits*i)) & ((1 << bits)-1)) - lim for i in range(q.numel())] == q[0].tolist()
    assert torch.equal(unpack_codes(packed, bits, q.shape), q)
    values = torch.tensor([[0., 0., 1., -.5, 0.]])
    codes, scales = encode(values, bits, 2)
    assert scales.shape == (1, 3) and scales[0, 0] == scales[0, 2] == 1
    def fp32(value):
        return struct.unpack("f", struct.pack("f", value))[0]
    scale = fp32(1 / lim)
    expected = round(fp32(-.5 / scale)) * scale
    assert torch.allclose(decode(codes, scales, 2), torch.tensor([[0., 0., 1., expected, 0.]]))


def test_illegal_code_or_padding_is_detected():
    for byte, message in [(3, "reserved"), (16, "padding")]:
        with pytest.raises(ValueError, match=message):
            unpack_codes(torch.tensor([byte], dtype=torch.uint8), 2, (1, 1))


def test_known_kl_curvature_and_readout_null_direction():
    x = torch.tensor([[[2., 0.]], [[.25, 1.]]])
    parent = torch.zeros(2, 2)
    z = x @ parent.T
    directions = [torch.tensor([[1, 0], [sign, 0]], dtype=torch.int8) for sign in (1, -1)]
    common, opposite = [compare(x, parent, z, dict(packed=pack_codes(q, 3), scales=torch.ones(2, 1)),
                                dict(group=2, bits=3))[0] for q in directions]
    assert obligation_run("quantized_readout_sign_symmetry")["status"] == "locally_closed"
    assert common["mean_kl_nats"] == common["fisher_kl_nats"] == 0
    shifts = x[..., 0].double()
    assert opposite["mean_kl_nats"] == pytest.approx(shifts.cosh().log().mean().item())
    assert opposite["fisher_kl_nats"] == pytest.approx(.5 * shifts.square().mean().item())
    assert opposite["second_moment_prediction"] == pytest.approx(opposite["weight_only_logit_mse"])


def test_equivalent_channels_and_training_change_the_actual_packed_codes():
    gen = torch.Generator().manual_seed(31)
    x = torch.randn(24, 3, 11, generator=gen)
    w = torch.randn(5, 11, generator=gen)
    linear = torch.nn.Linear(11, 5, bias=False)
    linear.weight = torch.nn.Parameter(w)
    head = ChannelScaledHead(linear, torch.tensor([16., 1/16, *([1.] * 9)]))
    assert torch.equal(head(x), linear(x))
    x = x * head.gain
    recipe = dict(seed=13, batch_sequences=8, steps=16, step_in_grid_units=.08)
    grid = dict(bits=3, group=4, activation_bits=4, alpha=.5)
    z = x @ head.weight.T
    modes = ["ptq", "activation_only", "qat"]
    rows = {mode: (value, log) for mode, value, log in train_grid(x, head.weight, z, grid, modes, recipe)}
    trial, receipt = rows["qat"]
    assert receipt["steps"] == rows["activation_only"][1]["steps"] == 16
    assert receipt["changed_codes"] > 0
    assert not torch.equal(trial["packed"], rows["ptq"][0]["packed"])
    assert not torch.equal(trial["packed"], rows["activation_only"][0]["packed"])
    score, _ = compare(x, head.weight, z, trial, grid)
    assert score["tensor_bytes"] == (5*11*3+7)//8 + (5*3 + 11)*4


def test_manifest_freezes_choice_before_audit_detects_leakage_and_changed_artifact(tmp_path):
    from pathlib import Path
    from types import SimpleNamespace
    from python.atlas_worker import Worker
    source = tmp_path/"manifest.json"
    case = dict(id="pair", training_sequences=[], panels={}, candidates=[])
    case["parent"] = artifact(tmp_path, Path("teacher"), {"weight": torch.zeros(2, 2)})
    for panel, values, token in [("fit", [1., 0.], 31), ("audit", [0., 1.], 73)]:
        case["panels"][panel] = artifact(tmp_path, Path(panel), dict(inputs=torch.tensor([[values]]),
                                             tokens=torch.tensor([[token]]), logits=torch.zeros(1, 1, 2)))
    for i, pair in enumerate([[[1, 0], [-1, 0]], [[0, 1], [0, -1]]]):
        q = torch.tensor(pair, dtype=torch.int8)
        arm = artifact(tmp_path, Path(str(i)), dict(packed=pack_codes(q, 2), scales=torch.ones(2, 1)))
        case["candidates"].append(dict(arm, id=str(i), group=2, bits=2))
    spec = dict(cases=[case], selection_panel="fit", seed=7)
    source.write_text(json.dumps(spec))
    request = dict(manifest=source, panel="fit")
    selection = measure(request)
    assert selection["cases"][0]["selected"] == "1"
    audit = dict(request, panel="audit", frozen=selection["freeze"])
    row = measure(audit)["cases"][0]
    assert row["selected"] == "1" and row["scores"]["0"]["mean_kl_nats"] < row["scores"]["1"]["mean_kl_nats"]
    worker = Worker(SimpleNamespace(device="cpu"))
    legacy_request = dict(request, op="quantization_study", manifest=str(source))
    legacy_selection = worker.handle(legacy_request)[-1]["done"]["output"]
    assert legacy_selection == {"schema": "application/json", "value": selection}
    legacy_audit = worker.handle(dict(legacy_request, panel="audit", frozen=selection["freeze"]))[-1]["done"]["output"]
    assert legacy_audit == {"schema": "application/json", "value": measure(audit)}
    select_request = dict(legacy_request, mode="select")
    selected = worker.handle(select_request)[-1]["done"]
    typed_selection = selected["output"]["value"]
    assert selected["output"]["schema"] == typed_selection["schema"] == "atlas.quantization_selection/1"
    assert typed_selection["freeze"] == selection["freeze"]
    audit_request = dict(legacy_request, mode="audit", panel="audit", selection=typed_selection)
    audited = worker.handle(audit_request)[-1]["done"]
    assert audited["output"]["schema"] == audited["output"]["value"]["schema"] == "atlas.quantization_audit/1"
    assert audited["output"]["value"]["cases"][0] == row
    assert audited["n_forward"] == measure(audit)["head_calls"]
    with pytest.raises(ValueError, match="selection"):
        worker.handle(dict(audit_request, selection=selection))
    with pytest.raises(ValueError, match="role"):
        worker.handle(dict(select_request, panel="audit"))
    with pytest.raises(ValueError, match="role"):
        worker.handle(dict(audit_request, panel="fit"))
    with pytest.raises(ValueError, match="frozen"):
        worker.handle(dict(audit_request, frozen=selection["freeze"]))
    with pytest.raises(ValueError, match="frozen"):
        measure(dict(request, panel="audit"))
    case["training_sequences"] = sequence_ids(torch.tensor([[31]]))
    source.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="training"):
        measure(request)
    with pytest.raises(ValueError, match="manifest"):
        measure(audit)
    with pytest.raises(ValueError, match="manifest"):
        worker.handle(audit_request)
    case["training_sequences"] = []
    case["max_head_bytes"] = 0
    source.write_text(json.dumps(spec))
    assert measure(request)["cases"][0]["selected"] is None
    (tmp_path/"0").write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        measure(request)


def test_learning_scale_replays_its_hard_forward_and_zero_scale_lr_is_fixed_qat():
    gen = torch.Generator().manual_seed(61)
    x = torch.randn(10, 4, 13, generator=gen)
    w = torch.randn(7, 13, generator=gen)
    grid = dict(bits=4, group=5, activation_bits=4)
    recipe = dict(seed=11, steps=8, checkpoints=[1, 3], batch_sequences=6, step_in_grid_units=.02,
                  log_scale_step=0.)
    z = x @ w.T
    controls = {m: s for m, s, _ in train_grid(x, w, z, grid, ["qat", "learned_scale"], recipe)}
    for suffix in ("-step1", "-step3", ""):
        fixed, learned = controls["qat"+suffix], controls["learned_scale"+suffix]
        for key in fixed:
            assert torch.equal(fixed[key], learned[key])
    rows = list(train_grid(x, w, z, grid, ["learned_scale"], dict(recipe, log_scale_step=.01)))
    assert [log["steps"] for _, _, log in rows] == [1, 3, 8]
    assert all(log["changed_scales"] > 0 for _, _, log in rows)
    from atlas_runtime.specimens.quantized_readout import activation_grid
    for _, stored, _ in rows:
        q = unpack_codes(stored["packed"], 4, w.shape)
        columns = torch.arange(w.shape[1]) // 5
        deployed = activation_grid(x, 4) @ (q.float() * stored["scales"][:, columns]).T
        expected = (z.double().softmax(-1) * (z.double().log_softmax(-1) - deployed.double().log_softmax(-1))).sum(-1)
        assert compare(x, w, z, stored, grid)[0]["mean_kl_nats"] == pytest.approx(float(expected.mean()))
