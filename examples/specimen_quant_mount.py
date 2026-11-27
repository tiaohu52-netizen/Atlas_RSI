"""Explore when a quantization load changes the resident model. Run as a module."""

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from atlas_runtime.loop_quant_kernel import implementation_identity
from atlas_runtime.loop_quant_mount import mount_from_declaration
from atlas_runtime.model_identity import state_sha256


def write_sidecar(directory, named_weights, parent, damage=None):
    """Calculate an independent row-wise reference and optionally alter one stored coefficient."""
    payload, tensors, reference = {}, [], {}
    for i, (name, weight) in enumerate(named_weights):
        w = weight.detach().float().cpu()
        scale = w.abs().amax(dim=1) / 127
        scale[scale == 0] = 1
        q = torch.round(w / scale[:, None]).to(torch.int8)
        reference[name] = (q.float() * scale[:, None]).to(torch.bfloat16)
        if i == damage:
            q[0, 0] = 1 if q[0, 0] == 0 else 0
        qkey, skey = f"q{i}", f"s{i}"
        payload[qkey], payload[skey] = q, scale
        tensors.append(dict(parameter=name, q=qkey, s=skey, shape=list(w.shape)))
    save_file(payload, str(directory / "atlas-quant.safetensors"))
    declaration = dict(format="atlas-mixed-precision-v1", implementation="w8a16_row_bf16_dequant",
                       implementation_sha256=implementation_identity(), source_weight_digest=parent, tensors=tensors)
    (directory / ".atlas-quantization.json").write_text(json.dumps(declaration), encoding="utf8")
    return declaration, reference


@torch.no_grad()
def inspect_case(directory, width, depth, seed, device, damage):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(*(torch.nn.Linear(width, width, bias=False) for _ in range(depth)))
    model.to(device=device, dtype=torch.bfloat16).eval()
    inputs = torch.arange(width, device=device, dtype=torch.bfloat16).reshape(1, width)
    # Two-dimensional inputs use the ordinary linear reference on every device.
    parent = state_sha256(model, 4096)
    before = model(inputs).clone()
    weights = list(model.named_parameters())
    declaration, reference = write_sidecar(directory, weights, parent, damage)
    del weights
    receipt = mount_from_declaration(SimpleNamespace(model=model), declaration, directory, device)
    expected = before
    if damage is None:
        expected = inputs
        for w in reference.values():
            expected = torch.nn.functional.linear(expected, w.to(device))
    retained = [i for i, layer in enumerate(model) if layer.weight is not None]
    same_state = state_sha256(model, 4096) == parent
    same_output = torch.equal(model(inputs), expected)
    consistent = (receipt["status"] == "active" and not retained and not same_state if damage is None else
                  receipt["status"] == "skipped" and len(retained) == depth and same_state)
    return dict(depth=depth, width=width, seed=seed, device=str(device), damaged_layer=damage,
                status=receipt["status"], reason=receipt["reason"], retained_layers=retained,
                parent_state_equal=same_state, output_matches_reference=same_output,
                consistent=bool(consistent and same_output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=923)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.width, args.layers) < 1:
        parser.error("width and layers must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        rows = [inspect_case(Path(tmp), args.width, args.layers, args.seed, args.device, damage)
                for damage in [None, *range(args.layers)]]
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return int(any(not row["consistent"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
