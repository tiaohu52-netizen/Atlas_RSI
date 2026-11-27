"""Prepare causal decoder specimens and train readout candidates; Atlas selects and audits them."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from atlas_runtime import synth
from atlas_runtime.group_quant import encode, signed_limit
from atlas_runtime.quantization_study import sequence_ids
from atlas_runtime.specimens.quantized_readout import activation_grid, pack_codes


class ChannelScaledHead(torch.nn.Module):
    """Change hidden channel units while preserving the readout of every input in real arithmetic."""
    def __init__(self, linear, gain):
        super().__init__()
        if (linear.bias is not None or gain.shape != (linear.in_features,) or
                not torch.isfinite(gain).all() or (gain <= 0).any()):
            raise ValueError("expected a bias-free head and one positive gain per input")
        self.register_buffer("gain", gain)
        self.register_buffer("weight", linear.weight.detach() / gain)

    def forward(self, hidden):
        return (hidden * self.gain) @ self.weight.T


def token_panel(recipe, vocab, length, seen):
    rng = torch.Generator().manual_seed(recipe["seed"])
    count, repeat = recipe["sequences"], recipe.get("repeat_probability", 0.)
    if not 0 <= repeat <= 1 or count < 1 or vocab < 2 or length < 1:
        raise ValueError("invalid token sampling parameters")
    sequences = []
    for _ in range(30 * count):
        tokens = torch.randint(vocab, (length,), generator=rng)
        copies = torch.rand(length - 1, generator=rng) < repeat
        for position in range(1, length):
            if copies[position - 1]:
                tokens[position] = tokens[position - 1]
        key = tuple(tokens.tolist())
        if key not in seen:
            seen.add(key)
            sequences.append(tokens)
        if len(sequences) == count:
            return torch.stack(sequences)
    raise ValueError("sampling budget exhausted before obtaining distinct token sequences")


def train_grid(inputs, weight, logits, grid, modes, training):
    inputs, weight, logits = inputs.detach(), weight.detach(), logits.detach()
    alpha = grid.get("alpha")
    diagonal = None
    if alpha is not None:
        if not 0 <= alpha <= 1:
            raise ValueError("SmoothQuant alpha must be between zero and one")
        xmax = inputs.abs().amax((0, 1))
        wmax = weight.abs().amax(0)
        # An unused or identically zero channel can keep its original units.
        diagonal = torch.where((xmax > 0) & (wmax > 0), xmax.pow(alpha) / wmax.pow(1-alpha),
                               torch.ones_like(xmax))
        inputs, weight = inputs / diagonal, weight * diagonal
    bits, group = grid["bits"], grid["group"]
    initial, scales = encode(weight, bits, group)
    expanded = scales.repeat_interleave(min(group, weight.shape[1]), dim=1)[:, :weight.shape[1]]
    unit_weight = weight / expanded
    limit = signed_limit(bits)
    x = activation_grid(inputs, grid.get("activation_bits"))
    logp = logits.double().log_softmax(-1)
    generator = torch.Generator().manual_seed(training["seed"])
    batches = [torch.randperm(len(x), generator=generator)[:training["batch_sequences"]]
               for _ in range(training["steps"])]
    checkpoints = set(training.get("checkpoints", [])) | {len(batches)}
    if any(m != "ptq" for m in modes) and (not batches or min(checkpoints) <= 0 or max(checkpoints) > len(batches)):
        raise ValueError("training checkpoints must be positive and within the step budget")
    if batches and not 1 <= training["batch_sequences"] <= len(x):
        raise ValueError("training batch must fit within the available sequences")

    def snapshot(units, current_scales, mode, step, first=None, last=None):
        current_scales = current_scales.detach()
        factors = current_scales.repeat_interleave(min(group, weight.shape[1]), dim=1)[:, :weight.shape[1]]
        # With fixed scales, use exactly the normalized master weights seen by the training forward.
        coordinates = units.detach()
        if mode == "learned_scale":
            coordinates = coordinates / (factors / expanded)
        codes = coordinates.round().clamp(-limit, limit).to(torch.int8)
        tensors = dict(packed=pack_codes(codes, bits), scales=current_scales.contiguous())
        if diagonal is not None:
            tensors["diagonal"] = diagonal
        key = mode if step == len(batches) or mode == "ptq" else f"{mode}-step{step}"
        receipt = dict(mode=mode, steps=step, changed_codes=int((initial != codes).sum()),
                       changed_scales=int((scales != current_scales).sum()), first_batch_kl=first, last_batch_kl=last)
        return key, tensors, receipt

    for mode in modes:
        units = unit_weight.clone()
        if mode == "ptq":
            yield snapshot(units, scales, mode, 0)
            continue
        if mode not in ("activation_only", "qat", "learned_scale"):
            raise ValueError(f"unknown training arm {mode!r}")
        units.requires_grad_(True)
        params = [{"params": [units], "lr": training["step_in_grid_units"]}]
        if mode == "learned_scale":
            log_scale = torch.zeros_like(scales, requires_grad=True)
            params.append({"params": [log_scale], "lr": training["log_scale_step"]})
        optimizer = torch.optim.Adam(params)
        first_loss = None
        for step, idx in enumerate(batches, 1):
            factors = expanded
            coords = units
            if mode == "learned_scale":
                actual = scales * log_scale.exp()
                factors = actual.repeat_interleave(min(group, weight.shape[1]), dim=1)[:, :weight.shape[1]]
                coords = units / (factors / expanded)
            bounded = coords.clamp(-limit, limit)
            if mode != "activation_only":
                # Identical rounded values in the forward pass, clipped straight-through derivative.
                bounded = bounded.round().detach() + (bounded - bounded.detach())
            z = x[idx] @ (bounded * factors).T
            loss = (logp[idx].exp() * (logp[idx] - z.double().log_softmax(-1))).sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if first_loss is None:
                first_loss = float(loss.detach())
            if step in checkpoints:
                actual = scales * log_scale.detach().exp() if mode == "learned_scale" else scales
                yield snapshot(units, actual, mode, step, first_loss, float(loss.detach()))


def artifact(root, path, tensors):
    filename = root / path
    save_file({k: v.contiguous() for k, v in tensors.items()}, filename)
    return dict(path=path.as_posix(), sha256=hashlib.sha256(filename.read_bytes()).hexdigest())


def prepare(recipe, directory):
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {key: recipe[key] for key in ("seed", "selection_panel", "bootstrap_draws")}
    manifest["cases"] = []
    for model_spec in recipe["models"]:
        model = getattr(synth, model_spec["factory"])(**model_spec["config"]).eval()
        width, vocab = model.lm_head.in_features, model.lm_head.out_features
        seen = set()
        panels = {k: token_panel(v, vocab, recipe["length"], seen) for k, v in recipe["panels"].items()}
        with torch.no_grad():
            encoded = {k: model.encode(tokens) for k, tokens in panels.items()}
            references = {k: model(tokens).logits for k, tokens in panels.items()}
        order = torch.randperm(width, generator=torch.Generator().manual_seed(model_spec["config"]["seed"]))
        for view in recipe["views"]:
            name = model_spec["id"] + "-" + view["id"]
            sub = Path(name)
            (directory / sub).mkdir()
            gain = torch.ones(width)
            count = view["channels_each"]
            if count < 0 or 2 * count > width or view["gain"] <= 0:
                raise ValueError("invalid reciprocal channel gains")
            gain[order[:count]], gain[order[count:2*count]] = view["gain"], 1. / view["gain"]
            head = ChannelScaledHead(model.lm_head, gain)
            inputs = {k: h * gain for k, h in encoded.items()}
            case = dict(id=name, training_sequences=sequence_ids(panels["train"]),
                        parent=artifact(directory, sub/"parent.safetensors", {"weight": head.weight}),
                        max_head_bytes=int(head.weight.numel() * recipe["head_bits_per_weight"] / 8),
                        candidates=[], panels={})
            if case["max_head_bytes"] < 0:
                raise ValueError("negative head payload budget")
            for k, tokens in panels.items():
                if k != "train":
                    case["panels"][k] = artifact(directory, sub/(k+".safetensors"),
                                                 dict(tokens=tokens, inputs=inputs[k], logits=references[k]))
            for grid in recipe["grids"]:
                modes = grid["modes"]
                for mode, tensors, receipt in train_grid(inputs["train"], head.weight, references["train"],
                                                         grid, modes, recipe["training"]):
                    key = grid["id"] + "-" + mode
                    arm = dict(id=key, bits=grid["bits"], group=grid["group"],
                               activation_bits=grid.get("activation_bits"), training=receipt,
                               **artifact(directory, sub/(key+".safetensors"), tensors))
                    if mode != "ptq" and "ptq" in modes:
                        arm["compare_to"] = grid["id"] + "-ptq"
                    case["candidates"].append(arm)
            manifest["cases"].append(case)
    (directory/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    (directory/"recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf8")
    steps = []
    for panel in [recipe["selection_panel"], *recipe["audit_panels"]]:
        step = dict(id=panel, kind="worker", options={"device": "cpu"},
                    request=dict(op="quantization_study", manifest=str((directory/"manifest.json").resolve()),
                                 panel=panel))
        if steps:
            step["bindings"] = {"frozen": dict(kind="step", step=recipe["selection_panel"],
                                               schema="application/json", pointer="/freeze")}
        steps.append(step)
    task = dict(id=recipe["id"], goal="按实际存储预算选择整数读出头，复测独立输入和重复上下文", budget=len(steps), steps=steps)
    (directory/"task.json").write_text(json.dumps(task, indent=2, ensure_ascii=False), encoding="utf8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    prepare(json.loads(args.recipe.read_bytes()), args.directory)
    print(args.directory / "task.json")
