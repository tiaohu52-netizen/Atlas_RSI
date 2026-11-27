"""Profile, fold and physically remove intermediate channels of gated feed-forward blocks."""

import base64
import hashlib
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch

from .parameter_edit import _digest


@dataclass
class Block:
    layer: int
    path: str
    mlp: torch.nn.Module

    @property
    def width(self):
        return self.mlp.down_proj.weight.shape[1]


def blocks(model, text):
    names = {m: k for k, m in model.named_modules()}
    seen = set()
    found = []
    for i, layer in enumerate(text.layers):
        m = getattr(layer, "mlp", None)
        ops = [getattr(m, k, None) for k in ("gate_proj", "up_proj", "down_proj")]
        if not all(isinstance(op, torch.nn.Linear) for op in ops):
            raise NotImplementedError(
                "needs_backend: identify the coupled gate/up output rows and down input columns"
            )
        gate, up, down = ops
        if gate.weight.shape != up.weight.shape or tuple(down.weight.shape) != tuple(
            reversed(gate.weight.shape)
        ):
            raise ValueError("incompatible gated feed-forward axes")
        for op in ops:
            key = (op.weight.device, op.weight.untyped_storage().data_ptr())
            if key in seen:
                raise NotImplementedError(
                    "needs_backend: tied feed-forward channels require a shared-axis recipe"
                )
            seen.add(key)
        found.append(Block(i, names[m], m))
    return found


def parameter_ledger(model, layout, plan):
    unique = list(model.parameters())
    mlp = [sum(p.numel() for p in b.mlp.parameters()) for b in layout]
    macs = [
        sum(getattr(b.mlp, n).weight.numel() for n in ("gate_proj", "up_proj", "down_proj"))
        for b in layout
    ]
    return dict(
        resident_parameters=sum(p.numel() for p in unique),
        resident_parameter_bytes=sum(p.numel() * p.element_size() for p in unique),
        physical_ffn_parameters=sum(mlp),
        ffn_matmul_macs_per_input_position=sum(macs[i] for i in plan),
        physical_layers=len(layout),
        physical_layer_visits=len(plan),
        intermediate_widths=[b.width for b in layout],
    )


def partitions(cases, protocol):
    groups = {}
    excluded = set(protocol.get("excluded_source_units", []))
    for c in cases:
        if excluded and c["unit"] in excluded:
            continue
        if len(c["prefix_ids"]) + len(c["target_ids"]) - 1 > protocol["maximum_fit_input_tokens"]:
            continue
        order = hashlib.sha256(f"{protocol['seed']}|{c['id']}".encode()).digest()
        groups.setdefault((c["panel"], c["group"]), []).append((order, c))
    fit = []
    select = []
    for _, group in sorted(groups.items()):
        group.sort(key=lambda v: v[0])
        n = protocol["fit_per_stratum"]
        s = protocol["selection_per_stratum"]
        if len(group) < n + s:
            raise ValueError("not enough separate calibration and selection units")
        fit.extend(c for _, c in group[:n])
        select.extend(c for _, c in group[n : n + s])
    if set(groups) != {(c["panel"], c["group"]) for c in cases}:
        raise ValueError("a source stratum has no calibration data")
    return fit, select


@torch.no_grad()
def profile(boundary, layout, cases, device, samples_per_call):
    energies = {b.path: torch.zeros(b.width, device=device, dtype=torch.float64) for b in layout}
    samples = {b.path: [] for b in layout}
    positions = {b.path: 0 for b in layout}

    def capture(block):
        def hook(module, args):
            hidden = args[0].detach().reshape(-1, block.width)
            energies[block.path].add_(hidden.float().square().sum(0, dtype=torch.float64))
            positions[block.path] += len(hidden)
            if not samples_per_call:
                return
            n = min(samples_per_call, len(hidden))
            # Midpoints place each sampled token in a different part of the true sequence.
            idx = ((torch.arange(n, device=device) * 2 + 1) * len(hidden)) // (2 * n)
            samples[block.path].append(hidden.index_select(0, idx).cpu())

        return hook

    with ExitStack() as scope:
        for b in layout:
            scope.callback(b.mlp.down_proj.register_forward_pre_hook(capture(b)).remove)
        for case in cases:
            ids = torch.tensor([case["prefix_ids"] + case["target_ids"][:-1]], device=device)
            boundary.text(input_ids=ids, use_cache=False)
    return {
        b.path: (
            energies[b.path] / positions[b.path],
            torch.cat(samples[b.path]) if samples[b.path] else None,
        )
        for b in layout
    }, positions


def fit_folds(x, removed, kept, neighbors, ridge):
    """Fit each removed activation using its most correlated retained activations through zero."""
    kept_x = x[:, kept]
    unit = kept_x / kept_x.norm(dim=0).clamp_min(1e-20)
    predictors = []
    coefficients = []
    residual = 0.0
    energy = 0.0
    n = min(neighbors, len(kept))
    for r in removed.split(128):
        y = x[:, r]
        idx = (y.T @ unit).abs().topk(n, dim=1).indices
        selected = kept[idx]
        design = x[:, selected].permute(1, 0, 2).double()
        goal = y.T.double().unsqueeze(-1)
        gram = design.transpose(1, 2) @ design
        scale = gram.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-30)
        reg = torch.eye(n, device=x.device, dtype=torch.double)[None] * scale[:, None, None] * ridge
        weights = torch.linalg.solve(gram + reg, design.transpose(1, 2) @ goal)
        residual += float((design @ weights - goal).square().sum())
        energy += float(goal.square().sum())
        predictors.extend(selected.tolist())
        coefficients.extend(weights.squeeze(-1).tolist())
    return predictors, coefficients, residual / energy if energy else 0.0


@torch.no_grad()
def channel_recipes(layout, features, protocol):
    drops = protocol["width_drops"]
    recipes = {n: [] for n in drops}
    for b in layout:
        w = b.mlp.down_proj.weight
        avg, x = features[b.path]
        score = avg * w.float().square().sum(0, dtype=torch.float64)
        order = torch.argsort(score, stable=True)
        x = x.to(device=w.device, dtype=torch.float32)
        for n in drops:
            if not 0 < n < b.width:
                raise ValueError("requested reduction must leave a nonempty intermediate axis")
            removed = order[:n].sort().values
            kept = order[n:].sort().values
            pred, coeff, residual = fit_folds(
                x, removed, kept, protocol["neighbors"], protocol["relative_ridge"]
            )
            recipes[n].append(
                dict(
                    layer=b.layer,
                    path=b.path,
                    original_width=b.width,
                    removed=removed.tolist(),
                    predictors=pred,
                    coefficients=coeff,
                    removed_proxy_energy_fraction=float(
                        score[removed].sum() / score.sum().clamp_min(1e-30)
                    ),
                    fit_activation_residual_fraction=residual,
                )
            )
    return recipes


def folded_down(weight, kept, removed, predictors, coefficients):
    packed = weight.index_select(1, kept).contiguous()
    if not predictors:
        return packed
    # Segment sums use a fixed order. Replaying a recipe must produce the same stored BF16 bytes.
    index = {k: i for i, k in enumerate(kept.tolist())}
    terms = sorted(
        (index[k], j, v)
        for j, (keys, weights) in enumerate(zip(predictors, coefficients, strict=True))
        for k, v in zip(keys, weights, strict=True)
    )
    dst = torch.tensor([a for a, _, _ in terms], device=weight.device)
    src = removed[torch.tensor([j for _, j, _ in terms], device=weight.device)]
    coef = torch.tensor([v for _, _, v in terms], device=weight.device, dtype=torch.float64)
    out, counts = dst.unique_consecutive(return_counts=True)
    ends = counts.cumsum(0) - 1
    for start in range(0, len(weight), 256):
        slab = weight[start : start + 256].index_select(1, src).double() * coef
        totals = slab.cumsum(1).index_select(1, ends)
        subtotal = torch.cat((totals[:, :1], totals[:, 1:] - totals[:, :-1]), dim=1)
        sub = packed[start : start + 256]
        sub[:, out] = (sub[:, out].double() + subtotal).to(sub.dtype)
    return packed


@contextmanager
def narrowed(layout, recipe, fold=True, text_config=None):
    """Pack all three coupled axes into smaller dense matrices; keep rollback storage on the CPU."""

    def swap(scope, param, value):
        device = param.device
        original = param.detach().to("cpu", copy=True)

        def restore():
            param.data = original.to(device)

        scope.callback(restore)
        param.data = value

    def attr(scope, obj, name, value):
        if hasattr(obj, name):
            old = getattr(obj, name)
            scope.callback(setattr, obj, name, old)
            setattr(obj, name, value)

    with torch.no_grad(), ExitStack() as scope:
        for block, row in zip(layout, recipe, strict=True):
            if (block.layer, block.path, block.width) != (
                row["layer"],
                row["path"],
                row["original_width"],
            ):
                raise ValueError("recipe and physical gated block differ")
            m = block.mlp
            dev = m.down_proj.weight.device
            removed = torch.tensor(row["removed"], device=dev, dtype=torch.long)
            if (
                not len(removed)
                or len(removed.unique()) != len(removed)
                or not (int(removed.min()) >= 0 and int(removed.max()) < block.width)
            ):
                raise ValueError("invalid removed channel coordinates")
            mask = torch.ones(block.width, device=dev, dtype=torch.bool)
            mask[removed] = False
            keep = mask.nonzero().flatten()
            if not len(keep):
                raise ValueError("all channels would be removed")
            for op in (m.gate_proj, m.up_proj):
                swap(scope, op.weight, op.weight.detach().index_select(0, keep))
                if op.bias is not None:
                    swap(scope, op.bias, op.bias.detach().index_select(0, keep))
                attr(scope, op, "out_features", len(keep))
            down = folded_down(
                m.down_proj.weight,
                keep,
                removed,
                row["predictors"] if fold else [],
                row["coefficients"] if fold else [],
            )
            swap(scope, m.down_proj.weight, down)
            attr(scope, m.down_proj, "in_features", len(keep))
            attr(scope, m, "intermediate_size", len(keep))
        widths = {b.width for b in layout}
        if text_config is not None and len(widths) == 1:
            attr(scope, text_config, "intermediate_size", widths.pop())
        yield


@contextmanager
def readout_weights(model, patch):
    if patch is None:
        yield
        return
    w = model.get_parameter(patch["parameter"])
    if (
        tuple(w.shape) != tuple(patch["shape"])
        or str(w.dtype) != patch["dtype"]
        or _digest(w) != patch["before_digest"]
    ):
        raise ValueError("readout edit differs from the addressed compact parent")
    raw = bytearray(base64.b64decode(patch["data"], validate=True))
    after = torch.frombuffer(raw, dtype=w.dtype).reshape(w.shape).to(w.device)
    if _digest(after) != patch["after_digest"]:
        raise ValueError("readout program bytes differ")
    with torch.no_grad():
        before = w.detach().clone()
        try:
            w.copy_(after)
            yield
        finally:
            w.copy_(before)


@contextmanager
def compact_weights(model, layout, recipe):
    config = getattr(getattr(model, "config", None), "text_config", None)
    with (
        narrowed(layout, recipe["layers"], recipe["fold"], text_config=config),
        readout_weights(model, recipe.get("readout")),
    ):
        yield
