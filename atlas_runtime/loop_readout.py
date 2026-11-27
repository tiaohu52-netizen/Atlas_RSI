"""Solve a small shared parameter edit from the external target gradients of both loop counts."""

import base64
import math
from collections import defaultdict
from contextlib import ExitStack

import torch
from torch.nn import functional as F

from .cooperative_lineage import digest
from .loop_channels import compact_weights, partitions, readout_weights
from .loop_compaction_study import Measurement, records, verify_recipe
from .loop_reference import target_loss
from .model_identity import state_sha256
from .parameter_edit import _digest


def capture(m, cases, count, norm):
    captured = []
    out = {}

    def before(module, inputs):
        captured.append(inputs[0].detach())

    with m.arm(f"hidden@{count}"), m.plans.plan(count), ExitStack() as scope:
        scope.callback(norm.register_forward_pre_hook(before).remove)
        for c in cases:
            ids = torch.tensor([c["prefix_ids"] + c["target_ids"][:-1]], device=m.live.device)
            m.boundary.text(input_ids=ids, use_cache=False)
            if len(captured) != 1:
                raise ValueError("expected one observable final norm per decoder execution")
            x = captured.pop()[0, -len(c["target_ids"]) :].cpu()
            out[c["id"]] = x
    return out


def fit_gradients(cases, hidden, norm, head, device, positions, by_panel=False, chunk=32):
    """Each selected source contributes one per-example mean gradient, independent of its length."""
    sums = defaultdict(list)
    examples = 0
    for c in cases:
        x = hidden[c["id"]]
        n = len(x) if positions == "all" else min(len(x), positions)
        idx = ((2 * torch.arange(n) + 1) * len(x)) // (2 * n)
        labels = torch.tensor(c["target_ids"], device=device)
        gradient = torch.zeros_like(norm.weight, dtype=torch.float64)
        for part in idx.split(chunk):
            xs = x[part].to(device)
            with torch.enable_grad():
                weight = norm.weight.detach().float().requires_grad_()
                act = torch.func.functional_call(norm, {"weight": weight}, xs)
                logits = F.linear(
                    act, head.weight.detach(), head.bias.detach() if head.bias is not None else None
                )
                loss = F.cross_entropy(logits.float(), labels[part.to(device)])
                (g,) = torch.autograd.grad(loss, weight)
            gradient.add_(g.detach().double(), alpha=len(part) / n)
        sums[c["panel"], c["group"]].append(gradient)
        examples += n
    # Tasks share weight inside their panel, panels share weight in the objective.
    panel = defaultdict(list)
    for (p, _), values in sums.items():
        v = torch.stack(values)
        panel[p].append(torch.stack([v.mean(0), v.square().mean(0)]))
    each = {k: torch.stack(v).mean(0) for k, v in panel.items()}
    stats = torch.stack(list(each.values())).mean(0)
    out = (stats[0], stats[1], examples)
    return (*out, {k: v[0] for k, v in each.items()}) if by_panel else out


def directions(grads, protocol):
    g1, v1, _ = grads[1][:3]
    g2, v2, _ = grads[2][:3]
    rms = ((v1 + v2) * 0.5).sqrt()
    denom = rms + rms.mean() * protocol["rms_floor_fraction"]
    a, b = -g1 / denom.clamp_min(1e-30), -g2 / denom.clamp_min(1e-30)
    # Remove the first-pass directional derivative using the same positive preconditioner.
    prod = g1.dot(a)
    orth = b - a * (g1.dot(b) / prod) if prod.abs() > 1e-30 else b
    all_dirs = {"shared": (a + b) * 0.5, "second": b, "second_orthogonal_to_first": orth}
    proposed = {k: all_dirs[k] for k in protocol["directions"]}
    if protocol.get("joint_panel_targets"):
        # Minimum preconditioned norm for simultaneous local changes in both losses in both panels.
        # The regularized Gram solve is only a proposal: the rounded physical weights are measured.
        panels = sorted(grads[1][3])
        gradients = torch.stack([grads[k][3][p] for p in panels for k in (1, 2)])
        scaled = gradients / denom.clamp_min(1e-30)
        gram = scaled @ gradients.T
        reg = torch.diag(gram.diag().clamp_min(1e-30) * protocol["joint_gram_ridge"])
        for i, targets in enumerate(protocol["joint_panel_targets"]):
            target = torch.tensor(list(targets) * len(panels), device=gram.device, dtype=gram.dtype)
            proposed[f"joint_{i}"] = scaled.T @ torch.linalg.solve(gram + reg, target)
    return {k: v / v.square().mean().sqrt().clamp_min(1e-30) for k, v in proposed.items()}


def encode(name, before, after):
    return dict(
        parameter=name,
        shape=list(before.shape),
        dtype=str(before.dtype),
        before_digest=_digest(before),
        after_digest=_digest(after),
        data=base64.b64encode(after.detach().contiguous().view(torch.uint8).cpu().numpy()).decode(),
    )


def losses(cases, raw, hidden, norm, head, device):
    groups = defaultdict(lambda: defaultdict(list))
    for c in cases:
        logits = head(norm(hidden[c["id"]].unsqueeze(0).to(device)))[0]
        value = target_loss(logits, c["target_ids"], raw["position_chunk"])["mean_nll_nats"]
        groups[c["panel"]][c["group"]].append(value)
    return {
        p: math.fsum(math.fsum(v) / len(v) for v in strata.values()) / len(strata)
        for p, strata in groups.items()
    }


def selection_key(panels, published):
    abs_gaps = [v - published[n][p] for n, group in panels.items() for p, v in group.items()]
    gains = [
        published["1"][p] - published["2"][p] - (panels["1"][p] - panels["2"][p])
        for p in panels["1"]
    ]
    worst = max(abs_gaps + gains)
    return (
        worst > 0,
        worst if worst > 0 else max(abs_gaps),
        sum(panels["2"].values()) / len(panels["2"]),
    )


def choose(alternatives, reference, joint):
    if not joint:
        return min(alternatives, key=lambda n: selection_key(alternatives[n], reference))
    keys = [(k, p) for k, g in reference.items() for p in g]
    values = {n: tuple(row[k][p] for k, p in keys) for n, row in alternatives.items()}

    def dominates(left, right):
        return all(a <= b for a, b in zip(left, right, strict=True)) and any(
            a < b for a, b in zip(left, right, strict=True)
        )

    frontier = [
        name for name, v in values.items() if not any(dominates(w, v) for w in values.values())
    ]

    def rank(name):
        v = alternatives[name]
        return (
            selection_key(v, reference)[0],
            max(v[k][p] - reference[k][p] for k, p in keys),
            sum(v["2"].values()) / len(v["2"]),
        )

    return min(frontier, key=rank)


@torch.no_grad()
def search(live, raw, cases, protocol, cert, prior, emit=None):
    recipe = prior["selection"]["recipe"]
    if prior["provenance"]["manifest_sha256"] != raw["reference_corpus"]["sha256"]:
        raise ValueError(
            "need the same source and selection cohort used for physical channel selection"
        )
    fit, select = partitions(cases, protocol)
    if {r["id"] for r in prior["evidence"]["selection_units"]} != {c["id"] for c in select}:
        raise ValueError("the source-level selection split changed")
    wide, _ = partitions(
        cases,
        dict(
            protocol,
            fit_per_stratum=protocol["fit_per_stratum"]
            + protocol["selection_per_stratum"]
            + protocol["extra_fit_per_stratum"],
            selection_per_stratum=0,
        ),
    )
    selected_ids = {s["id"] for s in select}
    fit = [c for c in wide if c["id"] not in selected_ids]
    counts = protocol["counts"]
    ref = prior["evidence"]["reference"]
    with ExitStack() as scope:
        m = Measurement(live, raw, cert, scope, emit)
        anchor = protocol["anchor"]
        verify_recipe(recipe, m.identities[anchor]["digest"])
        with m.weights(anchor), compact_weights(live.model, m.layout, recipe):
            if state_sha256(live.model, raw["fingerprint_chunk_bytes"]) != recipe["child_digest"]:
                raise ValueError("structural parent changed before readout fit")
            norm = m.plans.text.norm
            head = live.model.get_output_embeddings()
            name = next(k for k, w in live.model.named_parameters() if w is norm.weight)
            before = norm.weight.detach().clone()
            hidden = {k: capture(m, [*fit, *select], k, norm) for k in counts}
            joint = bool(protocol.get("joint_panel_targets"))
            grads = {
                k: fit_gradients(
                    fit,
                    hidden[k],
                    norm,
                    head,
                    live.device,
                    protocol["fit_positions"],
                    by_panel=joint,
                    chunk=protocol.get("gradient_chunk_positions", 32),
                )
                for k in counts
            }
            proposals = {"unchanged": None}
            calculated = directions(grads, protocol)
            sensitivities = (
                {
                    kind: {
                        f"{p}@{k}": float(g.dot(v)) for k in counts for p, g in grads[k][3].items()
                    }
                    for kind, v in calculated.items()
                }
                if joint
                else {}
            )
            for kind, direction in calculated.items():
                for radius in protocol["relative_steps"]:
                    after = (before.double() + radius * direction).to(before.dtype)
                    proposals[f"{kind}/{radius}"] = encode(name, before, after)
            measured = {}
            for trial, edit in proposals.items():
                with readout_weights(live.model, edit), m.arm("cached_selection"):
                    measured[trial] = {
                        str(k): losses(select, raw, hidden[k], norm, head, live.device)
                        for k in counts
                    }
                m.progress(trial=trial, source_units=len(select), panels=measured[trial])
            chosen = choose(measured, ref, joint)
            with readout_weights(live.model, proposals[chosen]):
                independent_rows = records(select)
                actual = m.measure(select, "confirmed", counts, independent_rows)
                cached = measured[chosen]
                max_delta = max(
                    abs(actual[k][p] - target)
                    for k, group in cached.items()
                    for p, target in group.items()
                )
            selection_method = "cached_readout_confirmed"
            if max_delta > protocol["max_cached_panel_error"]:
                selection_method = "standard_forward"
                for trial, patch in proposals.items():
                    with readout_weights(live.model, patch):
                        measured[trial] = m.measure(
                            select, "full/" + trial, counts, independent_rows
                        )
                chosen = choose(measured, ref, joint)
                actual = measured[chosen]
            independent = dict(
                standard=actual,
                maximum_panel_difference=max_delta,
                selection_method=selection_method,
            )
            edit = proposals[chosen]
            program = {k: recipe[k] for k in ("anchor_digest", "fold", "layers")}
            if edit:
                program["readout"] = edit
            with readout_weights(live.model, edit):
                checksum = state_sha256(live.model, raw["fingerprint_chunk_bytes"])
            result = dict(program, id=digest(program), child_digest=checksum)
        out = m.report(
            "readout_search",
            protocol,
            dict(
                reference=ref,
                alternatives=measured,
                selection_units=list(independent_rows.values()),
                calibration_units=[c["id"] for c in fit],
                gradient_target_positions={k: v[2] for k, v in grads.items()},
                stored_parameter=name,
                readout_programs=proposals,
                derivative_per_unit_rms=sensitivities,
                structural_parent=recipe["id"],
                confirmation=independent,
            ),
            dict(eligible=not selection_key(measured[chosen], ref)[0], name=chosen, recipe=result),
            len(fit) + len(select),
            cert,
        )
        out["provenance"]["reference_report_identity"] = digest(prior)
        # Decoder probes, standalone head calls on the selection cache, and fit calls are distinct work.
        out["resources"]["cached_selection_head_calls"] = m.counts["cached_selection"][
            "output_head_calls"
        ]
        limit = protocol["fit_positions"]
        per = protocol.get("gradient_chunk_positions", 32)
        out["resources"]["gradient_head_products"] = len(counts) * sum(
            math.ceil(
                (len(c["target_ids"]) if limit == "all" else min(len(c["target_ids"]), limit)) / per
            )
            for c in fit
        )
    return out
