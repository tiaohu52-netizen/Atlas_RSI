"""Refine a measured physical width with the same readout and restore channels when a source is harmed."""

from contextlib import ExitStack

import torch

from .cooperative_lineage import digest
from .loop_channels import compact_weights, partitions, profile, readout_weights
from .loop_compaction_study import Measurement, records, selection_key, verify_recipe
from .model_identity import state_sha256


@torch.no_grad()
def subsets(layout, features, parent, protocol):
    widths = {len(row["removed"]) for row in parent["layers"]}
    if len(widths) != 1:
        raise NotImplementedError(
            "needs_backend: refinement protocol requires a common removal count"
        )
    full = widths.pop()
    sizes = sorted(
        {max(1, full // n) for n in protocol["width_divisors"]}
        | {
            max(1, full * a // b)
            for a, b in protocol.get("additional_width_fractions", [])
            if 0 < a < b
        }
        | {full}
    )
    out = {n: [] for n in sizes}
    for block, row in zip(layout, parent["layers"], strict=True):
        w = block.mlp.down_proj.weight
        scores = features[block.path][0] * w.float().square().sum(0, dtype=torch.float64)
        indices = torch.tensor(row["removed"], device=w.device)
        order = scores[indices].argsort(stable=True)
        for n in sizes:
            if n == full:
                out[n].append(row)
                continue
            chosen = order[:n].sort().values.tolist()
            out[n].append(
                dict(
                    layer=row["layer"],
                    path=row["path"],
                    original_width=row["original_width"],
                    removed=[row["removed"][i] for i in chosen],
                    predictors=[row["predictors"][i] for i in chosen] if parent["fold"] else [],
                    coefficients=[row["coefficients"][i] for i in chosen] if parent["fold"] else [],
                    removed_proxy_energy_fraction=float(
                        scores[indices[chosen]].sum() / scores.sum().clamp_min(1e-30)
                    ),
                )
            )
    return out


@torch.no_grad()
def refine(live, raw, cases, protocol, cert, prior, emit=None):
    parent = prior["selection"]["recipe"]
    anchor = protocol["anchor"]
    fit, selected = partitions(cases, protocol)
    if prior["provenance"]["manifest_sha256"] != raw["reference_corpus"]["sha256"] or set(
        c["id"] for c in selected
    ) != set(r["id"] for r in prior["evidence"]["selection_units"]):
        raise ValueError("width refinement needs the original selection corpus and split")
    reference = prior["evidence"]["reference"]
    counts = protocol["counts"]
    observed = records(selected)
    with ExitStack() as scope:
        m = Measurement(live, raw, cert, scope, emit)
        verify_recipe(parent, m.identities[anchor]["digest"])
        dense = m.ledger(counts)
        with m.weights(anchor):
            with m.arm("calibration"), m.plans.plan(protocol["fit_loop_count"]):
                features, pos = profile(m.boundary, m.layout, fit, live.device, 0)
            choices = subsets(m.layout, features, parent, protocol)
            del features
            runs = []
            programs = {}
            with readout_weights(live.model, parent.get("readout")):
                control = m.measure(selected, "dense_readout", counts, observed)
            for n, layers in choices.items():
                name = f"width_{n}"
                program = {
                    k: parent[k] for k in ("anchor_digest", "fold", "readout") if k in parent
                }
                program["layers"] = layers
                with compact_weights(live.model, m.layout, program):
                    ledger = m.ledger(counts)
                    # Normal physical forwards give each actual width the same external evidence.
                    panels = m.measure(selected, name, counts, observed)
                programs[name] = program
                runs.append(dict(name=name, drop=n, panels=panels, ledger=ledger))
            chosen = min(runs, key=lambda r: selection_key(r, reference))
            program = programs[chosen["name"]]
            with compact_weights(live.model, m.layout, program):
                child = state_sha256(live.model, raw["fingerprint_chunk_bytes"])
            if chosen["drop"] == max(choices) and child != parent["child_digest"]:
                raise RuntimeError("same physical width failed to reproduce its earlier child")
        out = m.report(
            "width_refinement",
            protocol,
            dict(
                dense_ledger=dense,
                reference=reference,
                dense_calibrated_control=control,
                calibration_units=[c["id"] for c in fit],
                activation_positions=pos,
                selection_units=list(observed.values()),
                alternatives=runs,
                parent_recipe_id=parent["id"],
            ),
            dict(
                name=chosen["name"],
                eligible=not selection_key(chosen, reference)[0],
                recipe=dict(program, id=digest(program), child_digest=child),
            ),
            len(fit) + len(selected),
            cert,
        )
        out["provenance"]["reference_report_identity"] = digest(prior)
        return out
