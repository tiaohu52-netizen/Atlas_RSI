"""Confirm two separately stored edited checkpoints on external reference targets through their default loader."""

import gc
from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace

import torch

from .adapters import registry
from .contract.generated import schema_id
from .loop_compaction_study import (
    Measurement,
    audit_contrasts,
    check_source_overlap,
    read_artifact,
    records,
)
from .loop_reference import check_tokenizer
from .loop_reference_stats import position_contrasts
from .model_identity import state_sha256


def inspect_checkpoint(worker, checkpoint, name, raw, cases, protocol, rows, emit):
    spec = checkpoint["model"]
    check_tokenizer(dict(raw, model=spec))
    loaded = worker.load(spec)
    try:
        actual = state_sha256(loaded.model, raw["fingerprint_chunk_bytes"])
        if actual != checkpoint["digest"]:
            raise ValueError(f"{name}: materialized weights differ from the locked checkpoint")
        live = SimpleNamespace(model=loaded.model, device=worker.device)
        with ExitStack() as scope:
            m = Measurement(live, raw, None, scope, emit, replay_edits=False)
            program = getattr(m.plans.text, "_atlas_handoff_program_id", None)
            if program != checkpoint.get("program_id"):
                raise ValueError(f"{name}: loaded loop program differs from its declared identity")
            m.position_bins = protocol.get("position_bins", 0)
            m.hash_arms = set(protocol.get("hash_full_logit_arms", []))
            ledger = m.ledger(protocol["counts"])
            m.measure(cases, name, protocol["counts"], rows)
            if (
                m.counts["root"]
                or state_sha256(loaded.model, raw["fingerprint_chunk_bytes"]) != actual
            ):
                raise RuntimeError("checkpoint changed during direct measurement")
            return (
                ledger,
                dict(m.counts),
                dict(
                    model=spec,
                    digest=actual,
                    program_id=program,
                    handoff_calls=m.handoff_visits,
                    default_execution=loaded.meta.get("loop_execution", {"status": "provider"}),
                ),
            )
    finally:
        worker.unload(spec)


@torch.no_grad()
def confirm(worker, raw, cases, protocol, emit=None, exported=None):
    checkpoints = dict(protocol["checkpoints"])
    recipe = raw["protocol"].get("locked_physical_recipe")
    if exported:
        receipt = read_artifact(exported)
        if (
            receipt["action"] not in ("channel_export", "handoff_export")
            or not receipt["selection"]["verified_load"]
        ):
            raise ValueError("confirmation requires a verified checkpoint export")
        manifest = receipt["evidence"]["manifest"]
        child = dict(model=registry.compose("hf", manifest["destination"]), digest=manifest["child_digest"])
        if receipt["action"] == "handoff_export":
            child["program_id"] = manifest["recipe_id"]
        if "compact" in checkpoints and checkpoints["compact"] != child:
            raise ValueError("direct checkpoint and typed export address different weights")
        checkpoints["compact"] = child
        if recipe and recipe != manifest["recipe_id"]:
            raise ValueError("precommitted program and exported program differ")
        recipe = manifest["recipe_id"]
    names = (
        ("published", "earlier", "compact")
        if "earlier" in checkpoints
        else ("published", "compact")
    )
    if (
        set(checkpoints) != set(names)
        or any(checkpoints[n]["digest"] == raw.get("root_digest") for n in names)
        or len({(checkpoints[n]["digest"], checkpoints[n].get("program_id")) for n in names})
        != len(names)
        or (
            "locked_child_digest" in raw["protocol"]
            and checkpoints["compact"]["digest"] != raw["protocol"]["locked_child_digest"]
        )
    ):
        raise ValueError(
            "direct confirmation needs two distinct edited checkpoints and a precommitted child"
        )
    exclusions = []
    for ref in protocol["excluded_manifests"]:
        earlier = read_artifact(ref)
        exclusions.append(
            dict(
                sha256=ref["sha256"],
                previous_units=len(earlier),
                overlap=check_source_overlap(cases, earlier),
            )
        )
    rows = records(cases)
    ledger = {}
    identities = {}
    resources = {}
    for name in names:
        ledger[name], counts, identities[name] = inspect_checkpoint(
            worker, checkpoints[name], name, raw, cases, protocol, rows, emit
        )
        resources.update({k: v for k, v in counts.items() if k != "root"})
        gc.collect()
    observed = list(rows.values())
    base = raw["protocol"]
    contrasts = audit_contrasts(
        observed, "published", "earlier" if "earlier" in checkpoints else None, base
    )
    evidence = dict(
        rows=observed,
        contrasts=contrasts,
        dense_ledger=ledger["published"],
        compact_ledger=ledger["compact"],
        checkpoints=identities,
    )
    if "earlier" in ledger:
        evidence["earlier_ledger"] = ledger["earlier"]
    for pair in protocol.get("equal_full_logit_pairs", []):
        a, b = pair
        agreed = sum(r["full_logits"][a] == r["full_logits"][b] for r in observed)
        evidence.setdefault("full_logit_agreement", []).append(
            dict(
                arms=pair,
                units=len(observed),
                exact_units=agreed,
                target_positions=sum(r["target_tokens"] for r in observed),
                all_equal=agreed == len(observed),
            )
        )
    if protocol.get("position_bins"):
        evidence["loop_by_reference_position"] = position_contrasts(
            observed, protocol["position_bins"], base
        )
    total = sum((Counter(c) for c in resources.values()), Counter())
    return dict(
        schema=schema_id("loop_efficiency"),
        action="checkpoint_reference",
        model=checkpoints["compact"]["model"],
        baseline=identities["published"],
        protocol=protocol,
        evidence=evidence,
        resources=dict(
            windows=len(cases),
            target_positions=sum(v["target_tokens"] for v in observed),
            by_arm=resources,
            decoder_forwards=total["decoder_forwards"],
            output_head_calls=total["output_head_calls"],
            emitted_tokens=0,
            root_forwards=0,
        ),
        selection=dict(recipe_id=recipe, child_digest=checkpoints["compact"]["digest"]),
        provenance=dict(
            manifest_sha256=raw["reference_corpus"]["sha256"],
            source_sha256=raw["sources"],
            tokenizer=raw["tokenizer"],
            excluded_cohorts=exclusions,
            sampling_unit="parent or document",
            child_precommitted_in_source_protocol="locked_child_digest" in base,
        ),
    )
