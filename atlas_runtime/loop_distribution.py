"""Calibrate loop-exit measurements using output distributions of fixed weight versions."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import hashlib

import torch

from .contract.generated import schema_id
from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .cooperative_regions import transaction
from .cooperative_study import integer, number, text
from .loop_campaign_state import frozen_versions
from .loop_distribution_readout import Readout, distributions, hidden_metrics
from .loop_distribution_stats import ESTIMANDS, fit_bounds, panels
from .loop_weight_edit import resident
from .model_identity import state_sha256


def validate(raw):
    for key in (
        "input_tokens",
        "max_elements",
        "max_regions",
        "fingerprint_chunk_bytes",
        "position_chunk",
    ):
        integer(raw[key], 1, key)
    for key in ("model", "device", "root_digest"):
        text(raw[key], key)
    versions = raw["versions"]
    names = ["root"] + [text(v["name"], "frozen version") for v in versions]
    identities = [raw["root_digest"]] + [text(v["digest"], "weight state digest") for v in versions]
    if not versions or len(names) != len(set(names)) or len(identities) != len(set(identities)):
        raise ValueError("require distinct named frozen versions and original-relative patches")
    for v in versions:
        if (
            v["patch"]["base_model_digest"] != raw["root_digest"]
            or v["patch"]["parent_chain"] != raw["root_digest"]
        ):
            raise ValueError("every distribution readout patch must start at the declared original")
    cs = raw["contexts"]
    protocol = raw["protocol"]
    if (
        not cs
        or len({c["id"] for c in cs}) != len(cs)
        or len({c["document_sha256"] for c in cs}) != len(cs)
        or not {"fit", "audit"} <= {c["split"] for c in cs}
    ):
        raise ValueError("fit and audit require distinct source files")
    for c in cs:
        for k in ("id", "split", "group", "document_sha256", "text"):
            text(c[k], k)
        integer(c["character_offset"], 0, "character_offset")
        if (
            integer(c.get("input_tokens", raw["input_tokens"]), 1, "input_tokens")
            > raw["input_tokens"]
        ):
            raise ValueError("context exceeds the declared input cap")
    threshold = number(protocol["drift_threshold"], "hidden-drift threshold")
    if (
        threshold <= 0
        or protocol["fit_split"] != "fit"
        or protocol["primary_audit"] != "audit"
        or set(protocol["conditional_estimands"]) != set(ESTIMANDS)
        or dict(Counter(c["split"] for c in cs)) != protocol["splits"]
    ):
        raise ValueError("invalid frozen conditional protocol or panels")


@torch.no_grad()
def measure(live, rows, raw, emit=None):
    if live.base_model_digest != raw["root_digest"]:
        raise ValueError("loaded model differs from the declared original")
    frozen = None
    measured = []
    with ExitStack() as scope:
        scope.enter_context(isolate_torch_rng(live.model))
        instrument = Readout(live, scope)
        edited, verified = frozen_versions(live, instrument.boundary.allowed, raw)
        states = {"root": {}, **edited}
        identities = {"root": dict(digest=live.base_model_digest, patch_id=None), **verified}
        fit = [r for r in rows if r["split"] == "fit"]
        longest = max(fit, key=lambda r: len(r["ids"]))
        matched = {}
        for name, state in states.items():
            controls = {}
            with transaction(list(state.values())):
                for length in sorted({len(r["ids"]) for r in rows}):
                    if length > len(longest["ids"]):
                        controls[str(length)] = dict(
                            mode="official", reason="no fit-only control of this length"
                        )
                        continue
                    tokens = torch.tensor([longest["ids"][:length]], device=live.device)
                    controls[str(length)] = dict(
                        source_fit_id=longest["id"], **instrument.match(tokens)
                    )
            matched[name] = controls

        def observe(row):
            tokens = torch.tensor([row["ids"]], device=live.device)
            logits = {}
            hidden = {}
            teacher = None
            for name, state in states.items():
                paired = matched[name][str(tokens.shape[1])]["mode"] == "paired_head"
                with transaction(list(state.values())):
                    outputs, exits, check = instrument.both(tokens, paired)
                if name == "root":
                    teacher = exits
                hidden[name] = dict(
                    **hidden_metrics(exits, teacher), first_exit_plan_max_abs_difference=check
                )
                logits[name, 1], logits[name, 2] = outputs
            values = distributions(logits, raw["position_chunk"])
            return dict(
                id=row["id"],
                group=row["group"],
                split=row["split"],
                document_sha256=row["document_sha256"],
                character_offset=row["character_offset"],
                input_positions=tokens.shape[1],
                input_ids_digest=digest(list(row["ids"])),
                vocabulary=logits["root", 2].shape[-1],
                versions={name: {**hidden[name], **values[name]} for name in states},
            )

        for is_fit in (True, False):
            for row in fit if is_fit else [r for r in rows if r["split"] != "fit"]:
                result = observe(row)
                measured.append(result)
                if emit:
                    emit("window", len(measured), {"id": row["id"], "panel": row["split"]})
            if is_fit:
                frozen = fit_bounds(measured, states, raw["protocol"]["drift_threshold"])
                frozen["digest"] = digest(frozen)
                if emit:
                    emit("fit_frozen", len(measured), frozen)
        restored = state_sha256(live.model, raw["fingerprint_chunk_bytes"])
        if restored != live.base_model_digest or live.position != 0:
            raise RuntimeError(
                "readout did not restore the frozen parent or advanced the token stream"
            )
        counts = instrument.counts
        resources = dict(
            decoder_forwards=counts["decoder_forwards"],
            output_head_calls=counts["output_head_calls"],
            control_decoder_forwards=counts["control_decoder_forwards"],
            control_head_calls=counts["control_output_head_calls"],
            emitted_tokens=live.position,
            windows=len(rows),
            input_positions=sum(len(r["ids"]) for r in rows),
        )
        if resources["decoder_forwards"] - resources["control_decoder_forwards"] != 2 * len(
            states
        ) * len(rows):
            raise RuntimeError("decoder evidence does not cover both plans of every frozen state")
        expected_heads = sum(
            1 if matched[name][str(len(row["ids"]))]["mode"] == "paired_head" else 2
            for row in rows
            for name in states
        )
        if resources["output_head_calls"] - resources["control_head_calls"] != expected_heads:
            raise RuntimeError(
                "output-head evidence does not cover every paired full vocabulary readout"
            )
        provenance = dict(
            restored_root_digest=restored,
            study_digest=digest(raw),
            torch_version=str(torch.__version__),
            device=str(live.device),
            provider_sha256=hashlib.sha256(
                Path(instrument.plans.provider.__file__).read_bytes()
            ).hexdigest(),
            physical_plans={str(k): list(v[0]) for k, v in instrument.plans.plans.items()},
            vocabulary=measured[0]["vocabulary"],
            forward_mode="no cache, fixed input, complete suffix and final normalization",
            estimator="Natural-log KL(reference || compared), FP64 full-vocabulary log-softmax at each input position",
            kl_references={
                "loop_shortening": "version:2 || version:1",
                "final_preservation": "root:2 || version:2",
                "first_to_teacher": "root:2 || version:1",
            },
        )
    return dict(
        schema=schema_id("loop_distribution"),
        model=live.spec,
        versions=identities,
        protocol=raw["protocol"],
        provenance=provenance,
        matched_logits=matched,
        calibration=frozen,
        panels=panels(measured, list(states), frozen),
        rows=measured,
        resources=resources,
        uncertainty="The fit maximum is an empirical window-mean bound evaluated on the stated documents and versions. Population, novel edits and task-level outcomes remain undetermined.",
    )


def run(worker, req, emit=None):
    raw = req["study"]
    if "reference_corpus" in raw:
        from .loop_reference import run_reference

        return run_reference(worker, req, emit)
    validate(raw)
    with resident(worker, req, raw) as (live, rows):
        return measure(live, rows, raw, emit)
