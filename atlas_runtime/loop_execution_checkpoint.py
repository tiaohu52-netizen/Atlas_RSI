"""Materialize an independently confirmed execution profile without modifying the source weights or program."""

import gc
import json
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

import torch

from .adapters import registry
from .contract.generated import schema_id
from .cooperative_lineage import digest
from .loop_compact_checkpoint import put
from .loop_graph_profile import implementation_digest
from .loop_graph_study import measured_scope, one_arm
from .loop_handoff_checkpoint import copy_payload
from .loop_layout import loop_plans
from .loop_replay import timing_panel


def measured_load(worker, spec, raw, cases, protocol):
    begin = time.perf_counter()
    loaded = worker.load(spec)
    seconds = time.perf_counter() - begin
    try:
        model = loaded.model
        plans = loop_plans(model)
        measured_scope(raw, model, plans)

        def memory():
            torch.cuda.synchronize(worker.device)
            free, total = torch.cuda.mem_get_info(worker.device)
            return dict(
                allocated=torch.cuda.memory_allocated(worker.device),
                reserved=torch.cuda.memory_reserved(worker.device),
                device_used=total - free,
                device_total=total,
            )

        start_memory = memory()
        torch.cuda.reset_peak_memory_stats(worker.device)
        timings = []
        visits = Counter()

        def count(module, args):
            visits["decoder_forwards"] += 1

        def head(module, args):
            visits["output_head_calls"] += 1

        hc = plans.text.register_forward_pre_hook(count)
        hh = model.get_output_embeddings().register_forward_pre_hook(head)
        records = []
        try:
            for n in protocol["verify_loop_counts"]:
                with plans.plan(n):
                    for case in cases:
                        elapsed, proof = one_arm(
                            model,
                            worker.device,
                            case,
                            protocol["decode_warmup"],
                            protocol["decode_steps"],
                            True,
                        )
                        records.append(
                            dict(unit=case["unit"], id=case["id"], loop_count=n, **proof)
                        )
                        timings.append(dict(unit=case["unit"], loop_count=n, **elapsed))
        finally:
            hc.remove()
            hh.remove()
        meta = loaded.meta.get("loop_execution", {})
        return (
            records,
            dict(visits),
            dict(
                profile=meta,
                parameters=sum(p.numel() for p in model.parameters()),
                weight_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
                load_seconds=seconds,
                before=start_memory,
                after=memory(),
                peak_allocated=torch.cuda.max_memory_allocated(worker.device),
                peak_reserved=torch.cuda.max_memory_reserved(worker.device),
                cached_timings=timings,
            ),
        )
    finally:
        worker.unload(spec)


@torch.no_grad()
def export(worker, raw, cases, protocol, audit, reference):
    recipe = audit["selection"]["recipe"]
    if (
        audit["action"] != "decode_graph"
        or not audit["selection"]["accepted"]
        or not audit["provenance"]["selected_report"]
        or reference["action"] != "graph_reference"
        or not reference["selection"]["accepted"]
        or reference["provenance"]["audit_report"] != digest(audit)
        or reference["selection"]["recipe"] != recipe
        or audit["baseline"]["digest"] != raw["weight_digest"]
        or recipe["program_id"] != raw.get("program_id")
        or audit["provenance"]["implementation_sha256"] != implementation_digest(recipe.get("capture_regions"))
    ):
        raise ValueError(
            "execution export requires matched independently timed and complete-reference receipts"
        )
    src = Path(registry.declared_location("hf", raw["model"])).resolve(strict=True)
    dest = Path(protocol["destination"]).resolve()
    if dest.exists() or src in dest.parents or dest in src.parents:
        raise ValueError("execution export needs an unused, separate checkpoint directory")
    sample, _ = timing_panel(cases, protocol)
    before, parent_cost, parent_info = measured_load(worker, raw["model"], raw, sample, protocol)
    gc.collect()
    file = ".atlas-loop-execution.json"
    previous = json.loads((src / file).read_bytes()) if (src / file).is_file() else {}
    certs = previous.get(
        "certificates", [previous["certificate"]] if "certificate" in previous else []
    )
    cert = dict(
        accepted=True,
        recipe=recipe,
        provenance={
            k: audit["provenance"][k]
            for k in (
                "device",
                "torch_version",
                "capability",
                "implementation_sha256",
                "provider_sha256",
            )
        },
        evidence_sha256=digest(audit).removeprefix("sha256:"),
        reference_sha256=digest(reference).removeprefix("sha256:"),
    )
    # Declared operator certificates were mounted during selection and audit and
    # are therefore captured inside the graph regions; the exported profile
    # carries them so a normal load rebinds them before the graph mounts.
    for certificate in audit.get("provenance", {}).get("operator_certificates") or []:
        if not certificate.get("accepted"):
            raise ValueError("declared operator certificate was not accepted")
        name = certificate["recipe"]["implementation"]
        if name not in (audit.get("provenance", {}).get("declared_operators") or []):
            raise ValueError(f"declared operator {name} has no mount receipt")
        certs = [c for c in certs if c["recipe"]["implementation"] != name] + [certificate]
    certs = [c for c in certs if c["recipe"]["implementation"] != recipe["implementation"]] + [cert]
    profile = dict(
        format="atlas-loop-execution-v2",
        certificates=certs,
        weight_digest=raw["weight_digest"],
        fingerprint_chunk_bytes=raw["fingerprint_chunk_bytes"],
    )
    count = Counter(reflinked=0, copied=0, shared_tensor_files=0)
    shared = protocol.get("tensor_storage") == "shared_immutable"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".atlas-execution-", dir=dest.parent) as td:
        staged = Path(td) / dest.name
        exclude = {
            ".git",
            ".cache",
            "__pycache__",
            file,
            ".atlas-execution-variant.json",
            ".download-receipt.json",
        }
        shutil.copytree(
            src,
            staged,
            copy_function=lambda a, b: copy_payload(a, b, count, shared),
            ignore=lambda path, names: (
                set(names) & (exclude if Path(path) == src else {"__pycache__"})
            ),
        )
        put(staged / file, profile)
        after, child_cost, child_info = measured_load(
            worker, registry.compose("hf", staged), raw, sample, protocol
        )
        if (
            before != after
            or parent_info["parameters"] != child_info["parameters"]
            or parent_info["weight_bytes"] != child_info["weight_bytes"]
        ):
            raise RuntimeError(
                "saved execution program changed weights, logits or virtual cache state"
            )
        active = child_info["profile"].get("operators", {})
        if any(
            active.get(c["recipe"]["implementation"], {}).get("status") != "active" for c in certs
        ) or not active[recipe["implementation"]]["calls"].get("replays"):
            raise RuntimeError("normal checkpoint loading did not replay every saved operator")
        manifest = dict(
            source=str(src),
            destination=str(dest),
            weight_digest=raw["weight_digest"],
            program_id=raw.get("program_id"),
            mathematical_model_digest=digest(
                {"weights": raw["weight_digest"], "handoff": raw.get("program_id")}
            ),
            execution_profile_digest=digest(profile),
            source_profile_digest=digest(previous),
            resident_parameters=child_info["parameters"],
            resident_parameter_bytes=child_info["weight_bytes"],
            added_parameters=0,
            tensor_storage=protocol.get("tensor_storage", "independent"),
            certified_by=cert,
            **count,
        )
        put(staged / ".atlas-execution-variant.json", manifest)
        if dest.exists():
            raise FileExistsError(dest)
        staged.rename(dest)
    return dict(
        schema=schema_id("loop_efficiency"),
        action="execution_export",
        model=registry.compose("hf", dest),
        baseline=audit["baseline"],
        protocol=protocol,
        evidence=dict(
            manifest=manifest,
            parent=before,
            reloaded=after,
            parent_load=parent_info,
            child_load=child_info,
        ),
        selection=dict(accepted=True, verified_load=True, recipe=recipe),
        resources=dict(
            windows=len(sample),
            decoder_forwards=parent_cost["decoder_forwards"] + child_cost["decoder_forwards"],
            output_head_calls=parent_cost["output_head_calls"] + child_cost["output_head_calls"],
            root_forwards=0,
            emitted_tokens=0,
        ),
        provenance=dict(
            audit_report=digest(audit),
            reference_report=digest(reference),
            manifest_sha256=raw["reference_corpus"]["sha256"],
        ),
    )
