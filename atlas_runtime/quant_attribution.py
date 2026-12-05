"""Attribute the deployed quantization quality cost group by group.

Each attribution arm loads the mixed-precision checkpoint in its own worker
process, hides the declaration so no automatic mount fires, and mounts a
filtered declaration subset — only the declared group's tensors — through the
same verified ``mount_from_declaration`` path. The BF16 arm loads the
same-weights parent checkpoint untouched. The comparison pairs each arm against
the BF16 arm on identical frozen tokens: NLL delta with the frozen bound,
graph decode timing, and the realized resident bytes of that group alone.
"""

import hashlib
import json
import math
import os
import random
from pathlib import Path

import torch

from .adapters import registry
from .contract.generated import schema_id
from .loop_quant_mount import implementation_identity, mount_from_declaration
from .loop_replay import cached_replay, speed_summary, timing_panel
from .model_identity import state_sha256


ARM_REPORT_ACTION = "quant_deploy_arm"


@torch.no_grad()
def arm_study(worker, raw, cases, protocol, emit=None):
    spec = raw["model"]
    patterns = raw.get("mount_patterns") or None
    checkpoint_dir = Path(registry.declared_location("hf", spec))
    declaration_path = checkpoint_dir / ".atlas-quantization.json"
    hidden_path = declaration_path.with_suffix(".json.attribution")
    if patterns:
        if not declaration_path.is_file() or hidden_path.exists():
            raise ValueError("attribution requires an available checkpoint declaration")
        os.rename(declaration_path, hidden_path)
    loaded = None
    try:
        loaded = worker.load(spec)
        model = loaded.model
        device = worker.device
        program_ids = sorted({identity for module in model.modules()
                              if (identity := getattr(module, "_atlas_handoff_program_id", None))})
        program_id = raw.get("program_id") or (program_ids[0] if len(program_ids) == 1 else None)
        if program_id and program_id not in program_ids:
            raise ValueError("attribution arm differs from the declared execution program")
        mount_receipt = None
        if patterns:
            declaration = json.loads(hidden_path.read_bytes())
            subset = dict(
                declaration,
                tensors=[
                    t
                    for t in declaration["tensors"]
                    if any(pattern in t["parameter"] for pattern in patterns)
                ],
            )
            if not subset["tensors"]:
                raise ValueError("attribution patterns matched no declared tensor")
            mount_receipt = mount_from_declaration(
                loaded, subset, checkpoint_dir, device
            )
            if mount_receipt["status"] != "active":
                raise ValueError("attribution mount failed: " + str(mount_receipt.get("reason")))
        execution = loaded.meta.get("loop_execution", {})
        quantization = mount_receipt or loaded.meta.get("quantization", execution.get("quantization"))
        digest = state_sha256(model, raw["fingerprint_chunk_bytes"])
        parent = (quantization or {}).get("source_weight_digest", digest)
        if raw.get("weight_digest") and parent != raw["weight_digest"]:
            raise ValueError("attribution arm differs from the declared weights")
        resident = torch.cuda.memory_allocated(device)
        selected, _ = timing_panel(cases, protocol)
        rows = []
        for case in selected:
            met, matrix = cached_replay(
                model,
                device,
                case,
                protocol["decode_warmup"],
                protocol["decode_steps"],
            )
            matrix = matrix.cpu()
            rows.append(
                dict(
                    id=case["id"],
                    panel=case["panel"],
                    group=case["group"],
                    nll_nats=met["mean_reference_nll_nats"],
                    logits_sha256=hashlib.sha256(
                        matrix.contiguous().view(torch.uint8).numpy()
                    ).hexdigest(),
                    decode_seconds=list(met["decode_seconds"]),
                    prefill_seconds=met["prefill_seconds"],
                )
            )
            if emit:
                emit(len(rows), dict(arm=raw["arm"], id=case["id"], source_units=len(selected)))
        hw = torch.cuda.get_device_properties(device)
        return dict(
            schema=schema_id("loop_efficiency"),
            action=ARM_REPORT_ACTION,
            model=spec,
            arm=raw["arm"],
            baseline=dict(digest=digest, resident_bytes=resident, program_id=program_id, program_ids=program_ids),
            protocol=protocol,
            evidence=dict(
                rows=rows,
                quantization=quantization,
                operators={
                    name: dict(status=op.get("status"), bound_modules=op.get("bound_modules"))
                    for name, op in execution.get("operators", {}).items()
                },
                resident_bytes=resident,
            ),
            selection=dict(arm=raw["arm"]),
            resources=dict(
                windows=len(selected),
                decoder_forwards=len(selected)
                * (1 + protocol["decode_warmup"] + protocol["decode_steps"]),
                root_forwards=0,
                emitted_tokens=0,
            ),
            provenance=dict(
                device=hw.name,
                capability=[hw.major, hw.minor],
                torch_version=str(torch.__version__),
                manifest_sha256=raw["reference_corpus"]["sha256"],
                provider_sha256=implementation_identity(),
            ),
        )
    finally:
        try:
            if loaded is not None:
                worker.unload(spec)
        finally:
            if patterns:
                os.rename(hidden_path, declaration_path)
        import gc

        gc.collect()
        torch.cuda.empty_cache()


def group_compare(protocol, arm_report, reference_report, group_name):
    for report in (arm_report, reference_report):
        if (not isinstance(report, dict) or report.get("schema") != schema_id("loop_efficiency")
                or report.get("action") != ARM_REPORT_ACTION):
            raise ValueError("attribution compare requires two measured arm reports")
    if (not isinstance(group_name, str) or not group_name.strip()
            or arm_report.get("arm") != group_name or reference_report.get("arm") == group_name
            or reference_report.get("arm") not in ("bf16", "reference")):
        raise ValueError("attribution compare requires the named group arm and a distinct BF16 reference")
    if arm_report["protocol"] != reference_report["protocol"]:
        raise ValueError("attribution arms used different measurement protocols")
    for key in ("seed", "maximum_prefix_tokens", "pairs_per_stratum", "decode_warmup", "decode_steps",
                "loop_count", "excluded_source_units"):
        if key in protocol and protocol[key] != arm_report["protocol"].get(key):
            raise ValueError(f"comparison protocol differs from the measured {key}")
    for key in ("manifest_sha256", "device", "capability", "torch_version", "provider_sha256"):
        arm_identity = arm_report["provenance"].get(key)
        if ((key != "provider_sha256" and arm_identity is None)
                or arm_identity != reference_report["provenance"].get(key)):
            raise ValueError(f"attribution arms differ in {key}")
    quantization = arm_report["evidence"].get("quantization") or {}
    reference_mount = reference_report["evidence"].get("quantization") or {}
    parent_digest = reference_report["baseline"].get("digest")
    if (quantization.get("status") != "active" or not parent_digest
            or quantization.get("source_weight_digest") != parent_digest
            or reference_mount.get("status") == "active"
            or arm_report["baseline"].get("program_id") != reference_report["baseline"].get("program_id")
            or arm_report["baseline"].get("program_ids") != reference_report["baseline"].get("program_ids")):
        raise ValueError("attribution arms do not identify a mounted expression and its BF16 parent")

    def by_id(report):
        rows = report["evidence"]["rows"]
        indexed = {row["id"]: row for row in rows}
        if not rows or len(indexed) != len(rows):
            raise ValueError("attribution compare requires distinct paired observations")
        return indexed

    arm_rows = by_id(arm_report)
    ref_rows = by_id(reference_report)
    if set(arm_rows) != set(ref_rows):
        raise ValueError("attribution arms measured different source panels")
    draws = protocol["bootstrap_draws"]
    rng = random.Random(protocol["bootstrap_seed"])

    def paired_ci(deltas):
        n = len(deltas)
        means = []
        for _ in range(draws):
            sample = [deltas[rng.randrange(n)] for _ in range(n)]
            means.append(math.fsum(sample) / n)
        means.sort()
        low = max(0, int(math.floor(0.5 * ((1 - protocol["confidence"]) * draws))))
        return [means[low], means[-1 - low], math.fsum(deltas) / n]

    deltas = []
    pairs = []
    rows = []
    for unit in sorted(arm_rows):
        a, r = arm_rows[unit], ref_rows[unit]
        if (a["panel"], a["group"]) != (r["panel"], r["group"]):
            raise ValueError(f"attribution source stratum differs at {unit!r}")
        delta = a["nll_nats"] - r["nll_nats"]
        deltas.append(delta)
        rows.append(
            dict(
                id=unit,
                panel=a["panel"],
                group=a["group"],
                reference_nll_nats=r["nll_nats"],
                mixed_nll_nats=a["nll_nats"],
                nll_delta=delta,
                reference_logits_sha256=r["logits_sha256"],
                mixed_logits_sha256=a["logits_sha256"],
                reference_seconds=r["decode_seconds"],
                mixed_seconds=a["decode_seconds"],
            )
        )
        pairs.append(
            dict(
                id=unit,
                panel=a["panel"],
                group=a["group"],
                reference=dict(
                    decode_seconds=r["decode_seconds"], prefill_seconds=r["prefill_seconds"]
                ),
                optimized=dict(
                    decode_seconds=a["decode_seconds"], prefill_seconds=a["prefill_seconds"]
                ),
            )
        )
    speed = speed_summary(pairs, protocol)
    ci = paired_ci(deltas)
    bound = protocol["bound"]
    realized = (
        reference_report["evidence"]["resident_bytes"] - arm_report["evidence"]["resident_bytes"]
    )
    quality_ok = ci[2] <= bound["max_mean_nll_delta"] and max(deltas) <= bound["max_case_nll_delta"]
    return dict(
        schema=schema_id("loop_efficiency"),
        action="quant_deploy",
        model=arm_report["model"],
        baseline=dict(
            digest=parent_digest,
            reference_model=reference_report["model"],
        ),
        protocol=dict(protocol, group=group_name),
        evidence=dict(
            deployment=dict(
                quantization=quantization,
                realized_freed_bytes=realized,
                resident_bytes_mixed=arm_report["evidence"]["resident_bytes"],
                resident_bytes_bf16=reference_report["evidence"]["resident_bytes"],
                mixed_digest=arm_report["baseline"]["digest"],
                operators_mixed=arm_report["evidence"]["operators"],
                operators_bf16=reference_report["evidence"]["operators"],
                quality_ok=quality_ok,
            ),
            rows=rows,
            mean_nll_delta=ci[2],
            paired_ci=[ci[0], ci[1]],
            max_case_nll_delta=max(deltas),
            speed=speed,
        ),
        selection=dict(
            accepted=bool(
                quantization.get("status") == "active" and quality_ok and realized > 0
            ),
        ),
        resources=dict(
            windows=len(arm_rows),
            decoder_forwards=arm_report["resources"]["decoder_forwards"]
            + reference_report["resources"]["decoder_forwards"],
            root_forwards=0,
            emitted_tokens=0,
        ),
        provenance=dict(
            device=arm_report["provenance"]["device"],
            capability=arm_report["provenance"]["capability"],
            torch_version=arm_report["provenance"]["torch_version"],
            manifest_sha256=arm_report["provenance"]["manifest_sha256"],
        ),
    )
