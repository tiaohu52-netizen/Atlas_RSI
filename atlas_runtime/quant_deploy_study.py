"""Verify the deployed mixed-precision load: realized bytes, quality and graph timing."""

import gc
import hashlib
import math
import random

import torch

from .contract.generated import schema_id
from .loop_quant_kernel import implementation_identity
from .loop_replay import cached_replay, speed_summary, timing_panel
from .model_identity import state_sha256


def _arm_snapshot(worker, raw, cases, protocol, emit, keep_logits=False):
    spec, arm = raw["model"], raw["arm"]
    if arm not in ("bf16", "reference", "mixed"):
        raise ValueError(f"unknown deployment arm {arm!r}")
    device = torch.device(worker.device)
    if device.type != "cuda":
        raise NotImplementedError("needs_backend: resident CUDA allocation measurement")
    before = torch.cuda.memory_allocated(device)
    loaded = worker.load(spec)
    try:
        model = loaded.model
        execution = loaded.meta.get("loop_execution", {})
        quantization = loaded.meta.get("quantization", execution.get("quantization"))
        if arm == "mixed" and (quantization or {}).get("status") != "active":
            reason = (quantization or {}).get("reason", "no quantization declaration")
            raise ValueError(f"mixed deployment did not mount: {reason}")
        resident = torch.cuda.memory_allocated(device) - before
        digest = state_sha256(model, raw["fingerprint_chunk_bytes"])
        parent = (quantization or {}).get("source_weight_digest", digest)
        if (raw.get("weight_digest") and parent != raw["weight_digest"]) or (arm != "mixed" and (quantization or {}).get("status") == "active"):
            raise ValueError("deployment arm differs from the declared BF16 parent")
        if raw.get("program_id") and raw["program_id"] not in {
            getattr(module, "_atlas_handoff_program_id", None) for module in model.modules()
        }:
            raise ValueError("deployment arm differs from the declared execution program")
        rows = []
        matrices = {}
        for case in cases:
            met, matrix = cached_replay(
                model,
                device,
                case,
                protocol["decode_warmup"],
                protocol["decode_steps"],
            )
            matrix = matrix.cpu()
            if keep_logits:
                matrices[case["id"]] = matrix
            rows.append(
                dict(
                    id=case["id"],
                    panel=case["panel"],
                    group=case["group"],
                    nll_nats=met["mean_reference_nll_nats"],
                    logits_sha256=hashlib.sha256(
                        matrix.contiguous().view(torch.uint8).numpy()
                    ).hexdigest(),
                    decode_seconds=met["decode_seconds"],
                    prefill_seconds=met["prefill_seconds"],
                )
            )
            if emit:
                emit(len(rows), dict(arm=arm, id=case["id"], source_units=len(cases)))
        hw = torch.cuda.get_device_properties(device)
        report = dict(
            schema=schema_id("loop_efficiency"), action="quant_deploy_arm", model=spec, arm=arm,
            baseline=dict(digest=digest, resident_bytes=resident, program_id=raw.get("program_id")),
            protocol=protocol, selection=dict(arm=arm),
            evidence=dict(rows=rows, quantization=quantization, resident_bytes=resident,
                          operators={name: dict(status=op.get("status"), bound_modules=op.get("bound_modules"))
                                     for name, op in execution.get("operators", {}).items()}),
            resources=dict(windows=len(rows), root_forwards=0, emitted_tokens=0,
                           decoder_forwards=len(rows) * (1 + protocol["decode_warmup"] + protocol["decode_steps"])),
            provenance=dict(device=hw.name, capability=[hw.major, hw.minor], torch_version=str(torch.__version__),
                            manifest_sha256=raw["reference_corpus"]["sha256"], provider_sha256=implementation_identity()),
        )
        return report, matrices
    finally:
        worker.unload(spec)
        del model, loaded
        gc.collect()
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


@torch.no_grad()
def arm_study(worker, raw, cases, protocol, emit=None):
    selected, _ = timing_panel(cases, protocol)
    return _arm_snapshot(worker, raw, selected, protocol, emit)[0]


@torch.no_grad()
def study(worker, raw, cases, protocol, emit=None):
    selected, _ = timing_panel(cases, protocol)
    mixed, m_logits = _arm_snapshot(worker, dict(raw, arm="mixed"), selected, protocol, emit, True)
    reference, r_logits = _arm_snapshot(worker, dict(raw, model=raw["reference_model"], arm="bf16"),
                                         selected, protocol, emit, True)
    gaps = {key: float((m_logits[key].float() - r_logits[key].float()).abs().amax()) for key in m_logits}
    return compare(protocol, mixed, reference, gaps)


def compare(protocol, mixed_report, reference_report, logit_gaps=None):
    """Pure CPU pairing of the two arm reports; no model is loaded."""

    if mixed_report.get("arm") != "mixed" or reference_report.get("arm") not in ("bf16", "reference"):
        raise ValueError("comparison needs one mixed arm and one BF16 reference")
    if any(r["action"] != "quant_deploy_arm" or r["protocol"] != protocol for r in (mixed_report, reference_report)):
        raise ValueError("deployment arms used different measurement protocols")
    for key in ("manifest_sha256", "device", "capability", "torch_version"):
        if mixed_report["provenance"][key] != reference_report["provenance"][key]:
            raise ValueError(f"deployment arms differ in {key}")
    quant = mixed_report["evidence"].get("quantization") or {}
    if (quant.get("status") != "active" or quant.get("source_weight_digest") != reference_report["baseline"]["digest"]
            or mixed_report["baseline"].get("program_id") != reference_report["baseline"].get("program_id")
            or (reference_report["evidence"].get("quantization") or {}).get("status") == "active"):
        raise ValueError("deployment arms do not identify a mounted expression and its BF16 parent")

    def by_id(report):
        rows = report["evidence"]["rows"]
        indexed = {row["id"]: row for row in rows}
        if not rows or len(indexed) != len(rows):
            raise ValueError("deployment needs distinct paired observations")
        return indexed

    mixed_rows = by_id(mixed_report)
    ref_rows = by_id(reference_report)
    if set(mixed_rows) != set(ref_rows):
        raise ValueError("deploy arms measured different source panels")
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
    for unit in ref_rows:
        m, r = mixed_rows[unit], ref_rows[unit]
        if (m["panel"], m["group"]) != (r["panel"], r["group"]):
            raise ValueError(f"deployment source stratum differs at {unit!r}")
        delta = m["nll_nats"] - r["nll_nats"]
        deltas.append(delta)
        rows.append(
            dict(
                id=unit,
                panel=m["panel"],
                group=m["group"],
                reference_nll_nats=r["nll_nats"],
                mixed_nll_nats=m["nll_nats"],
                nll_delta=delta,
                reference_logits_sha256=r["logits_sha256"],
                mixed_logits_sha256=m["logits_sha256"],
                reference_seconds=r["decode_seconds"],
                mixed_seconds=m["decode_seconds"],
                optimized_seconds=m["decode_seconds"],
            )
        )
        if logit_gaps is not None:
            rows[-1]["max_logit_abs_delta"] = logit_gaps[unit]
        pairs.append(
            dict(
                id=unit,
                panel=m["panel"],
                group=m["group"],
                reference=dict(
                    decode_seconds=r["decode_seconds"], prefill_seconds=r["prefill_seconds"]
                ),
                optimized=dict(
                    decode_seconds=m["decode_seconds"], prefill_seconds=m["prefill_seconds"]
                ),
            )
        )
    speed = speed_summary(pairs, protocol)
    ci = paired_ci(deltas)
    bound = protocol["bound"]
    realized = (
        reference_report["evidence"]["resident_bytes"]
        - mixed_report["evidence"]["resident_bytes"]
    )
    quantization = mixed_report["evidence"]["quantization"] or dict(status="absent")
    quality_ok = ci[2] <= bound["max_mean_nll_delta"] and max(deltas) <= bound["max_case_nll_delta"]
    return dict(
        schema=schema_id("loop_efficiency"),
        action="quant_deploy",
        model=mixed_report["model"],
        baseline=dict(
            digest=reference_report["baseline"]["digest"],
            program_id=mixed_report["baseline"].get("program_id"),
            reference_model=reference_report["model"],
        ),
        protocol=protocol,
        evidence=dict(
            deployment=dict(
                quantization=quantization,
                realized_freed_bytes=realized,
                resident_bytes_mixed=mixed_report["evidence"]["resident_bytes"],
                resident_bytes_bf16=reference_report["evidence"]["resident_bytes"],
                mixed_digest=mixed_report["baseline"]["digest"],
                operators_mixed=mixed_report["evidence"]["operators"],
                operators_bf16=reference_report["evidence"]["operators"],
                quality_ok=quality_ok,
            ),
            rows=rows,
            mean_nll_delta=ci[2],
            paired_ci=[ci[0], ci[1]],
            max_case_nll_delta=max(deltas),
            speed=speed,
            **({"max_logit_abs_delta": max(logit_gaps.values())} if logit_gaps is not None else {}),
        ),
        selection=dict(
            accepted=bool(
                quantization.get("status") == "active" and quality_ok and realized > 0
            ),
        ),
        resources=dict(
            windows=len(mixed_rows),
            decoder_forwards=mixed_report["resources"]["decoder_forwards"]
            + reference_report["resources"]["decoder_forwards"],
            root_forwards=0,
            emitted_tokens=0,
        ),
        provenance=dict(
            device=mixed_report["provenance"]["device"],
            capability=mixed_report["provenance"]["capability"],
            torch_version=mixed_report["provenance"]["torch_version"],
            manifest_sha256=mixed_report["provenance"]["manifest_sha256"],
            provider_sha256=quant.get("implementation_sha256"),
        ),
    )
