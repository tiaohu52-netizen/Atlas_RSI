"""Probe per-group int8 weight expressions against the resident BF16 program.

The probe rewrites selected parameter groups in memory with their symmetric
per-output-channel int8 expression dequantized to BF16 — the exact values a
W8A16 kernel would multiply with — measures external-reference NLL and complete
logits against the untouched parent on the same frozen tokens, then restores the
original bits and verifies the weight digest. It reports prospective storage and
declares which groups stay inside the protocol bound; it makes no timing claim,
because the bandwidth benefit requires a real quantized kernel in a later round.
"""

import hashlib
import math
import random
from contextlib import ExitStack
from pathlib import Path

import torch

from .contract.generated import schema_id
from .group_quant import decode, deployment_group, encode
from .loop_layout import FixedLoopPlans
from .loop_replay import cached_replay, timing_panel
from .model_identity import state_sha256

def _matches(name, patterns):
    for pattern in patterns:
        if pattern.startswith("="):
            if name == pattern[1:]:
                return True
        elif pattern in name:
            return True
    return False


def _group_tensors(model, declaration):
    patterns = declaration["tensors"]
    parameters = dict(model.named_parameters())
    names = [n for n in parameters if _matches(n, patterns)]
    if not names:
        raise ValueError(f"quant probe group {declaration['name']!r} matched no parameters")
    return names, parameters


@torch.no_grad()
def _quantize_(tensor, group=None):
    """Rewrite a 2D BF16 weight with its int8 symmetric per-output-row expression.

    One-dimensional scales (RMSNorm gains and similar) stay BF16: an int8
    expression for a length-4096 gain vector saves bytes but rewrites every
    normalized activation for no bandwidth reason. The caller records them.
    """
    if tensor.dim() != 2 or tensor.dtype != torch.bfloat16:
        return None
    if group is not None and tensor.shape[1] % group:
        raise ValueError("W8A16 sidecar needs an input width divisible by the group")
    count = 0
    for rows in tensor.split(max(1, (4 * 1024 * 1024) // (4 * tensor.shape[1]))):
        codes, scales = encode(rows, 8, group)
        rows.copy_(decode(codes, scales, group))
        count += scales.numel()
    return count


def _nll(rows, targets):
    total = 0.0
    count = 0
    for row, target in zip(rows, targets):
        logp = torch.log_softmax(row.float(), dim=-1)
        total += -logp[target].item()
        count += 1
    if not count:
        raise ValueError("no scored positions")
    return total / count


@torch.no_grad()
def study(worker, raw, cases, protocol, emit=None):
    widths = [deployment_group(g) for g in protocol["groups"]]
    spec = raw["model"]
    loaded = worker.load(spec)
    try:
        model = loaded.model
        plans = FixedLoopPlans(model)
        if getattr(plans.text, "_atlas_handoff_program_id", None) != raw.get("program_id"):
            raise ValueError("probe is bound to a different resident loop program")
        if state_sha256(model, raw["fingerprint_chunk_bytes"]) != raw["weight_digest"]:
            raise ValueError("wrong quant probe model")
        selected, _ = timing_panel(cases, protocol)
        device = worker.device
        targets_slice = protocol["decode_warmup"] + 1

        def replay(case):
            _, rows = cached_replay(
                model, device, case, protocol["decode_warmup"], protocol["decode_steps"]
            )
            return rows

        reference = []
        kept = {}
        for case in selected:
            rows = replay(case)
            stacked = rows
            kept[case["id"]] = rows
            reference.append(
                dict(
                    id=case["id"],
                    panel=case["panel"],
                    group=case["group"],
                    scored_positions=len(rows) - targets_slice,
                    nll_nats=_nll(rows[targets_slice:], case["target_ids"][targets_slice:]),
                    logits_sha256=hashlib.sha256(
                        stacked.contiguous().view(torch.uint8).numpy()
                    ).hexdigest(),
                )
            )
            if emit:
                emit(len(reference), dict(id=case["id"], source_units=len(selected)))
        draws = protocol["bootstrap_draws"]
        rng = random.Random(protocol["bootstrap_seed"])

        def paired_ci(deltas):
            if not deltas:
                return None
            means = []
            n = len(deltas)
            for _ in range(draws):
                sample = [deltas[rng.randrange(n)] for _ in range(n)]
                means.append(math.fsum(sample) / n)
            means.sort()
            low = max(0, int(math.floor(0.5 * ((1 - protocol["confidence"]) * draws))))
            return [means[low], means[-1 - low], math.fsum(deltas) / n]

        groups = []
        parameters = dict(model.named_parameters())
        for declaration, width in zip(protocol["groups"], widths, strict=True):
            names, parameters = _group_tensors(model, declaration)
            with ExitStack() as rollback:
                output_rows = 0
                quantized_names = []
                kept_names = []
                element_count = 0
                group = None if width == 1 else width
                for n in names:
                    tensor = parameters[n].detach()
                    if tensor.ndim == 2 and tensor.dtype == torch.bfloat16:
                        rollback.callback(tensor.copy_, tensor.to("cpu", copy=True))
                    scales = _quantize_(tensor, group)
                    if scales is None:
                        kept_names.append(n)
                    else:
                        quantized_names.append(n)
                        output_rows += scales
                        element_count += parameters[n].numel()
                if not quantized_names:
                    raise ValueError(
                        f"quant probe group {declaration['name']!r} has no two-dimensional BF16 weight"
                    )
                deltas = []
                gaps = []
                exact = 0
                for case, ref in zip(selected, reference):
                    rows = replay(case)
                    deltas.append(
                        _nll(rows[targets_slice:], case["target_ids"][targets_slice:])
                        - ref["nll_nats"]
                    )
                    stacked = rows
                    gaps.append(float((stacked.float() - kept[case["id"]].float()).abs().amax()))
                    if (
                        hashlib.sha256(stacked.contiguous().view(torch.uint8).numpy()).hexdigest()
                        == ref["logits_sha256"]
                    ):
                        exact += 1
                    if emit:
                        emit(len(deltas), dict(id=case["id"], group=declaration["name"]))
                ci = paired_ci(deltas)
                bound = protocol["bound"]
                accepted = (
                    ci is not None
                    and ci[2] <= bound["max_mean_nll_delta"]
                    and max(deltas) <= bound["max_case_nll_delta"]
                    and max(gaps) <= bound["max_logit_abs_delta"]
                )
                groups.append(
                    dict(
                        name=declaration["name"],
                        format=declaration.get("format", "int8_sym_perout_bf16_dequant" if width == 1
                                               else f"int8_sym_group{width}_bf16_dequant"),
                        tensors=len(quantized_names),
                        kept_bf16_tensors=kept_names,
                        output_rows=output_rows,
                        per_case_nll_delta=dict(zip([r["id"] for r in reference], deltas)),
                        mean_nll_delta=ci[2],
                        paired_ci=[ci[0], ci[1]],
                        max_case_nll_delta=max(deltas),
                        max_logit_abs_delta=max(gaps),
                        exact_logit_cases=exact,
                        bf16_bytes=element_count * 2,
                        int8_bytes=element_count + output_rows * 4,
                        accepted=accepted,
                    )
                )
        del kept
        if state_sha256(model, raw["fingerprint_chunk_bytes"]) != raw["weight_digest"]:
            raise RuntimeError("quant probe changed the physical weights")
        hw = torch.cuda.get_device_properties(device)
        return dict(
            schema=schema_id("weight_quant_probe"),
            action="weight_quant_probe",
            model=spec,
            baseline=dict(
                digest=raw["weight_digest"],
                program_id=getattr(plans.text, "_atlas_handoff_program_id", None),
            ),
            protocol=protocol,
            evidence=dict(
                reference=reference,
                groups=groups,
            ),
            selection=dict(
                accepted=[g["name"] for g in groups if g["accepted"]],
            ),
            resources=dict(
                windows=len(selected),
                decoder_forwards=len(selected)
                * (1 + protocol["decode_warmup"] + protocol["decode_steps"])
                * (1 + len(protocol["groups"])),
                root_forwards=0,
                emitted_tokens=0,
            ),
            provenance=dict(
                device=hw.name,
                capability=[hw.major, hw.minor],
                torch_version=str(torch.__version__),
                provider_sha256=hashlib.sha256(
                    Path(plans.provider.__file__).read_bytes()
                ).hexdigest(),
                manifest_sha256=raw["reference_corpus"]["sha256"],
            ),
        )
    finally:
        worker.unload(spec)
