"""Install a measured operator on individual router instances without changing the provider module."""

import hashlib
import inspect
import json
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from .loop_operator_binding import bind_helper


def implementation_identity(fn):
    return hashlib.sha256(inspect.getsource(fn).encode("utf8")).hexdigest()


def kernel_identity(implementation="finite_sinkhorn_2x2_fp32", recipe=None):
    from .loop_operator_registry import identity

    return identity(implementation, recipe)


def check_backend(device, provider, certificate):
    from .loop_operator_registry import lookup

    if certificate.get("accepted") is not True:
        raise ValueError("routing measurement did not accept this kernel")
    recipe = certificate["recipe"]
    operator = lookup(recipe["implementation"])
    evidence = certificate["provenance"]
    actual = {
        "device_type": torch.device(device).type,
        "torch_version": str(torch.__version__),
    }
    if operator.backend:
        actual.update(operator.backend(device, provider))
    actual.update(operator.identity(recipe))
    recorded = evidence.get("implementation_sha256", evidence.get(operator.legacy_digest))
    if not actual.get("implementation_sha256") or recorded != actual["implementation_sha256"]:
        raise ValueError("routing certificate differs from the active implementation_sha256")
    for k, v in actual.items():
        if k in evidence and evidence[k] != v:
            raise ValueError(f"routing certificate differs from the active {k}")
    for key, required in certificate.get("requires", {}).items():
        if key not in actual or actual[key] != required:
            raise ValueError(f"execution requirement differs or is unavailable: {key}")


def certified_binding(loaded, device, certificate, active):
    from .loop_operator_registry import lookup

    recipe = certificate["recipe"]
    operator = lookup(recipe["implementation"])
    plans = operator.plans(loaded.model) if operator.plans else None
    provider = getattr(plans, "provider", None) or inspect.getmodule(type(loaded.model))
    check_backend(device, provider, certificate)
    return operator.mount(loaded, plans, recipe, active)


def activate_profile(loaded, filename, device, *, parent_digest=None):
    """Mount a measured implementation on a loaded checkpoint and keep its lifetime instance-local."""
    from .model_identity import state_sha256

    profile = json.loads(Path(filename).read_bytes())
    if profile["format"] == "atlas-loop-execution-v1":
        certificates = [profile["certificate"]]
    elif profile["format"] == "atlas-loop-execution-v2":
        certificates = profile["certificates"]
    else:
        raise ValueError("unknown saved loop execution profile")
    context = ExitStack()
    operators = {}
    try:
        if not certificates or not all(c.get("recipe", {}).get("implementation") for c in certificates):
            raise ValueError("execution profile has no named implementation")
        if parent_digest is None:
            parent_digest = state_sha256(loaded.model, profile["fingerprint_chunk_bytes"])
        if parent_digest != profile["weight_digest"]:
            raise ValueError("loaded parameter bits differ from the saved loop profile")
        for certificate in certificates:
            recipe = certificate["recipe"]
            name = recipe["implementation"]
            if name in operators:
                raise ValueError("execution profile repeats an operator")
            try:
                with ExitStack() as trial:
                    evidence = trial.enter_context(certified_binding(loaded, device, certificate, operators))
                    if not evidence["bound_modules"]:
                        raise ValueError("the saved profile did not bind a module")
                    context.enter_context(trial.pop_all())
                operators[name] = {
                    "status": "active",
                    "implementation": name,
                    "bound_modules": evidence["bound_modules"],
                    "calls": evidence["calls"],
                    "evidence_sha256": certificate["evidence_sha256"],
                }
            except (NotImplementedError, ValueError) as exc:
                operators[name] = {"status": "provider", "reason": str(exc)}
        active = [op for op in operators.values() if op["status"] == "active"]
        if not active:
            raise NotImplementedError(", ".join(op["reason"] for op in operators.values()))
    except (NotImplementedError, ValueError) as exc:
        context.close()
        loaded.meta["loop_execution"] = {
            "status": "provider",
            "reason": str(exc),
            "operators": operators,
        }
        return
    except BaseException:
        context.close()
        raise
    loaded.execution_context = context
    loaded.meta["loop_execution"] = dict(
        active[0], weight_digest=profile["weight_digest"], operators=operators
    )
    # A mixed-precision checkpoint declares its certified int8 expressions next
    # to the profile; mounting verifies every sidecar tensor against the still
    # resident BF16 weight bit-exactly, then frees the BF16 tensor and binds the
    # fused forward. Any mismatch keeps the model BF16 with the reason recorded.
    from pathlib import Path as _Path

    from .loop_quant_mount import mount_from_declaration, read_declaration

    declaration = read_declaration(_Path(filename).parent)
    if declaration is not None:
        receipt = mount_from_declaration(loaded, declaration, _Path(filename).parent, device)
        loaded.meta["loop_execution"]["quantization"] = receipt


@contextmanager
def accelerated(model, provider, recipe, check=False):
    if recipe["implementation"] != "finite_sinkhorn_2x2_fp32":
        raise ValueError("unknown loop kernel")
    from .cuda_sinkhorn import finite_2x2

    symbol = recipe["reference_symbol"]
    reference = getattr(provider, symbol)
    signature = implementation_identity(reference)
    if "reference_sha256" in recipe and signature != recipe["reference_sha256"]:
        raise ValueError("normalization helper differs from the measured implementation")
    calls = Counter()
    error = 0.0
    equal = True

    def normalize(logits, iterations):
        nonlocal error, equal
        if (
            not logits.is_cuda
            or logits.dtype != torch.float32
            or logits.shape[-2:] != (2, 2)
            or not logits.numel()
            or iterations != recipe["iterations"]
            or torch.is_grad_enabled()
            and logits.requires_grad
        ):
            calls["fallback"] += 1
            return reference(logits, iterations)
        value = finite_2x2(logits, iterations)
        calls["accelerated"] += 1
        if check:
            orig = reference(logits, iterations)
            error = max(error, (orig - value).abs().max().item())
            equal = equal and torch.equal(orig, value)
        return value

    evidence = {"reference_sha256": signature, "calls": calls}
    with bind_helper(model, provider, symbol, normalize) as count:
        evidence["bound_modules"] = count
        try:
            yield evidence
        finally:
            evidence["max_router_error"] = error if check and calls["accelerated"] else None
            evidence["equal_router_outputs"] = equal if check and calls["accelerated"] else None
