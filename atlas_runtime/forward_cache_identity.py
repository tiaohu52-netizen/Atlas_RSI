"""Eligibility and execution identity for reusing a captured forward."""

import hashlib
import inspect
import json
import os
import platform
from pathlib import Path
import sys


def _source_digest(model):
    try:
        path = inspect.getsourcefile(type(model))
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
    except (OSError, TypeError):
        return None


def _clean_torch_forward(torch, model):
    module = torch.nn.modules.module
    if module._global_forward_pre_hooks or module._global_forward_hooks:
        return False
    for layer in model.modules():
        if (layer.training or layer._forward_pre_hooks or layer._forward_hooks
                or layer._state_dict_pre_hooks or layer._state_dict_hooks
                or layer._compiled_call_impl is not None
                or isinstance(layer, torch.nn.Embedding) and layer.max_norm is not None):
            return False
    return True


def _torch_runtime(torch, device):
    selected = torch.device(device)
    runtime = {
        "torch": str(torch.__version__),
        "compiled_with": torch.__config__.show(),
        "default_dtype": str(torch.get_default_dtype()),
        "default_device": str(torch.get_default_device()),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "mkldnn": torch.backends.mkldnn.enabled,
        "inference_mode": torch.is_inference_mode_enabled(),
        "autocast_enabled": torch.is_autocast_enabled(selected.type),
        "autocast_dtype": str(torch.get_autocast_dtype(selected.type)),
        "backend_environment": {name: os.environ[name] for name in (
            "ATEN_CPU_CAPABILITY", "MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS", "MKL_DYNAMIC",
            "OMP_DYNAMIC", "DNNL_MAX_CPU_ISA", "ONEDNN_MAX_CPU_ISA") if name in os.environ},
    }
    transformers = sys.modules.get("transformers")
    if transformers is not None:
        runtime["transformers"] = transformers.__version__
    if selected.type != "cpu":
        # The built-in exact forward capability has been checked on CPU. Other
        # providers must declare their accelerator, kernels and numerical modes.
        runtime["backend_requires_contract"] = selected.type
    return runtime


def validate_execution_contract(declaration):
    """Validate and snapshot an explicit, user-supplied purity claim."""
    text = {"revision", "scope", "basis"}
    if (not isinstance(declaration, dict) or declaration.keys() - (text | {"pure", "backend_identity"})
            or declaration.get("pure") is not True
            or any(not isinstance(declaration.get(field), str) or not declaration[field].strip()
                   for field in text)):
        raise ValueError("cache.execution_contract requires pure=true and nonempty revision, scope and basis strings")
    try:
        return json.loads(json.dumps(declaration, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("cache.execution_contract must be finite JSON") from exc


def _claims(loaded, device):
    from .forward_cache_providers import installed_declarations

    metadata = getattr(loaded, "meta", {}) or {}
    yield "model", getattr(loaded.model, "atlas_forward_cache_contract", None)
    yield "adapter", getattr(loaded, "forward_cache_contract", None)
    yield "adapter metadata", metadata.get("forward_cache_contract")
    yield from getattr(loaded, "forward_cache_providers", ())
    yield from installed_declarations(loaded, device=device)


def _contract(loaded, device, supplied):
    verified = None
    for provider, declared in _claims(loaded, device):
        declared = declared() if callable(declared) else declared
        if not isinstance(declared, dict):
            continue
        if declared.get("pure") is False:
            return None
        if (verified is None and declared.get("pure") is True
                and isinstance(declared.get("revision"), str) and declared["revision"].strip()):
            claim = json.loads(json.dumps(declared, sort_keys=True, allow_nan=False))
            verified = {"authority": "provider", "provider": provider, "declaration": claim}
    if supplied is not None:
        return {"authority": "caller", "declaration": supplied}
    return verified


def forward_identity(loaded, *, device, execution_contract=None):
    """Resolve a purity claim against the actual loaded execution.

    The claimant owns determinism, purity and dependencies outside the tensor
    and Python binding measurements. Known side effects veto every claim.
    """
    supplied = validate_execution_contract(execution_contract) if execution_contract is not None else None
    try:
        model = loaded.model
        meta = getattr(loaded, "meta", {}) or {}
        manifest = getattr(loaded, "manifest", {}) or {}
        if (meta.get("quantization") or meta.get("loop_execution")
                or getattr(loaded, "execution_context", None) is not None
                or getattr(model, "training", False) is True):
            return None
        torch = sys.modules.get("torch")
        is_torch = torch is not None and isinstance(model, torch.nn.Module)
        if is_torch and not _clean_torch_forward(torch, model):
            return None
        if supplied is not None and not is_torch:
            return None  # The caller's text alone does not fingerprint non-Torch state.
        contract = _contract(loaded, device, supplied)
        if contract is None:
            return None
        model_type = type(model)
        identity = {
            "contract": contract,
            "model_type": [model_type.__module__, model_type.__qualname__],
            "implementation": _source_digest(model),
            "device": str(device),
            "adapter": str(meta.get("adapter") or manifest.get("adapter") or ""),
            "revision": str(meta.get("revision") or manifest.get("revision") or ""),
            "source": str(meta.get("spec") or manifest.get("spec") or ""),
            "host": [platform.node(), platform.machine(), platform.processor(), platform.system()],
            "python": sys.version,
        }
        if is_torch:
            selected = torch.device(device)
            if selected.type != "cpu" and not contract["declaration"].get("backend_identity"):
                return None
            identity["runtime"] = _torch_runtime(torch, device)
            from .cache_study_identity import model_identity

            identity["execution"] = model_identity(
                model, 4 * 1024 * 1024, _source_digest, include_nonpersistent=True)
            identity["model_devices"] = sorted({str(t.device) for t in model.parameters()}
                                               | {str(t.device) for t in model.buffers()})
        return identity
    except (ImportError, AttributeError, OSError, TypeError, ValueError, RuntimeError, RecursionError):
        # Unsupported identities leave this forward cold, including older backends
        # that do not expose enough information to establish an exact cache key.
        return None
