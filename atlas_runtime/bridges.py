"""Model-agnostic, shape-preserving handoff/bridge modules for scheduled depth.

A bridge lives outside the frozen base model (either as an explicit external
residual/MoE step inserted into ``scheduled_stack``, or as a declared increment
at a handoff boundary). This module defines only the ``nn.Module`` containers,
reproducible initialization (zero-init identity vs. matched-random control), and
manifest-backed save/load helpers.

Rules observed:
  - No training loops / optimizers / backwards here (PY-3).
  - No derived L2 metrics computed or returned here (PY-1).
  - No architecture/model/layer names hardcoded here (PY-5).
  - Required hyperparameters must be declared in spec; missing raises ValueError (PY-6).
  - Heavy imports (torch) stay inside call sites (PY-10).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


BRIDGE_FORMAT_VERSION = 1


def _require_positive_int(spec: Dict[str, Any], key: str) -> int:
    val = spec.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError("bridge spec requires positive int %r, got %r" % (key, val))
    return val


def _require_nonneg_float(spec: Dict[str, Any], key: str) -> float:
    val = spec.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) < 0.0:
        raise ValueError("bridge spec requires nonnegative float %r, got %r" % (key, val))
    return float(val)


def _require_pos_float(spec: Dict[str, Any], key: str) -> float:
    val = _require_nonneg_float(spec, key)
    if val <= 0.0:
        raise ValueError("bridge spec requires positive float %r, got %r" % (key, val))
    return val


def _activation(name: str):
    import torch.nn.functional as F

    if name == "silu":
        return F.silu
    if name == "gelu":
        return F.gelu
    if name == "tanh":
        return F.tanh
    raise ValueError("unsupported bridge activation %r (allowed: silu, gelu, tanh)" % (name,))


def _dtype_from_name(name: Optional[str]):
    import torch

    if name is None:
        return None
    short = str(name).removeprefix("torch.")
    if short not in ("float32", "bfloat16", "float16"):
        raise ValueError("unsupported bridge dtype %r" % (name,))
    return getattr(torch, short)


def _make_classes():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _RMSNorm(nn.Module):
        def __init__(self, hidden_size: int, eps: float):
            super().__init__()
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(hidden_size))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv).to(self.weight.dtype) * self.weight

    class ResidualLowRankBridge(nn.Module):
        """h' = h + sigmoid(gate_proj(LN(h))) * up(act(down(LN(h)))).

        With init_mode='zero', ``up.weight`` is initialized to exact zeros while
        ``down`` is normal-initialized and ``gate_proj`` starts at zero bias
        (sigmoid(0) = 0.5). Hence at initialization bridge(h) == h identically,
        while gradients flow cleanly into ``up`` from step 1.
        """

        layer_type = "bridge"

        def __init__(self, spec: Dict[str, Any]):
            super().__init__()
            hidden_size = _require_positive_int(spec, "hidden_size")
            rank = _require_positive_int(spec, "rank")
            rms_eps = _require_pos_float(spec, "rms_eps")
            act_name = str(spec.get("activation") or "")
            self.act_fn = _activation(act_name)
            init_mode = str(spec.get("init_mode") or "")
            if init_mode not in ("zero", "random"):
                raise ValueError("bridge init_mode must be 'zero' or 'random', got %r" % (init_mode,))
            init_scale = _require_nonneg_float(spec, "init_scale")
            seed = spec.get("seed")
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("bridge spec requires integer seed, got %r" % (seed,))
            self.spec = dict(spec)
            self.norm = _RMSNorm(hidden_size, rms_eps)
            self.down = nn.Linear(hidden_size, rank, bias=False)
            self.up = nn.Linear(rank, hidden_size, bias=False)
            self.gate_proj = nn.Linear(hidden_size, 1, bias=True)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            with torch.no_grad():
                nn.init.normal_(self.down.weight, mean=0.0, std=init_scale, generator=gen)
                nn.init.zeros_(self.gate_proj.weight)
                nn.init.zeros_(self.gate_proj.bias)
                if init_mode == "zero":
                    nn.init.zeros_(self.up.weight)
                else:
                    nn.init.normal_(self.up.weight, mean=0.0, std=init_scale, generator=gen)

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            orig_dtype = hidden.dtype
            param_dtype = self.down.weight.dtype
            xn = self.norm(hidden).to(param_dtype)
            gate = torch.sigmoid(self.gate_proj(xn))
            delta = gate * self.up(self.act_fn(self.down(xn)))
            return (hidden.float() + delta.float()).to(orig_dtype)

    class _ExpertBlock(nn.Module):
        def __init__(self, hidden_size: int, rank: int, act_fn, init_mode: str,
                     init_scale: float, gen: torch.Generator):
            super().__init__()
            self.act_fn = act_fn
            self.down = nn.Linear(hidden_size, rank, bias=False)
            self.up = nn.Linear(rank, hidden_size, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.down.weight, mean=0.0, std=init_scale, generator=gen)
                if init_mode == "zero":
                    nn.init.zeros_(self.up.weight)
                else:
                    nn.init.normal_(self.up.weight, mean=0.0, std=init_scale, generator=gen)

        def forward(self, xn: torch.Tensor) -> torch.Tensor:
            return self.up(self.act_fn(self.down(xn)))

    class GatedMoEResidualBridge(nn.Module):
        """Short K-expert MoE residual handoff step:

        h' = h + sigmoid(gate_proj(LN(h))) * sum_{k in top_k} w_k(LN(h)) * expert_k(LN(h)).

        Zero-init sets each expert's ``up.weight = 0`` and ``router = 0`` (uniform
        1/K initial routing, exact identity bridge(h) == h at step 0, and immediate
        non-zero gradients to all experts and the router on step 1).
        """

        layer_type = "bridge"

        def __init__(self, spec: Dict[str, Any]):
            super().__init__()
            hidden_size = _require_positive_int(spec, "hidden_size")
            rank = _require_positive_int(spec, "rank")
            num_experts = _require_positive_int(spec, "num_experts")
            top_k = _require_positive_int(spec, "top_k")
            if top_k > num_experts:
                raise ValueError("top_k (%d) cannot exceed num_experts (%d)" % (top_k, num_experts))
            rms_eps = _require_pos_float(spec, "rms_eps")
            act_name = str(spec.get("activation") or "")
            act_fn = _activation(act_name)
            init_mode = str(spec.get("init_mode") or "")
            if init_mode not in ("zero", "random"):
                raise ValueError("bridge init_mode must be 'zero' or 'random', got %r" % (init_mode,))
            init_scale = _require_nonneg_float(spec, "init_scale")
            seed = spec.get("seed")
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("bridge spec requires integer seed, got %r" % (seed,))
            self.spec = dict(spec)
            self.num_experts = num_experts
            self.top_k = top_k
            self.norm = _RMSNorm(hidden_size, rms_eps)
            self.router = nn.Linear(hidden_size, num_experts, bias=True)
            self.gate_proj = nn.Linear(hidden_size, 1, bias=True)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            self.experts = nn.ModuleList([
                _ExpertBlock(hidden_size, rank, act_fn, init_mode, init_scale, gen)
                for _ in range(num_experts)
            ])
            with torch.no_grad():
                nn.init.zeros_(self.router.weight)
                nn.init.zeros_(self.router.bias)
                nn.init.zeros_(self.gate_proj.weight)
                nn.init.zeros_(self.gate_proj.bias)

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            orig_dtype = hidden.dtype
            param_dtype = self.router.weight.dtype
            xn = self.norm(hidden).to(param_dtype)
            logits = self.router(xn).float()
            if self.top_k < self.num_experts:
                top_vals, top_idx = torch.topk(logits, self.top_k, dim=-1)
                top_probs = F.softmax(top_vals, dim=-1)
                probs = torch.zeros_like(logits)
                probs.scatter_(-1, top_idx, top_probs)
            else:
                probs = F.softmax(logits, dim=-1)
            probs = probs.to(param_dtype)
            acc = torch.zeros_like(xn)
            for idx, expert in enumerate(self.experts):
                w = probs[..., idx:idx + 1]
                acc = acc + w * expert(xn)
            gate = torch.sigmoid(self.gate_proj(xn))
            delta = gate * acc
            return (hidden.float() + delta.float()).to(orig_dtype)

    class _LinearExpert(nn.Module):
        def __init__(self, hidden_size: int, rank: int):
            super().__init__()
            self.down = nn.Linear(hidden_size, rank, bias=False)
            self.up = nn.Linear(rank, hidden_size, bias=False)
            with torch.no_grad():
                nn.init.zeros_(self.down.weight)
                nn.init.zeros_(self.up.weight)

        def forward(self, xn: torch.Tensor) -> torch.Tensor:
            return self.up(self.down(xn))

    class LinearCouplingBridge(nn.Module):
        """Linear low-rank transport operator with a short MoE router.

        h' = h + sigmoid(gate) * sum_k softmax(router(xn))_k * up_k(down_k(xn)),
        xn = h - mu.

        Initialization is caller-supplied: ``down``/``up`` factors for expert 0
        (from a coupling solution), all other experts exactly zero, router
        zero-initialized (uniform routing), and ``gate_init`` a probability-like
        scalar. Because up/down start at the coupling operator (not zeros), the
        gate scan evaluates a *measured* operator rather than a random bridge.
        """

        layer_type = "bridge"

        def __init__(self, spec: Dict[str, Any]):
            super().__init__()
            hidden_size = _require_positive_int(spec, "hidden_size")
            rank = _require_positive_int(spec, "rank")
            num_experts = _require_positive_int(spec, "num_experts")
            top_k = _require_positive_int(spec, "top_k")
            if top_k > num_experts:
                raise ValueError("top_k (%d) cannot exceed num_experts (%d)" % (top_k, num_experts))
            gate_init = spec.get("gate_init")
            if isinstance(gate_init, bool) or not isinstance(gate_init, (int, float)) \
                    or not (0.0 < float(gate_init) < 1.0):
                raise ValueError("linear_coupling requires gate_init in (0,1), got %r" % (gate_init,))
            self.spec = dict(spec)
            self.num_experts = num_experts
            self.top_k = top_k
            self.router = nn.Linear(hidden_size, num_experts, bias=True)
            self.experts = nn.ModuleList([_LinearExpert(hidden_size, rank)
                                          for _ in range(num_experts)])
            self.gate_logit = nn.Parameter(torch.tensor(
                math.log(float(gate_init) / (1.0 - float(gate_init))), dtype=torch.float32))
            self.register_buffer("mu", torch.zeros(hidden_size))
            with torch.no_grad():
                nn.init.zeros_(self.router.weight)
                nn.init.zeros_(self.router.bias)

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            param_dtype = self.router.weight.dtype
            xn = (hidden - self.mu.to(device=hidden.device, dtype=hidden.dtype)).to(param_dtype)
            logits = self.router(xn).float()
            if self.top_k < self.num_experts:
                top_vals, top_idx = torch.topk(logits, self.top_k, dim=-1)
                top_probs = torch.nn.functional.softmax(top_vals, dim=-1)
                probs = torch.zeros_like(logits).scatter_(-1, top_idx, top_probs)
            else:
                probs = torch.nn.functional.softmax(logits, dim=-1)
            probs = probs.to(xn.dtype)
            acc = torch.zeros_like(xn)
            for idx, expert in enumerate(self.experts):
                acc = acc + probs[..., idx:idx + 1] * expert(xn)
            gate = torch.sigmoid(self.gate_logit.to(xn.dtype))
            return hidden + (gate * acc).to(hidden.dtype)

    return ResidualLowRankBridge, GatedMoEResidualBridge, LinearCouplingBridge


def build_bridge(spec: Dict[str, Any], device: str = "cpu", dtype=None):
    """Build a bridge module from an explicit declaration dict."""
    kind = str(spec.get("kind") or "")
    residual_cls, moe_cls, linear_cls = _make_classes()
    if kind == "residual_lowrank":
        mod = residual_cls(spec)
    elif kind == "gated_moe_residual":
        mod = moe_cls(spec)
    elif kind == "linear_coupling":
        mod = linear_cls(spec)
    else:
        raise ValueError("unknown bridge kind %r (allowed: residual_lowrank, gated_moe_residual, linear_coupling)" % (kind,))
    target_dtype = _dtype_from_name(spec.get("dtype")) if dtype is None else dtype
    if target_dtype is not None:
        mod = mod.to(dtype=target_dtype)
    return mod.to(device=device)


def _tensor_bytes_digest(state_dict: Dict[str, Any]) -> str:
    import torch

    h = hashlib.sha256()
    for name in sorted(state_dict):
        t = state_dict[name].detach().cpu().contiguous().reshape(-1)
        h.update(name.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(state_dict[name].shape)).encode("utf-8"))
        # Flatten first: 0-dim scalars cannot be viewed as a wider dtype.
        # Converting bf16/fp16 to raw uint8 keeps exact bytes for hashing.
        raw = t.view(torch.uint8).numpy().tobytes()
        h.update(raw)
    return "sha256:" + h.hexdigest()


def torch_uint8_dtype(tensor):
    import torch

    return torch.uint8


def save_bridge(module, out_dir: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Save bridge weights + manifest JSON (sha256, param count, spec)."""
    import torch

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in module.state_dict().items()}
    weights_path = out / "bridge_weights.pt"
    torch.save(cpu_state, weights_path)
    weight_sha = _tensor_bytes_digest(cpu_state)
    param_count = int(sum(p.numel() for p in module.parameters()))
    dtypes = sorted({str(p.dtype) for p in module.parameters()})
    manifest = {
        "format_version": BRIDGE_FORMAT_VERSION,
        "spec": dict(module.spec),
        "parameter_count": param_count,
        "dtypes": dtypes,
        "weight_sha256": weight_sha,
        "weights_file": "bridge_weights.pt",
        "extra": dict(extra_meta or {}),
    }
    (out / "bridge_config.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_bridge(path: str | Path, device: str = "cpu", dtype=None) -> Tuple[Any, Dict[str, Any]]:
    """Load a bridge from a saved directory or its bridge_config.json."""
    import torch

    p = Path(path)
    cfg_path = p / "bridge_config.json" if p.is_dir() else p
    if not cfg_path.is_file():
        raise FileNotFoundError("bridge_config.json not found at %s" % (cfg_path,))
    manifest = json.loads(cfg_path.read_text(encoding="utf-8"))
    weights_path = cfg_path.parent / str(manifest.get("weights_file") or "bridge_weights.pt")
    if not weights_path.is_file():
        raise FileNotFoundError("bridge weights not found at %s" % (weights_path,))
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    got_sha = _tensor_bytes_digest(state)
    if manifest.get("weight_sha256") and got_sha != manifest["weight_sha256"]:
        raise ValueError("bridge weight digest mismatch: expected %s, got %s" % (manifest["weight_sha256"], got_sha))
    mod = build_bridge(manifest["spec"], device="cpu", dtype=None)
    mod.load_state_dict(state, strict=True, assign=True)
    if dtype is not None:
        mod = mod.to(dtype=dtype)
    # parameter_count 从实际载入的模块重算并声明进返回 manifest：旧存档可能没有这个
    # 字段，消费方（如 resident_parameter_count 汇总）直读 m["parameter_count"]，
    # 不许 `or 0` 静默折叠（PY-6）。
    manifest = dict(manifest)
    manifest["parameter_count"] = sum(p.numel() for p in mod.parameters())
    return mod.to(device=device).eval(), manifest


def build_matched_random_bridge(ref_module_or_path, seed: int, device: str = "cpu", dtype=None):
    """Build an untrained random bridge matching shape, params, and output-proj norm of ref."""
    import torch

    if isinstance(ref_module_or_path, (str, Path)):
        ref_mod, _ = load_bridge(ref_module_or_path, device="cpu")
    else:
        ref_mod = ref_module_or_path
    spec = dict(ref_mod.spec)
    spec["init_mode"] = "random"
    spec["seed"] = int(seed)
    rand_mod = build_bridge(spec, device="cpu", dtype=None)

    # Match parameter norms of output projections ('up') and router/gate weights so
    # random control has the same perturbation scale as the trained bridge.
    ref_state = ref_mod.state_dict()
    rand_state = rand_mod.state_dict()
    with torch.no_grad():
        for name, ref_t in ref_state.items():
            if name not in rand_state:
                continue
            rt = rand_state[name]
            ref_norm = float(ref_t.float().norm().item())
            rand_norm = float(rt.float().norm().item())
            if ref_norm == 0.0:
                rt.zero_()
            elif rand_norm > 0.0:
                rt.copy_((rt.float() * (ref_norm / rand_norm)).to(rt.dtype))
            else:
                # For parameters that are zero-initialized in random mode (router/gate),
                # sample matched-norm Gaussian noise deterministically.
                gen = torch.Generator(device="cpu").manual_seed(int(seed) + len(name))
                noise = torch.randn(rt.shape, generator=gen, dtype=torch.float32)
                nnorm = float(noise.norm().item())
                if nnorm > 0.0:
                    rt.copy_((noise * (ref_norm / nnorm)).to(rt.dtype))
    rand_mod.load_state_dict(rand_state, strict=True)
    target_dtype = dtype if dtype is not None else next(ref_mod.parameters()).dtype
    return rand_mod.to(device=device, dtype=target_dtype).eval()


def resolve_bridge(entry: Dict[str, Any], device: str = "cpu", dtype=None) -> Tuple[Any, Dict[str, Any]]:
    """Resolve one worker request bridge entry: saved path, inline spec, or matched_random."""
    if "matched_random_from" in entry:
        seed = entry.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("matched_random_from requires explicit integer seed")
        mod = build_matched_random_bridge(entry["matched_random_from"], seed=seed, device=device, dtype=dtype)
        state = {k: v.detach().cpu() for k, v in mod.state_dict().items()}
        return mod, {"source": "matched_random", "ref": str(entry["matched_random_from"]),
                     "seed": seed, "spec": mod.spec, "parameter_count": sum(p.numel() for p in mod.parameters()),
                     "weight_sha256": _tensor_bytes_digest(state)}
    if "path" in entry:
        mod, man = load_bridge(entry["path"], device=device, dtype=dtype)
        return mod, {"source": "path", "path": str(entry["path"]), **man}
    if "spec" in entry:
        mod = build_bridge(entry["spec"], device=device, dtype=dtype)
        state = {k: v.detach().cpu() for k, v in mod.state_dict().items()}
        return mod, {"source": "inline_spec", "spec": mod.spec,
                     "parameter_count": sum(p.numel() for p in mod.parameters()),
                     "weight_sha256": _tensor_bytes_digest(state)}
    raise ValueError("bridge entry must provide 'path', 'spec', or 'matched_random_from'")
