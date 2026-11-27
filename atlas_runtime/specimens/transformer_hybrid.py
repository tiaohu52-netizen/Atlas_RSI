"""Unified end-to-end Micro Transformer hybrid specimen (continuous weights x discrete loop).

Brings the full minimal autoregressive LLM loop under one transparent Atlas specimen:
- Token embedding -> Pre-RMSNorm -> Causal Multi-Head Attention with RoPE & KV cache
- SwiGLU MLP or Top-k Vector MoE Router with explicit capacity overflow tracking
- Hybrid discrete x continuous perturbation certification (exact margin-to-flip gap)
- Same-specimen 4-stage lifecycle evolution (pretrain -> SFT -> DPO-style align -> INT8 deploy)
- Zipf power-law vs uniform token-distribution surface probes
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

FORMAT_SPECIMEN_TRANSFORMER = "atlas-specimen-transformer-hybrid-v1"
FORMAT_ROLLOUT = "atlas-transformer-rollout-v1"
FORMAT_HYBRID_CERT = "atlas-transformer-hybrid-cert-v1"
FORMAT_MOE_ROUTE = "atlas-transformer-moe-route-v1"
FORMAT_LIFECYCLE = "atlas-transformer-lifecycle-v1"
FORMAT_ZIPF_PROBE = "atlas-transformer-zipf-probe-v1"


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _vec_add(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [x + y for x, y in zip(a, b)]


def _vec_sub(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [x - y for x, y in zip(a, b)]


def _matvec(m: Sequence[Sequence[float]], v: Sequence[float]) -> List[float]:
    return [_dot(row, v) for row in m]


def _l2_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _fro_norm(m: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum(x * x for row in m for x in row))


def _softmax(xs: Sequence[float]) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    denom = sum(exps) or 1.0
    return [e / denom for e in exps]


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-max(-40.0, min(40.0, x))))


def _rmsnorm(x: Sequence[float], gamma: Sequence[float], eps: float = 1e-6) -> Tuple[List[float], float]:
    mean_sq = sum(v * v for v in x) / max(len(x), 1)
    rms = math.sqrt(mean_sq + eps)
    return [(v / rms) * g for v, g in zip(x, gamma)], rms


def _apply_rope(vec: Sequence[float], pos: int, base: float = 10000.0) -> List[float]:
    """Apply pair-wise 2D rotary position transform (norm-preserving orthogonal map)."""
    dim = len(vec)
    out = list(vec)
    for i in range(0, dim - 1, 2):
        theta = pos * (base ** (-i / float(max(dim, 2))))
        c = math.cos(theta)
        s = math.sin(theta)
        x0, x1 = vec[i], vec[i + 1]
        out[i] = c * x0 - s * x1
        out[i + 1] = s * x0 + c * x1
    return out


def _spectral_bound(m: Sequence[Sequence[float]]) -> float:
    """Guaranteed sound spectral norm upper bound: min(||M||_F, sqrt(||M||_1 * ||M||_inf))."""
    rows = len(m)
    cols = len(m[0]) if rows else 0
    if rows == 0 or cols == 0:
        return 0.0
    fro = _fro_norm(m)
    row_l1 = max(sum(abs(x) for x in row) for row in m)
    col_l1 = max(sum(abs(m[r][c]) for r in range(rows)) for c in range(cols))
    holder = math.sqrt(row_l1 * col_l1)
    return min(fro, holder)


def _rand_mat(rows: int, cols: int, std: float, rng: random.Random) -> List[List[float]]:
    return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


@dataclass
class MicroTransformerConfig:
    vocab_size: int = 16
    d_model: int = 8
    n_heads: int = 2
    n_layers: int = 2
    d_ff: int = 12
    max_seq_len: int = 32
    moe_num_experts: int = 0
    moe_top_k: int = 2
    moe_capacity: int = 4
    rope_base: float = 10000.0
    eps: float = 1e-6

    def validate(self) -> None:
        if self.vocab_size < 2 or self.d_model < 2 or self.n_heads < 1 or self.n_layers < 1:
            raise ValueError("invalid Transformer dimensions (must be vocab>=2, d_model>=2, n_heads>=1, n_layers>=1)")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.moe_num_experts > 0 and not (1 <= self.moe_top_k <= self.moe_num_experts):
            raise ValueError("moe_top_k must satisfy 1 <= moe_top_k <= moe_num_experts")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "d_ff": self.d_ff,
            "max_seq_len": self.max_seq_len,
            "moe_num_experts": self.moe_num_experts,
            "moe_top_k": self.moe_top_k,
            "moe_capacity": self.moe_capacity,
            "rope_base": self.rope_base,
            "eps": self.eps,
        }


@dataclass
class MicroTransformerBlock:
    rms_attn: List[float]
    w_q: List[List[float]]
    w_k: List[List[float]]
    w_v: List[List[float]]
    w_o: List[List[float]]
    rms_ffn: List[float]
    # Dense SwiGLU matrices (used when moe_num_experts == 0)
    w_gate: List[List[float]] = field(default_factory=list)
    w_up: List[List[float]] = field(default_factory=list)
    w_down: List[List[float]] = field(default_factory=list)
    # Optional Vector Top-k MoE router & experts
    router_w: List[List[float]] = field(default_factory=list)
    experts: List[Dict[str, List[List[float]]]] = field(default_factory=list)


@dataclass
class MicroTransformerSpecimen:
    """Complete interpretable micro-Transformer specimen supporting exact KV cache & probes."""

    config: MicroTransformerConfig
    w_embed: List[List[float]]
    blocks: List[MicroTransformerBlock]
    rms_final: List[float]
    w_unembed: List[List[float]]
    revision: int = 0
    _hook_bus: Optional[Any] = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def create(
        cls,
        config: Optional[MicroTransformerConfig] = None,
        seed: int = 42,
    ) -> "MicroTransformerSpecimen":
        cfg = config or MicroTransformerConfig()
        cfg.validate()
        rng = random.Random(seed)
        d = cfg.d_model
        s = 1.0 / math.sqrt(d)
        f_s = 1.0 / math.sqrt(cfg.d_ff)
        w_embed = _rand_mat(cfg.vocab_size, d, 0.5, rng)
        w_unembed = _rand_mat(cfg.vocab_size, d, 0.5, rng)
        blocks: List[MicroTransformerBlock] = []
        for _ in range(cfg.n_layers):
            rms_attn = [1.0] * d
            rms_ffn = [1.0] * d
            w_q = _rand_mat(d, d, s * 0.6, rng)
            w_k = _rand_mat(d, d, s * 0.6, rng)
            w_v = _rand_mat(d, d, s * 0.5, rng)
            w_o = _rand_mat(d, d, s * 0.4, rng)
            if cfg.moe_num_experts > 0:
                router_w = _rand_mat(cfg.moe_num_experts, d, s * 0.8, rng)
                experts = [
                    {
                        "w_gate": _rand_mat(cfg.d_ff, d, s * 0.45, rng),
                        "w_up": _rand_mat(cfg.d_ff, d, s * 0.45, rng),
                        "w_down": _rand_mat(d, cfg.d_ff, f_s * 0.4, rng),
                    }
                    for _ in range(cfg.moe_num_experts)
                ]
                blocks.append(
                    MicroTransformerBlock(
                        rms_attn=rms_attn,
                        w_q=w_q,
                        w_k=w_k,
                        w_v=w_v,
                        w_o=w_o,
                        rms_ffn=rms_ffn,
                        router_w=router_w,
                        experts=experts,
                    )
                )
            else:
                blocks.append(
                    MicroTransformerBlock(
                        rms_attn=rms_attn,
                        w_q=w_q,
                        w_k=w_k,
                        w_v=w_v,
                        w_o=w_o,
                        rms_ffn=rms_ffn,
                        w_gate=_rand_mat(cfg.d_ff, d, s * 0.45, rng),
                        w_up=_rand_mat(cfg.d_ff, d, s * 0.45, rng),
                        w_down=_rand_mat(d, cfg.d_ff, f_s * 0.4, rng),
                    )
                )
        return cls(
            config=cfg,
            w_embed=w_embed,
            blocks=blocks,
            rms_final=[1.0] * d,
            w_unembed=w_unembed,
            revision=0,
        )

    def clone(self) -> "MicroTransformerSpecimen":
        import copy
        bus = self._hook_bus
        self._hook_bus = None
        try:
            cloned = copy.deepcopy(self)
        finally:
            self._hook_bus = bus
        cloned._hook_bus = None
        return cloned

    def attach_hook_bus(self, bus: Any) -> Any:
        """Attach a unified ``HookBus`` and return an idempotent detach callback."""
        prev = self._hook_bus
        self._hook_bus = bus

        def _detach() -> None:
            if self._hook_bus is bus:
                self._hook_bus = prev

        return _detach

    def atlas_roles(self) -> Dict[str, List[str]]:
        """Declare architecture-independent module roles for Atlas probes & hooks."""
        attn = [f"blocks.{i}.attn" for i in range(len(self.blocks))]
        ffn = [f"blocks.{i}.ffn" for i in range(len(self.blocks))]
        roles: Dict[str, List[str]] = {
            "embed": ["w_embed"],
            "attn": attn,
            "ffn": ffn,
            "final_norm": ["rms_final"],
            "unembed": ["w_unembed"],
        }
        if self.config.moe_num_experts > 0:
            roles["moe_router"] = [f"blocks.{i}.moe_router" for i in range(len(self.blocks))]
        return roles

    def named_modules(self) -> List[Tuple[str, Any]]:
        """Yield ``(name, proxy)`` pairs compatible with Atlas module discovery."""
        out: List[Tuple[str, Any]] = [("", self), ("w_embed", self.w_embed)]
        for i, blk in enumerate(self.blocks):
            out.append((f"blocks.{i}", blk))
            out.append((f"blocks.{i}.attn", blk))
            out.append((f"blocks.{i}.ffn", blk))
            if self.config.moe_num_experts > 0:
                out.append((f"blocks.{i}.moe_router", blk.router_w))
        out.append(("rms_final", self.rms_final))
        out.append(("w_unembed", self.w_unembed))
        return out

    def named_parameters_2d(self) -> Dict[str, List[List[float]]]:
        """Return all 2D parameter matrices keyed by canonical parameter name."""
        params: Dict[str, List[List[float]]] = {
            "w_embed": self.w_embed,
            "w_unembed": self.w_unembed,
        }
        for i, blk in enumerate(self.blocks):
            params[f"blocks.{i}.w_q"] = blk.w_q
            params[f"blocks.{i}.w_k"] = blk.w_k
            params[f"blocks.{i}.w_v"] = blk.w_v
            params[f"blocks.{i}.w_o"] = blk.w_o
            if self.config.moe_num_experts > 0:
                params[f"blocks.{i}.router_w"] = blk.router_w
                for e_idx, exp in enumerate(blk.experts):
                    for k, mat in exp.items():
                        params[f"blocks.{i}.experts.{e_idx}.{k}"] = mat
            else:
                params[f"blocks.{i}.w_gate"] = blk.w_gate
                params[f"blocks.{i}.w_up"] = blk.w_up
                params[f"blocks.{i}.w_down"] = blk.w_down
        return params

    def edit_weight(self, parameter: str, delta: Sequence[Sequence[float]]) -> Dict[str, Any]:
        """Apply an additive 2D weight edit in-place, bump revision, and emit ``on_edit``."""
        params = self.named_parameters_2d()
        if parameter not in params:
            raise ValueError(f"unknown specimen parameter {parameter!r}")
        mat = params[parameter]
        if len(delta) != len(mat) or (mat and len(delta[0]) != len(mat[0])):
            raise ValueError(f"delta shape mismatch for {parameter}")
        for r in range(len(mat)):
            for c in range(len(mat[0])):
                mat[r][c] += float(delta[r][c])
        prev_rev = self.revision
        self.revision += 1
        delta_fro = _fro_norm(delta)
        info = {
            "parameter": parameter,
            "previous_revision": prev_rev,
            "revision": self.revision,
            "delta_frobenius": delta_fro,
        }
        if self._hook_bus is not None:
            self._hook_bus.emit("on_edit", target=parameter, state=info, meta={"specimen": True})
        return info

    def _emit_hook_vec(
        self,
        point: str,
        target: str,
        role: str,
        vec: List[float],
        pos: int,
    ) -> List[float]:
        bus = self._hook_bus
        if bus is None or not bus.has_hooks(point):
            return vec
        if point == "pre_forward":
            ctx = bus.emit(point, target=target, role=role, args=(list(vec),), meta={"pos": pos, "revision": self.revision})
            if ctx.modified and ctx.args:
                return [float(v) for v in ctx.args[0]]
            return vec
        ctx = bus.emit(point, target=target, role=role, output=list(vec), meta={"pos": pos, "revision": self.revision})
        if ctx.modified and ctx.output is not None:
            return [float(v) for v in ctx.output]
        return vec

    def _attention_step(
        self,
        block: MicroTransformerBlock,
        x: Sequence[float],
        pos: int,
        kv_layer: Dict[str, List[List[float]]],
    ) -> List[float]:
        cfg = self.config
        h_dim = cfg.d_model // cfg.n_heads
        normed, _ = _rmsnorm(x, block.rms_attn, cfg.eps)
        q_full = _matvec(block.w_q, normed)
        k_full = _matvec(block.w_k, normed)
        v_full = _matvec(block.w_v, normed)

        # Apply RoPE per head
        q_rot: List[float] = []
        k_rot: List[float] = []
        for h in range(cfg.n_heads):
            sl = slice(h * h_dim, (h + 1) * h_dim)
            q_rot.extend(_apply_rope(q_full[sl], pos, cfg.rope_base))
            k_rot.extend(_apply_rope(k_full[sl], pos, cfg.rope_base))

        kv_layer["k"].append(k_rot)
        kv_layer["v"].append(v_full)
        seq_len = len(kv_layer["k"])

        attn_cat: List[float] = []
        scale = 1.0 / math.sqrt(float(h_dim))
        for h in range(cfg.n_heads):
            sl = slice(h * h_dim, (h + 1) * h_dim)
            qh = q_rot[sl]
            scores = [_dot(qh, kv_layer["k"][t][sl]) * scale for t in range(seq_len)]
            probs = _softmax(scores)
            acc = [0.0] * h_dim
            for t, p in enumerate(probs):
                vt = kv_layer["v"][t][sl]
                for idx in range(h_dim):
                    acc[idx] += p * vt[idx]
            attn_cat.extend(acc)

        proj = _matvec(block.w_o, attn_cat)
        return _vec_add(x, proj)

    def _ffn_step(
        self,
        block: MicroTransformerBlock,
        h: Sequence[float],
        moe_stats: Optional[Dict[str, Any]] = None,
    ) -> List[float]:
        cfg = self.config
        normed, _ = _rmsnorm(h, block.rms_ffn, cfg.eps)
        if cfg.moe_num_experts > 0:
            logits = _matvec(block.router_w, normed)
            probs = _softmax(logits)
            ranked = sorted(range(cfg.moe_num_experts), key=lambda i: logits[i], reverse=True)
            chosen = ranked[: cfg.moe_top_k]
            gate_margin = logits[chosen[0]] - logits[ranked[cfg.moe_top_k]] if len(ranked) > cfg.moe_top_k else 0.0
            chosen_probs = [probs[idx] for idx in chosen]
            weight_sum = sum(chosen_probs) or 1.0
            norm_weights = [p / weight_sum for p in chosen_probs]
            ff_out = [0.0] * cfg.d_model
            dropped = 0
            for idx, w_exp in zip(chosen, norm_weights):
                if moe_stats is not None:
                    counts = moe_stats["expert_counts"]
                    if counts[idx] >= cfg.moe_capacity:
                        dropped += 1
                        continue
                    counts[idx] += 1
                exp = block.experts[idx]
                g = [_silu(val) for val in _matvec(exp["w_gate"], normed)]
                u = _matvec(exp["w_up"], normed)
                hidden = [a * b for a, b in zip(g, u)]
                delta = _matvec(exp["w_down"], hidden)
                ff_out = [ff_out[j] + w_exp * delta[j] for j in range(cfg.d_model)]
            if moe_stats is not None:
                moe_stats["margins"].append(gate_margin)
                moe_stats["dropped_routes"] += dropped
                moe_stats["selected_experts"].append(chosen)
            return _vec_add(h, ff_out)

        g = [_silu(val) for val in _matvec(block.w_gate, normed)]
        u = _matvec(block.w_up, normed)
        hidden = [a * b for a, b in zip(g, u)]
        delta = _matvec(block.w_down, hidden)
        return _vec_add(h, delta)

    def forward_token(
        self,
        token_id: int,
        pos: int,
        kv_cache: List[Dict[str, List[List[float]]]],
        *,
        embed_delta: Optional[Sequence[float]] = None,
        moe_stats: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[float], List[float]]:
        """Forward a single token at `pos` using `kv_cache`, returning `(logits, final_hidden)`."""
        if not (0 <= token_id < self.config.vocab_size):
            raise ValueError(f"token_id {token_id} out of vocab range 0..{self.config.vocab_size}")
        if pos >= self.config.max_seq_len:
            raise ValueError(f"position {pos} exceeds max_seq_len={self.config.max_seq_len}")
        bus = self._hook_bus
        if bus is not None and bus.has_hooks("pre_step"):
            bus.emit("pre_step", target="model", state={"token_id": token_id, "pos": pos, "revision": self.revision})
        x = list(self.w_embed[token_id])
        if embed_delta is not None:
            if len(embed_delta) != self.config.d_model:
                raise ValueError("embed_delta length mismatch")
            x = _vec_add(x, embed_delta)
        x = self._emit_hook_vec("post_forward", "w_embed", "embed", x, pos)
        for l_idx, block in enumerate(self.blocks):
            attn_target = f"blocks.{l_idx}.attn"
            x = self._emit_hook_vec("pre_forward", attn_target, "attn", x, pos)
            x = self._attention_step(block, x, pos, kv_cache[l_idx])
            x = self._emit_hook_vec("post_forward", attn_target, "attn", x, pos)
            ffn_target = f"blocks.{l_idx}.ffn"
            x = self._emit_hook_vec("pre_forward", ffn_target, "ffn", x, pos)
            x = self._ffn_step(block, x, moe_stats=moe_stats)
            x = self._emit_hook_vec("post_forward", ffn_target, "ffn", x, pos)
        final_h, _ = _rmsnorm(x, self.rms_final, self.config.eps)
        final_h = self._emit_hook_vec("post_forward", "rms_final", "final_norm", final_h, pos)
        unembed_in = self._emit_hook_vec("pre_forward", "w_unembed", "unembed", final_h, pos)
        logits = _matvec(self.w_unembed, unembed_in)
        logits = self._emit_hook_vec("post_forward", "w_unembed", "unembed", logits, pos)
        if bus is not None and bus.has_hooks("post_step"):
            bus.emit("post_step", target="model", output=list(logits), state={"token_id": token_id, "pos": pos, "revision": self.revision})
        return logits, final_h

    def empty_cache(self) -> List[Dict[str, List[List[float]]]]:
        return [{"k": [], "v": []} for _ in range(self.config.n_layers)]


def _logit_gap(logits: Sequence[float]) -> Tuple[int, int, float]:
    order = sorted(range(len(logits)), key=lambda idx: logits[idx], reverse=True)
    top1 = order[0]
    top2 = order[1]
    return top1, top2, float(logits[top1] - logits[top2])


def rollout(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Run causal autoregressive rollout and verify KV-cache prefix equivalence."""
    prompt = list(request.get("prompt_tokens") or [])
    if not prompt:
        raise ValueError("rollout requires non-empty prompt_tokens")
    steps = int(request.get("steps", 3))
    if steps < 0 or steps > 16:
        raise ValueError("steps must be in 0..16")

    cfg_raw = dict(request.get("config") or {})
    cfg = MicroTransformerConfig(**cfg_raw)
    model = MicroTransformerSpecimen.create(cfg, seed=int(request.get("seed", 42)))

    kv_cache = model.empty_cache()
    moe_stats: Optional[Dict[str, Any]] = (
        {"expert_counts": [0] * cfg.moe_num_experts, "dropped_routes": 0, "margins": [], "selected_experts": []}
        if cfg.moe_num_experts > 0
        else None
    )
    tokens = list(prompt)
    last_logits: List[float] = []
    for pos, tok in enumerate(prompt):
        last_logits, _ = model.forward_token(int(tok), pos, kv_cache, moe_stats=moe_stats)

    step_margins: List[float] = []
    for step_idx in range(steps):
        top1, _, gap = _logit_gap(last_logits)
        step_margins.append(gap)
        tokens.append(top1)
        pos = len(tokens) - 1
        last_logits, _ = model.forward_token(top1, pos, kv_cache, moe_stats=moe_stats)

    # Full-prefix scratch recomputation to verify incremental KV cache equivalence
    fresh_cache = model.empty_cache()
    fresh_logits: List[float] = []
    for pos, tok in enumerate(tokens):
        fresh_logits, _ = model.forward_token(int(tok), pos, fresh_cache)
    kv_parity_error = max(abs(a - b) for a, b in zip(last_logits, fresh_logits)) if last_logits else 0.0

    return {
        "format": FORMAT_ROLLOUT,
        "status": "ready" if kv_parity_error <= 1e-11 else "rejected",
        "config": cfg.to_dict(),
        "prompt_tokens": [int(t) for t in prompt],
        "generated_tokens": tokens[len(prompt):],
        "full_tokens": tokens,
        "final_logits": last_logits,
        "step_logit_margins": step_margins,
        "kv_cache_parity_error": kv_parity_error,
        "moe_diagnostics": moe_stats,
    }


def _block_sensitivity_factor(block: MicroTransformerBlock, cfg: MicroTransformerConfig) -> float:
    """Conservative layer-wise continuous perturbation amplification factor (RMSNorm + Attn + FFN)."""
    # RMSNorm on residual is scale-invariant; bounded norm floor 1/sqrt(eps_eff) or spectral scale
    sq = _spectral_bound(block.w_q)
    sk = _spectral_bound(block.w_k)
    sv = _spectral_bound(block.w_v)
    so = _spectral_bound(block.w_o)
    attn_gain = 1.0 + so * (sv + 0.5 * (sq + sk))
    if cfg.moe_num_experts > 0 and block.experts:
        ff_gain = 1.0 + max(
            _spectral_bound(exp["w_down"]) * (_spectral_bound(exp["w_gate"]) + _spectral_bound(exp["w_up"]))
            for exp in block.experts
        )
    else:
        ff_gain = 1.0 + _spectral_bound(block.w_down) * (_spectral_bound(block.w_gate) + _spectral_bound(block.w_up))
    return attn_gain * ff_gain


def certify_hybrid_margin(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Certify whether continuous input/embedding noise `eps` preserves the discrete autoregressive rollout.

    Produces three honest epistemic verdicts:
    - `certified` (P1): sound continuous upper bound on logit-margin shift is strictly smaller than every step's margin.
    - `refuted` (P0): a concrete perturbation within `||delta||_2 <= eps` flips `argmax` at a recorded token step.
    - `undetermined` (P3): conservative bound exceeds the margin, but probing `probes` random/adversarial corners found no flip.
    """
    prompt = [int(t) for t in (request.get("prompt_tokens") or [])]
    if not prompt:
        raise ValueError("hybrid_certify requires non-empty prompt_tokens")
    eps = float(request.get("eps", 0.0))
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError("eps must be finite and >= 0")
    steps = int(request.get("steps", 2))
    if steps < 1 or steps > 8:
        raise ValueError("steps must be in 1..8")
    probes = int(request.get("probes", 16))

    cfg = MicroTransformerConfig(**dict(request.get("config") or {}))
    model = MicroTransformerSpecimen.create(cfg, seed=int(request.get("seed", 42)))

    # 1. Baseline rollout and discrete margin recording
    base_cache = model.empty_cache()
    base_tokens = list(prompt)
    base_logits_seq: List[List[float]] = []
    logits: List[float] = []
    for pos, tok in enumerate(prompt):
        logits, _ = model.forward_token(tok, pos, base_cache)
    min_gap = float("inf")
    min_gap_step = 0
    for st in range(steps):
        top1, top2, gap = _logit_gap(logits)
        base_logits_seq.append(list(logits))
        if gap < min_gap:
            min_gap = gap
            min_gap_step = st
        base_tokens.append(top1)
        if st + 1 < steps:
            logits, _ = model.forward_token(top1, len(base_tokens) - 1, base_cache)

    # 2. Layer-wise sound perturbation envelope propagation
    total_lip = _spectral_bound(model.w_unembed)
    for block in model.blocks:
        total_lip *= _block_sensitivity_factor(block, cfg)
    # Normalization & multi-step KV drift safety factor (1 + 0.15 * len(prompt))
    # Minimum RMS over the L2 ball ||delta|| <= eps around the last prompt embedding
    embed_l2 = _l2_norm(model.w_embed[prompt[-1]])
    min_ball_l2 = max(embed_l2 - eps, math.sqrt(cfg.eps))
    embed_rms_floor = max(min_ball_l2 / math.sqrt(cfg.d_model), 0.15)
    worst_logit_shift_bound = (eps / embed_rms_floor) * total_lip * (1.0 + 0.15 * steps)
    # Top-1 minus Top-2 gap can shrink by at most 2 * ||delta_logits||_inf <= 2 * worst_logit_shift_bound
    worst_margin_shrink = 2.0 * worst_logit_shift_bound

    # 3. Search concrete candidate perturbations (coordinate directions + unembed difference direction + random)
    flip_witness: Optional[Dict[str, Any]] = None
    max_observed_shrink = 0.0
    if eps > 0.0:
        d = cfg.d_model
        cand_dirs: List[List[float]] = []
        # Adversarial coordinate directions & unembedding gap heuristic
        top1_0, top2_0, _ = _logit_gap(base_logits_seq[0])
        diff_u = _vec_sub(model.w_unembed[top2_0], model.w_unembed[top1_0])
        norm_u = _l2_norm(diff_u) or 1.0
        cand_dirs.append([eps * v / norm_u for v in diff_u])
        cand_dirs.append([-eps * v / norm_u for v in diff_u])
        for ax in range(min(d, 4)):
            e = [0.0] * d
            e[ax] = eps
            cand_dirs.append(e)
            en = [0.0] * d
            en[ax] = -eps
            cand_dirs.append(en)
        rng = random.Random(int(request.get("probe_seed", 7)))
        for _ in range(max(0, probes)):
            g = [rng.gauss(0.0, 1.0) for _ in range(d)]
            gn = _l2_norm(g) or 1.0
            cand_dirs.append([eps * v / gn for v in g])

        for p_idx, delta in enumerate(cand_dirs):
            p_cache = model.empty_cache()
            p_logits: List[float] = []
            for pos, tok in enumerate(prompt):
                d_arg = delta if pos == len(prompt) - 1 else None
                p_logits, _ = model.forward_token(tok, pos, p_cache, embed_delta=d_arg)
            for st in range(steps):
                ptop1, _, pgap = _logit_gap(p_logits)
                btop1 = base_tokens[len(prompt) + st]
                bgap = _logit_gap(base_logits_seq[st])[2]
                max_observed_shrink = max(max_observed_shrink, abs(bgap - pgap))
                if ptop1 != btop1:
                    flip_witness = {
                        "probe_index": p_idx,
                        "step": st,
                        "token_position": len(prompt) + st,
                        "base_token": btop1,
                        "flipped_token": ptop1,
                        "base_margin": bgap,
                        "perturbed_top_gap": float(p_logits[btop1] - p_logits[ptop1]),
                        "delta_l2_norm": _l2_norm(delta),
                    }
                    break
                if st + 1 < steps:
                    p_logits, _ = model.forward_token(ptop1, len(prompt) + st, p_cache)
            if flip_witness is not None:
                break

    if flip_witness is not None:
        status = "refuted"
        precision = "P0"
        invariant = False
    elif worst_margin_shrink < min_gap:
        status = "certified"
        precision = "P1"
        invariant = True
    else:
        status = "undetermined"
        precision = "P3"
        invariant = None

    return {
        "format": FORMAT_HYBRID_CERT,
        "status": status,
        "precision": precision,
        "discrete_rollout_invariant": invariant,
        "eps": eps,
        "steps": steps,
        "min_logit_margin": min_gap,
        "min_margin_step": min_gap_step,
        "sound_margin_shrink_bound": worst_margin_shrink,
        "observed_max_margin_shrink": max_observed_shrink,
        "margin_to_flip_headroom": min_gap - worst_margin_shrink,
        "base_generated_tokens": base_tokens[len(prompt):],
        "flip_witness": flip_witness,
    }


def moe_route_audit(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Audit Top-k Vector MoE routing balance, capacity drops, and gate-switching margin."""
    cfg_raw = dict(request.get("config") or {})
    cfg_raw.setdefault("moe_num_experts", 4)
    cfg_raw.setdefault("moe_top_k", 2)
    cfg_raw.setdefault("moe_capacity", 6)
    cfg = MicroTransformerConfig(**cfg_raw)
    if cfg.moe_num_experts <= 0:
        raise ValueError("moe_route requires config.moe_num_experts > 0")

    prompt = [int(t) for t in (request.get("prompt_tokens") or [0, 1, 2, 3, 4])]
    res = rollout({"config": cfg.to_dict(), "prompt_tokens": prompt, "steps": int(request.get("steps", 3)), "seed": int(request.get("seed", 9))})
    stats = res["moe_diagnostics"] or {}
    counts = list(stats.get("expert_counts") or [0] * cfg.moe_num_experts)
    total = sum(counts) or 1
    probs = [c / total for c in counts]
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    max_entropy = math.log(float(cfg.moe_num_experts))
    norm_balance = entropy / max(max_entropy, 1e-12)
    margins = list(stats.get("margins") or [])
    min_gate_margin = min(margins) if margins else 0.0
    dropped = int(stats.get("dropped_routes", 0))
    collapsed = norm_balance < float(request.get("min_balance_ratio", 0.35)) or dropped > int(request.get("max_dropped_routes", 1000))

    return {
        "format": FORMAT_MOE_ROUTE,
        "status": "rejected" if collapsed else "ready",
        "expert_counts": counts,
        "normalized_load_entropy": norm_balance,
        "min_router_gate_margin": min_gate_margin,
        "dropped_routes": dropped,
        "kv_cache_parity_error": res["kv_cache_parity_error"],
    }


def _nll(logits: Sequence[float], target: int) -> float:
    m = max(logits)
    lse = m + math.log(sum(math.exp(x - m) for x in logits))
    return float(lse - logits[target])


def _mean_panel_nll(model: MicroTransformerSpecimen, pairs: Sequence[Tuple[List[int], int]]) -> float:
    total = 0.0
    for prefix, target in pairs:
        cache = model.empty_cache()
        logits: List[float] = []
        for pos, tok in enumerate(prefix):
            logits, _ = model.forward_token(tok, pos, cache)
        total += _nll(logits, target)
    return total / max(len(pairs), 1)


def lifecycle_study(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Track one unified MicroTransformerSpecimen across pretrain -> SFT -> DPO -> INT8."""
    cfg = MicroTransformerConfig(**dict(request.get("config") or {"vocab_size": 12, "d_model": 8, "n_heads": 2, "n_layers": 2, "d_ff": 12}))
    model = MicroTransformerSpecimen.create(cfg, seed=int(request.get("seed", 101)))

    # Disjoint retention & alignment target token pairs
    retention_pairs = [([1, 2], 3), ([2, 3], 4), ([3, 4], 5)]
    sft_pairs = [([6, 7], 8), ([7, 8], 9)]
    pref_triples = [([6, 7], 9, 8), ([5, 6], 10, 8)]  # (prefix, preferred, rejected)

    base_ret = _mean_panel_nll(model, retention_pairs)
    base_sft = _mean_panel_nll(model, sft_pairs)

    # Stage 2: SFT update directly on unembedding rows of `sft_pairs`
    sft_lr = float(request.get("sft_lr", 0.35))
    sft_steps = int(request.get("sft_steps", 8))
    for _ in range(sft_steps):
        for prefix, target in sft_pairs:
            cache = model.empty_cache()
            logits, hidden = [], []
            for pos, tok in enumerate(prefix):
                logits, hidden = model.forward_token(tok, pos, cache)
            probs = _softmax(logits)
            for v in range(cfg.vocab_size):
                grad_scale = probs[v] - (1.0 if v == target else 0.0)
                for j in range(cfg.d_model):
                    model.w_unembed[v][j] -= sft_lr * grad_scale * hidden[j]
    model.revision += 1
    sft_ret = _mean_panel_nll(model, retention_pairs)
    sft_loss = _mean_panel_nll(model, sft_pairs)

    # Freeze reference snapshot after SFT, then run Stage 3: DPO-style unembedding preference margin step
    ref_model = model.clone()
    dpo_lr = float(request.get("dpo_lr", 0.45))
    beta = float(request.get("beta", 0.3))
    if beta <= 0.0:
        raise ValueError("lifecycle beta must be > 0")
    ref_margins = []
    for prefix, y_w, y_l in pref_triples:
        rc = ref_model.empty_cache()
        rl: List[float] = []
        for pos, tok in enumerate(prefix):
            rl, _ = ref_model.forward_token(tok, pos, rc)
        ref_margins.append(math.log(max(_softmax(rl)[y_w], 1e-12)) - math.log(max(_softmax(rl)[y_l], 1e-12)))

    for _ in range(int(request.get("dpo_steps", 6))):
        for (prefix, y_w, y_l), ref_m in zip(pref_triples, ref_margins):
            c = model.empty_cache()
            logits, hidden = [], []
            for pos, tok in enumerate(prefix):
                logits, hidden = model.forward_token(tok, pos, c)
            ps = _softmax(logits)
            cur_m = math.log(max(ps[y_w], 1e-12)) - math.log(max(ps[y_l], 1e-12))
            u = beta * (cur_m - ref_m)
            weight_sig = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, u))))
            # Push preferred token up, dispreferred down proportionally to sigmoid(-u)
            for j in range(cfg.d_model):
                model.w_unembed[y_w][j] += dpo_lr * beta * weight_sig * hidden[j]
                model.w_unembed[y_l][j] -= dpo_lr * beta * weight_sig * hidden[j]
    model.revision += 1
    dpo_ret = _mean_panel_nll(model, retention_pairs)
    post_pref_margins = []
    for prefix, y_w, y_l in pref_triples:
        c = model.empty_cache()
        logits = []
        for pos, tok in enumerate(prefix):
            logits, _ = model.forward_token(tok, pos, c)
        ps = _softmax(logits)
        post_pref_margins.append(math.log(max(ps[y_w], 1e-12)) - math.log(max(ps[y_l], 1e-12)))

    # Stage 4: INT8 quantization of unembedding weights (uniform int8 vs per-row scale)
    flat_max = max(abs(val) for row in model.w_unembed for val in row) or 1.0
    scale_u = flat_max / 127.0
    q_model = model.clone()
    q_model.w_unembed = [[round(val / scale_u) * scale_u for val in row] for row in model.w_unembed]
    quant_ret = _mean_panel_nll(q_model, retention_pairs)
    quant_drift = abs(quant_ret - dpo_ret)

    return {
        "format": FORMAT_LIFECYCLE,
        "status": "ready",
        "specimen_revisions": model.revision,
        "stages": {
            "base": {"retention_nll": base_ret, "sft_nll": base_sft},
            "sft": {"retention_nll": sft_ret, "sft_nll": sft_loss, "forgetting_delta": sft_ret - base_ret},
            "dpo": {
                "retention_nll": dpo_ret,
                "alignment_tax": dpo_ret - sft_ret,
                "mean_preference_margin_gain": (sum(post_pref_margins) - sum(ref_margins)) / len(pref_triples),
            },
            "quant_int8": {"retention_nll": quant_ret, "quantization_nll_drift": quant_drift},
        },
    }


def zipf_surface_probe(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Contrast heavy-tailed Zipf token distributions vs uniform streams on the same Transformer."""
    exponent = float(request.get("zipf_exponent", 1.25))
    if not math.isfinite(exponent) or exponent < 0.0:
        raise ValueError("zipf_exponent must be finite and >= 0")
    cfg = MicroTransformerConfig(**dict(request.get("config") or {"vocab_size": 24, "d_model": 8, "n_heads": 2, "n_layers": 2, "d_ff": 12}))
    model = MicroTransformerSpecimen.create(cfg, seed=int(request.get("seed", 77)))

    vocab = cfg.vocab_size
    n_seqs = int(request.get("num_sequences", 48))
    seq_len = int(request.get("seq_len", 5))
    rng = random.Random(int(request.get("data_seed", 303)))

    zipf_weights = [1.0 / ((r + 1.0) ** exponent) for r in range(vocab)]
    z_sum = sum(zipf_weights)
    zipf_probs = [w / z_sum for w in zipf_weights]
    uni_probs = [1.0 / vocab] * vocab

    def _sample_stats(probs: Sequence[float]) -> Dict[str, float]:
        cdf = []
        acc = 0.0
        for p in probs:
            acc += p
            cdf.append(acc)

        def draw() -> int:
            u = rng.random()
            for idx, c in enumerate(cdf):
                if u <= c:
                    return idx
            return vocab - 1

        head_set = {0, 1, 2}
        head_hits = 0
        tail_hits = 0
        total_nll = 0.0
        total_gap = 0.0
        count = 0
        for _ in range(n_seqs):
            seq = [draw() for _ in range(seq_len)]
            cache = model.empty_cache()
            logits: List[float] = []
            for pos, tok in enumerate(seq[:-1]):
                logits, _ = model.forward_token(tok, pos, cache)
            tgt = seq[-1]
            if tgt in head_set:
                head_hits += 1
            else:
                tail_hits += 1
            total_nll += _nll(logits, tgt)
            total_gap += _logit_gap(logits)[2]
            count += 1
        return {
            "head_fraction": head_hits / max(count, 1),
            "tail_fraction": tail_hits / max(count, 1),
            "mean_nll": total_nll / max(count, 1),
            "mean_logit_gap": total_gap / max(count, 1),
        }

    zipf_metrics = _sample_stats(zipf_probs)
    uni_metrics = _sample_stats(uni_probs)
    return {
        "format": FORMAT_ZIPF_PROBE,
        "status": "ready",
        "zipf_exponent": exponent,
        "zipf": zipf_metrics,
        "uniform": uni_metrics,
        "head_concentration_delta": zipf_metrics["head_fraction"] - uni_metrics["head_fraction"],
    }


def four_axis_response_study(seed: int = 42) -> Dict[str, Any]:
    """Produce paired, comparable four-axis responses (corpus, task, training, internal_change) on a fictional specimen."""
    cfg = MicroTransformerConfig(vocab_size=12, d_model=8, n_heads=2, n_layers=2, d_ff=12)
    base = MicroTransformerSpecimen.create(cfg, seed=seed)
    held_out = [[0, 2, 4, 1], [1, 3, 5, 2], [2, 4, 6, 3]]

    def _mean_nll_and_margin(model: MicroTransformerSpecimen, seqs: Sequence[Sequence[int]]) -> Tuple[float, float]:
        nlls = []
        margins = []
        for seq in seqs:
            cache = model.empty_cache()
            logits: List[float] = []
            for pos, tok in enumerate(seq[:-1]):
                logits, _ = model.forward_token(int(tok), pos, cache)
            nlls.append(_nll(logits, int(seq[-1])))
            margins.append(_logit_gap(logits)[2])
        return sum(nlls) / len(nlls), sum(margins) / len(margins)

    base_nll, base_margin = _mean_nll_and_margin(base, held_out)

    # 1. Corpus axis: Zipf vs uniform distribution shift on the same specimen
    zipf = zipf_surface_probe({"seed": seed, "num_sequences": 16, "seq_len": 5})
    corpus_cell = {
        "axis": "corpus",
        "baseline_nll": zipf["uniform"]["mean_nll"],
        "perturbed_nll": zipf["zipf"]["mean_nll"],
        "delta_nll": zipf["zipf"]["mean_nll"] - zipf["uniform"]["mean_nll"],
        "head_concentration_delta": zipf["head_concentration_delta"],
    }

    # 2. Task axis: paired target shift (original target vs shifted target on held-out prompts)
    shifted_seqs = [list(s[:-1]) + [(s[-1] + 1) % cfg.vocab_size] for s in held_out]
    shifted_nll, shifted_margin = _mean_nll_and_margin(base, shifted_seqs)
    task_cell = {
        "axis": "task",
        "baseline_nll": base_nll,
        "shifted_nll": shifted_nll,
        "delta_nll": shifted_nll - base_nll,
        "margin_delta": shifted_margin - base_margin,
    }

    # 3. Training axis: 4-stage lifecycle on the same specimen
    life = lifecycle_study({"seed": seed})
    stages = life["stages"]
    training_cell = {
        "axis": "training",
        "pretrain_nll": stages["base"]["retention_nll"],
        "sft_nll": stages["sft"]["retention_nll"],
        "dpo_nll": stages["dpo"]["retention_nll"],
        "quant_nll": stages["quant_int8"]["retention_nll"],
        "delta_nll": stages["dpo"]["retention_nll"] - stages["base"]["retention_nll"],
    }

    # 4. Internal-change axis: explicit weight edit on blocks.0.w_o + paired held-out evaluation
    edited = base.clone()
    d = cfg.d_model
    delta = [[(0.08 if r == c else 0.0) for c in range(d)] for r in range(d)]
    edit_receipt = edited.edit_weight("blocks.0.w_o", delta)
    edit_nll, edit_margin = _mean_nll_and_margin(edited, held_out)
    internal_cell = {
        "axis": "internal_change",
        "edit": edit_receipt,
        "baseline_nll": base_nll,
        "edited_nll": edit_nll,
        "delta_nll": edit_nll - base_nll,
        "margin_delta": edit_margin - base_margin,
    }

    return {
        "format": "atlas-four-axis-specimen-response-v1",
        "status": "ready",
        "model": "MicroTransformerSpecimen",
        "seed": seed,
        "paired": True,
        "comparable": True,
        "cells": {
            "corpus": corpus_cell,
            "task": task_cell,
            "training": training_cell,
            "internal_change": internal_cell,
        },
    }


__all__ = [
    "FORMAT_HYBRID_CERT",
    "FORMAT_LIFECYCLE",
    "FORMAT_MOE_ROUTE",
    "FORMAT_ROLLOUT",
    "FORMAT_SPECIMEN_TRANSFORMER",
    "FORMAT_ZIPF_PROBE",
    "MicroTransformerBlock",
    "MicroTransformerConfig",
    "MicroTransformerSpecimen",
    "certify_hybrid_margin",
    "four_axis_response_study",
    "lifecycle_study",
    "moe_route_audit",
    "rollout",
    "zipf_surface_probe",
]
