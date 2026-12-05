"""微型 Transformer 替身：配置、块结构与自回归模型本体。"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from .transformer_hybrid_numeric import _apply_rope, _dot, _fro_norm, _matvec, _rand_mat, _rmsnorm, _silu, _softmax, _vec_add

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
