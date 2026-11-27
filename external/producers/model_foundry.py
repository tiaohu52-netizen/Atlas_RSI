#!/usr/bin/env python3
"""模型铸造厂（P4 最小纵切）：构造带种植真值的 HF 工件，经真实 worker 管线回收。

本脚本是 Atlas 核心之外的用户生产者（`external/producers/`），不被 `atlas_runtime`
import。它做四件事：

1. `build`：按 `atlas.model_spec/1` 生成 tiny Llama 家族 HF 工件（config + safetensors）
   与 `planted.safetensors` 种植张量；同时把可从声明直接推出的真值写进
   `atlas.planted_truth/1`。
2. `oracle`：用独立 torch 前向（不经过 `atlas_runtime`）计算活头读数，补进真值。
3. `recover`：调用真实 `atlas measurement capture`（一次前向）取 tap 读数，调用
   `atlas component invoke` 取谱读数，按三要素判定并写 `atlas.foundry_report/1`。
4. `fuzz`：种子化在开放轴上采样规格，逐样本跑 build → truth → capture → spectrum →
   `envelope.assess` → `atlas check`，把结局分类写进 `atlas.fuzz_report/1`。
5. `all`：build + oracle + recover，产出可被 `atlas check` 校验的报告。

用法：
    python3 external/producers/model_foundry.py all --artifacts fixtures/foundry/artifacts \
        --work /tmp/atlas_foundry --report fixtures/foundry/report.json
    python3 external/producers/model_foundry.py fuzz --samples 16 --seed 1109 \
        --report fixtures/foundry/fuzz_report.json

依赖：torch / transformers / safetensors / numpy；运行前需要 Atlas 二进制
`target/debug/atlas` 与 DCU 库路径（见 AGENTS.md 构建命令）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ATLAS = ROOT / "target" / "debug" / "atlas"
DEFAULT_ARTIFACTS = ROOT / "fixtures" / "foundry" / "artifacts"
CASES = ROOT / "fixtures" / "foundry"

GENERATOR = "model_foundry.py"
#: v2：播种键加入张量名（v1 同形状张量逐字节相同）；工件写 realized_axes。
GENERATOR_VERSION = "2"
INPUT_IDS = [1, 2, 3, 4]

# 生产者声明表：用例如何从规格走到读数。所有量都是数据，不在 Rust 里写分支。
CASE_TABLE = [
    {
        "case_id": "causal_head",
        "mode": "planted",
        "spec": "causal_head/spec.json",
        "variant": "causal_head",
        "capture": "causal_head/capture.json",
        "truth": "causal_head/truth.json",
        "rows": [
            {"quantity": "layer0_attn_input_norm", "artifact": "attn0", "kind": "session_norm",
             "truth": "dead_attention_zero", "tolerance": "zero_abs"},
            {"quantity": "layer1_attn_input_norm", "artifact": "attn1", "kind": "session_norm",
             "truth": "oracle", "tolerance": "oracle_abs"},
        ],
    },
    {
        "case_id": "causal_head_null",
        "mode": "null",
        "null_of": "causal_head",
        "spec": "causal_head/null_spec.json",
        "variant": "causal_head_null",
        "capture": "causal_head/capture.json",
        "truth": "causal_head/null_truth.json",
        "rows": [
            {"quantity": "layer0_attn_input_norm", "artifact": "attn0", "kind": "session_norm"},
            {"quantity": "layer1_attn_input_norm", "artifact": "attn1", "kind": "session_norm"},
        ],
    },
    {
        "case_id": "task_vector",
        "mode": "planted",
        "spec": "task_vector/task_spec.json",
        "base_spec": "task_vector/base_spec.json",
        "variant": "task_vector_task",
        "base_variant": "task_vector_base",
        "truth": "task_vector/truth.json",
        "rows": [
            {"quantity": "task_vector_top_singular_value", "kind": "spectrum",
             "buffer": "planted.task_vector", "delta": True, "index": 0,
             "truth": "buffer_spectrum", "tolerance": "spectrum_abs"},
            {"quantity": "task_vector_second_singular_value", "kind": "spectrum",
             "buffer": "planted.task_vector", "delta": True, "index": 1,
             "truth": "buffer_spectrum", "tolerance": "spectrum_abs"},
        ],
    },
    {
        "case_id": "known_spectrum",
        "mode": "planted",
        "spec": "known_spectrum/spec.json",
        "variant": "known_spectrum",
        "truth": "known_spectrum/truth.json",
        "rows": [
            {"quantity": "spectrum_top_singular_value", "kind": "spectrum",
             "buffer": "planted.spectrum", "index": 0,
             "truth": "buffer_spectrum", "tolerance": "spectrum_abs"},
            {"quantity": "spectrum_second_singular_value", "kind": "spectrum",
             "buffer": "planted.spectrum", "index": 1,
             "truth": "buffer_spectrum", "tolerance": "spectrum_abs"},
            {"quantity": "spectrum_large_top_singular_value", "kind": "spectrum",
             "buffer": "planted.spectrum_large", "index": 0,
             "truth": "buffer_spectrum", "tolerance": "spectrum_abs"},
        ],
    },
    {
        "case_id": "merge",
        "mode": "planted",
        "spec": "merge/merged_spec.json",
        "base_spec": "merge/base_spec.json",
        "variant": "merge_merged",
        "base_variant": "merge_base",
        "truth": "merge/truth.json",
        "rows": [
            {"quantity": "merge_delta_top_singular_value", "kind": "spectrum",
             "buffer": "planted.merge_source", "delta": True, "index": 0,
             "truth": "buffer_spectrum", "tolerance": "spectrum_abs"},
            {"quantity": "merge_delta_second_singular_value", "kind": "spectrum",
             "buffer": "planted.merge_source", "delta": True, "index": 1,
             "truth": "buffer_spectrum", "tolerance": "spectrum_abs"},
        ],
    },
]


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value) -> str:
    return "sha256:" + hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def target_seed(seed: int, name: str) -> int:
    raw = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).digest()[:8]
    return int.from_bytes(raw, "little") % (2**31)


def match_target(pattern: str, name: str) -> bool:
    if pattern == "*":
        return True
    if pattern.startswith("*"):
        return name.endswith(pattern[1:])
    return name == pattern


def build_tensor(rule: dict, shape, seed: int, name: str = ""):
    """按规则与**张量名**播种。名字必须进种子：否则同形状张量逐字节相同，
    “独立权重”只是同一矩阵的副本（v1 的缺陷，见 DESIGN_PROPOSITION_RECURSION §1）。"""
    import torch

    dist = rule.get("dist", "normal")
    params = rule.get("params", {})
    key = f"{name}|{json.dumps(rule, sort_keys=True)}"
    generator = torch.Generator().manual_seed(target_seed(seed, key))
    if dist == "zeros":
        return torch.zeros(shape)
    if dist == "constant":
        return torch.full(shape, float(params.get("value", 0.0)))
    if dist == "ones":
        return torch.ones(shape)
    if dist == "normal":
        return torch.randn(shape, generator=generator) * float(params.get("std", 0.02))
    if dist == "uniform":
        low, high = float(params.get("low", -0.02)), float(params.get("high", 0.02))
        return low + (high - low) * torch.rand(shape, generator=generator)
    raise SystemExit(f"未知权重分布 `{dist}`：生成器不猜")


def layer_index(location: str) -> int:
    if not location.startswith("layer"):
        raise SystemExit(f"dead_attention 位置必须是 layer<N>，收到 `{location}`")
    return int(location[len("layer"):])


class Refusal(Exception):
    """规格声明了生成器未实现的轴；诚实拒绝是正确行为，不是崩溃。"""


def _post_norm_decoder_forward(self, hidden_states, attention_mask=None, position_ids=None,
                               past_key_values=None, use_cache=False, cache_position=None,
                               position_embeddings=None, **kwargs):
    """Post-norm decoder 前向（HF Llama 内核是 pre-norm）。

    与 pre-norm 的唯一区别：norm 作用在**残差相加之后**，不是之前。
    只复用内核的 `self_attn` / `mlp` / 两个 norm 模块，不重写它们。
    """
    residual = hidden_states
    attn_out = self.self_attn(hidden_states, position_embeddings=position_embeddings,
                              attention_mask=attention_mask, past_key_values=past_key_values,
                              cache_position=cache_position, **kwargs)
    hidden_states = attn_out[0] if isinstance(attn_out, tuple) else attn_out
    hidden_states = self.input_layernorm(residual + hidden_states)

    residual = hidden_states
    hidden_states = self.mlp(hidden_states)
    hidden_states = self.post_attention_layernorm(residual + hidden_states)
    return hidden_states


def _enable_post_norm(model) -> None:
    """把**这些** decoder 层实例绑定成 post-norm 前向。

    逐实例绑定，不改 `LlamaDecoderLayer.forward`（类级替换会污染同进程里所有
    pre-norm 模型，v1 的缺陷）。
    """
    import types

    for layer in model.model.layers:
        layer.forward = types.MethodType(_post_norm_decoder_forward, layer)


def unsupported_axes(spec: dict) -> list[str]:
    """列出生成器未实现的声明轴；空列表 = 该规格可被如实铸造。"""
    reasons: list[str] = []
    arch = spec.get("architecture", {})
    blocks = arch.get("blocks", [])
    if not blocks:
        return ["architecture.blocks 为空"]
    first = blocks[0]
    for index, block in enumerate(blocks):
        prefix = f"blocks[{index}]"
        if block.get("kind") != "dense":
            reasons.append(f"{prefix}.kind={block.get('kind')} 未实现（只铸造 dense）")
        if block.get("norm_kind") not in ("rmsnorm", "layernorm"):
            reasons.append(f"{prefix}.norm_kind={block.get('norm_kind')} 未实现（只铸造 rmsnorm/layernorm）")
        if block.get("norm_placement") not in ("pre", "post"):
            reasons.append(f"{prefix}.norm_placement={block.get('norm_placement')} 未实现（只铸造 pre/post）")
        if block.get("activation") not in ("silu", "gelu"):
            reasons.append(f"{prefix}.activation={block.get('activation')} 未实现（只铸造 silu/gelu）")
        if block.get("moe"):
            reasons.append(f"{prefix}.moe 未实现")
        if block.get("ssm"):
            reasons.append(f"{prefix}.ssm 未实现")
        attention = block.get("attention_kind")
        heads = int(block.get("heads", 0))
        kv_heads = block.get("kv_heads")
        if attention not in ("mha", "gqa"):
            reasons.append(f"{prefix}.attention_kind={attention} 未实现（只铸造 mha/gqa）")
        elif attention == "mha":
            if kv_heads is not None and int(kv_heads) != heads:
                reasons.append(f"{prefix} 声明 mha 但 kv_heads={kv_heads} != heads={heads}")
        elif kv_heads is None:
            reasons.append(f"{prefix} 声明 gqa 但缺 kv_heads")
        else:
            kv = int(kv_heads)
            if kv <= 0 or kv >= heads or heads % kv != 0:
                reasons.append(f"{prefix} 的 gqa 商不整除：heads={heads} kv_heads={kv}")
        if block.get("d_model") != first.get("d_model") or block.get("heads") != first.get("heads"):
            reasons.append(f"{prefix} 与 blocks[0] 不同构（最小纵切只支持同构 dense）")
    if spec.get("lora"):
        reasons.append("lora 未实现（不在最小纵切）")
    if spec.get("quantization"):
        reasons.append("quantization 未实现（不在最小纵切）")
    return reasons


def verify_artifact_config(spec: dict, artifact_dir: Path) -> list[str]:
    """独立核对铸出的 HF config 是否就是声明的那台机器。"""
    config = load_json(artifact_dir / "config.json")
    arch = spec["architecture"]
    first = arch["blocks"][0]
    expected = {
        "hidden_size": int(first["d_model"]),
        "num_hidden_layers": len(arch["blocks"]),
        "num_attention_heads": int(first["heads"]),
        "num_key_value_heads": int(first.get("kv_heads") or first["heads"]),
        "intermediate_size": int(round(int(first["d_model"]) * float(first["mlp_ratio"]))),
        "tie_word_embeddings": bool(arch["tie_embeddings"]),
        "hidden_act": str(first["activation"]),
        "norm_kind": str(first["norm_kind"]),
        "norm_placement": str(first["norm_placement"]),
    }
    mismatches = []
    for key, want in expected.items():
        # norm_kind / norm_placement 是本轮新增的声明轴；旧工件没有这两个键，
        # 不追责（它们不是内核字段，缺省不等于声明错误）。
        if key in ("norm_kind", "norm_placement") and key not in config:
            continue
        got = config.get(key)
        if key == "tie_word_embeddings":
            got = bool(got)
        if got != want:
            mismatches.append(f"config.{key}={got} 与声明 {want} 不一致")
    if str(first["norm_kind"]) == "layernorm":
        # 声明 layernorm 必须落到张量上：RMSNorm 没有 bias，缺 bias 就是声明未实现。
        from safetensors import safe_open

        with safe_open(str(artifact_dir / "model.safetensors"), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
        wanted = ["model.norm.bias"]
        for index in range(len(arch["blocks"])):
            wanted += [f"model.layers.{index}.input_layernorm.bias",
                       f"model.layers.{index}.post_attention_layernorm.bias"]
        for key in wanted:
            if key not in keys:
                mismatches.append(f"声明 layernorm 但 {key} 不在工件里")
    manifest_path = artifact_dir / "foundry.json"
    if manifest_path.is_file():
        realized = (load_json(manifest_path).get("realized_axes") or {})
        if realized.get("norm_placement") != first["norm_placement"]:
            mismatches.append(
                f"foundry.json realized_axes.norm_placement={realized.get('norm_placement')} "
                f"与声明 {first['norm_placement']} 不一致")
    return mismatches


def build_artifact(spec_path: Path, out_dir: Path) -> dict:
    spec = load_json(spec_path)
    if spec.get("schema") != "atlas.model_spec/1":
        raise SystemExit(f"{spec_path} 不是 atlas.model_spec/1")
    reasons = unsupported_axes(spec)
    if reasons:
        raise Refusal("；".join(reasons))
    arch = spec["architecture"]
    blocks = arch["blocks"]
    first = blocks[0]
    if int(first["d_model"]) % int(first["heads"]) != 0:
        raise SystemExit(f"d_model={first['d_model']} 不能被 heads={first['heads']} 整除")

    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from safetensors.torch import save_file

    seed = int(spec["meta"]["seed"])
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=int(arch["vocab_size"]),
        hidden_size=int(first["d_model"]),
        intermediate_size=int(round(first["d_model"] * float(first["mlp_ratio"]))),
        num_hidden_layers=len(blocks),
        num_attention_heads=int(first["heads"]),
        num_key_value_heads=int(first.get("kv_heads") or first["heads"]),
        max_position_embeddings=int(arch["ctx_len"]),
        tie_word_embeddings=bool(arch["tie_embeddings"]),
        attention_bias=False,
        mlp_bias=False,
        hidden_act=str(first["activation"]),
    )
    config.architectures = ["LlamaForCausalLM"]
    # norm 轴：Llama 内核是 RMSNorm + pre-norm。
    #   * layernorm：替换 norm 模块（前向不变）；
    #   * post-norm：替换 decoder 前向（norm 作用在残差相加之后）。
    config.norm_kind = str(first["norm_kind"])
    config.norm_placement = str(first["norm_placement"])
    model = LlamaForCausalLM(config)
    if first["norm_placement"] == "post":
        _enable_post_norm(model)
    if first["norm_kind"] == "layernorm":
        import torch.nn as nn

        eps = float(getattr(config, "rms_norm_eps", 1e-6))
        width = int(first["d_model"])
        for layer in model.model.layers:
            layer.input_layernorm = nn.LayerNorm(width, eps=eps, elementwise_affine=True)
            layer.post_attention_layernorm = nn.LayerNorm(width, eps=eps, elementwise_affine=True)
        # 末端 norm 也在声明轴上：漏掉它会让工件变成“层内 LayerNorm + 末端 RMSNorm”
        # 的混合体，声明与实现不符。
        model.model.norm = nn.LayerNorm(width, eps=eps, elementwise_affine=True)

    weights = spec["weights"]
    default_rule = {"dist": weights.get("default_dist", "normal"), "params": weights.get("default_params", {})}
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(build_tensor(default_rule, param.shape, seed, name).to(param.dtype))
        for index, rule in enumerate(weights["rules"]):
            matched = False
            for name, param in model.named_parameters():
                if match_target(rule["target"], name):
                    param.copy_(build_tensor(rule, param.shape, seed + index * 100003, name).to(param.dtype))
                    matched = True
            if not matched:
                raise SystemExit(f"权重规则目标 `{rule['target']}` 没有命中任何张量")

    planted: dict[str, "torch.Tensor"] = {}
    with torch.no_grad():
        for structure in spec["planted"]["structures"]:
            kind = structure["kind"]
            location = structure["location"]
            params = structure.get("params", {})
            if kind == "dead_attention":
                index = layer_index(location)
                suffix = [s for s in params.get("zero", [])]
                if not suffix:
                    raise SystemExit("dead_attention 缺 zero 列表")
                for name, param in model.named_parameters():
                    if name.startswith(f"model.layers.{index}.self_attn.") and any(name.endswith(s) for s in suffix):
                        param.zero_()
            elif kind == "planted_buffer":
                matrix = params.get("matrix")
                if matrix is None:
                    raise SystemExit(f"{location} 缺 matrix")
                planted[location] = torch.tensor(matrix, dtype=torch.float32)
            else:
                raise SystemExit(f"未知种植结构 `{kind}`：生成器不猜")

    out_dir.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    if config.tie_word_embeddings:
        # safetensors 拒绝共享存储；HF 约定共享权重只存 embed_tokens，加载时再系回。
        state.pop("lm_head.weight", None)
    save_file({name: tensor.detach().cpu().contiguous() for name, tensor in state.items()},
              str(out_dir / "model.safetensors"))
    if planted:
        save_file({name: tensor.contiguous() for name, tensor in planted.items()},
                  str(out_dir / "planted.safetensors"))
    config.save_pretrained(str(out_dir))
    # 工件自带“我实现了哪些轴”的清单：装载方据此实例化，而不是猜 HF 默认语义。
    dump_json(out_dir / "foundry.json", {
        "schema": "atlas.foundry_artifact/1",
        "spec_id": spec["meta"]["id"],
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "realized_axes": {
            "norm_kind": str(first["norm_kind"]),
            "norm_placement": str(first["norm_placement"]),
            "activation": str(first["activation"]),
            "attention_kind": str(first["attention_kind"]),
            "final_norm": True,
        },
    })
    # tokenizer 工件：词表大小与声明一致，供 installed-transformers 识别文本入口。
    from tokenizers import Tokenizer, models as tokenizer_models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    vocab.update({f"tok{i}": i for i in range(3, int(arch["vocab_size"]))})
    tokenizer = Tokenizer(tokenizer_models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="<s>", eos_token="</s>", unk_token="<unk>"
    ).save_pretrained(str(out_dir))
    return spec


def base_truth(spec: dict, spec_path: Path) -> dict:
    return {
        "schema": "atlas.planted_truth/1",
        "spec_id": spec["meta"]["id"],
        "spec_digest": file_digest(spec_path),
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "rows": [],
    }


def spectrum_orbit_dim(m: int, n: int, rank: int | None = None) -> int:
    """`O(m)×O(n)` 在 m×n 矩阵上的轨道维数（= 谱测量的规范维数）。

    满秩点 Σ = diag(σ₁…σ_k, 0…) 的稳定子含 `O(m−k)`（m ≥ n 时的零行块）；
    秩 r < min(m,n) 时两个零空间里的旋转也保持矩阵不变，稳定子维数为
    `C(m−r,2) + C(n−r,2)`。秩必须由实测谱给出，不能假设满秩再倒推。
    """
    long, short = max(m, n), min(m, n)
    r = short if rank is None else max(0, min(rank, short))
    stabilizer = (long - r) * (long - r - 1) // 2 + (short - r) * (short - r - 1) // 2
    return (long * (long - 1) + short * (short - 1)) // 2 - stabilizer


def matrix_numerical_rank(matrix) -> tuple[int, float]:
    """从矩阵的实测谱算数值秩：`rank = #{σ > max(m,n)·eps·σ_max}`。

    阈值取 LAPACK 惯例；返回 `(rank, tolerance)`，证书里两者一起落盘，
    规则才能区分「测出来是满秩」和「按形状假设满秩」。
    """
    import numpy as np

    rows, cols = len(matrix), len(matrix[0])
    singular = singular_values(matrix)
    largest = singular[0] if singular else 0.0
    tolerance = max(rows, cols) * float(np.finfo(np.float64).eps) * largest
    if tolerance <= 0.0:
        tolerance = float(np.finfo(np.float64).tiny)
    rank = sum(1 for value in singular if value > tolerance)
    return rank, tolerance


def make_identifiability(spec: dict, spec_path: Path) -> dict:
    """参数块的一阶可识别性证书：`measured_rank + gauge_dim = ambient_dim`。

    只给 `planted_buffer`（矩阵、谱测量）登记。`measured_rank` 由矩阵的数值谱
    算出（不是 `min(m,n)` 的形状假设）：秩亏的种植矩阵会如实得到更小的秩，
    状态随之降为 `gauge_only`。其他结构（如 dead_attention）没有声明测量算子
    ⇒ **不给证书**，不猜。
    """
    structures = []
    for structure in spec["planted"]["structures"]:
        if structure["kind"] != "planted_buffer":
            continue
        matrix = structure["params"]["matrix"]
        rows, cols = len(matrix), len(matrix[0])
        ambient_dim = rows * cols
        measured_rank, rank_tolerance = matrix_numerical_rank(matrix)
        gauge_dim = spectrum_orbit_dim(rows, cols, measured_rank)
        status = "identifiable" if measured_rank + gauge_dim == ambient_dim else "gauge_only"
        structures.append({
            "structure": structure["location"],
            "kind": "matrix",
            "invariant": "spectrum",
            "symmetry": "orthogonal",
            "ambient_dim": ambient_dim,
            "gauge_dim": gauge_dim,
            "measured_rank": measured_rank,
            "status": status,
            "rank_source": "numerical_svd",
            "rank_tolerance": rank_tolerance,
        })
    return {
        "schema": "atlas.identifiability/1",
        "spec_id": spec["meta"]["id"],
        "spec_digest": file_digest(spec_path),
        "structures": structures,
    }


def tolerance(spec: dict, key: str) -> tuple[float, str]:
    tolerances = spec["meta"].get("tolerances", {})
    if key not in tolerances:
        raise SystemExit(f"规格 {spec['meta']['id']} 缺容差 `{key}`：不设默认值")
    return float(tolerances[key]), f"{spec['meta']['id']}#/meta/tolerances/{key}"


def singular_values(matrix) -> list[float]:
    import numpy as np

    values = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    return [float(v) for v in values]


def make_truth(case: dict, spec: dict, spec_path: Path, artifacts_root: Path) -> dict:
    truth = base_truth(spec, spec_path)
    for row in case["rows"]:
        if row.get("truth") == "dead_attention_zero":
            value, source = 0.0, tolerance(spec, row["tolerance"])
            truth["rows"].append({
                "quantity": row["quantity"],
                "location": "layer0.self_attn.o_proj/input",
                "expected_value": value,
                "tolerance": source[0],
                "tolerance_source": source[1],
                "derivation": "dead_attention 把 layer0 的 V/O 清零 ⇒ 注意力输出逐元素为零",
            })
        elif row.get("truth") == "buffer_spectrum":
            matrix = load_planted(case, artifacts_root, row["buffer"], delta=row.get("delta", False))
            values = singular_values(matrix)
            if row["index"] >= len(values):
                raise SystemExit(f"{row['quantity']} 的谱没有第 {row['index']} 个奇异值")
            source = tolerance(spec, row["tolerance"])
            truth["rows"].append({
                "quantity": row["quantity"],
                "location": row["buffer"],
                "expected_value": values[row["index"]],
                "tolerance": source[0],
                "tolerance_source": source[1],
                "derivation": "种植张量（或 base→task 差）的 float64 SVD",
            })
        # truth = oracle 的行由 `oracle` 子命令补充
    return truth


def read_safetensors(path: Path):
    from safetensors.torch import load_file

    return load_file(str(path))


def load_planted(case: dict, artifacts_root: Path, buffer: str, delta: bool):
    import numpy as np

    spec_variant = artifacts_root / case["variant"]
    values = read_safetensors(spec_variant / "planted.safetensors")[buffer].to(torch_float64()).numpy()
    if not delta:
        return values
    base_variant = artifacts_root / case["base_variant"]
    base = read_safetensors(base_variant / "planted.safetensors")[buffer].to(torch_float64()).numpy()
    return values - base


def torch_float64():
    import torch

    return torch.float64


def oracle_rows(case: dict, spec: dict) -> list[dict]:
    """独立前向：不经 atlas_runtime，读 o_proj 输入的 Frobenius 范数。"""
    import torch
    from transformers import AutoModelForCausalLM

    artifact = ARTIFACTS / case["variant"]
    model = AutoModelForCausalLM.from_pretrained(str(artifact))
    model.eval()
    captured: dict[str, torch.Tensor] = {}

    def hook(name):
        def inner(module, inputs):
            captured[name] = inputs[0].detach().clone()
        return inner

    handles = [
        model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(hook("attn0")),
        model.model.layers[1].self_attn.o_proj.register_forward_pre_hook(hook("attn1")),
    ]
    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([INPUT_IDS], dtype=torch.long))
    finally:
        for handle in handles:
            handle.remove()
    rows = []
    tolerance_value = tolerance(spec, "oracle_abs")
    for row in case["rows"]:
        if row.get("truth") != "oracle":
            continue
        tensor = captured[row["artifact"]][0].to(torch.float64)
        rows.append({
            "quantity": row["quantity"],
            "location": "layer1.self_attn.o_proj/input",
            "expected_value": float(torch.linalg.vector_norm(tensor)),
            "tolerance": tolerance_value[0],
            "tolerance_source": tolerance_value[1],
            "derivation": "独立 torch 前向（不经 atlas_runtime）的同一 tap 范数",
        })
    return rows


def run_capture(atlas: Path, model_dir: Path, capture_path: Path, work_dir: Path) -> dict:
    session_path = work_dir / "session.json"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["ATLAS_ROOT"] = str(ROOT)
    env["PYTHONPATH"] = os.pathsep.join([
        str(ROOT), str(ROOT / "atlas_runtime"), str(ROOT / "python"), env.get("PYTHONPATH", "")
    ])
    completed = subprocess.run(
        [str(atlas), "measurement", "capture",
         "--dir", str(work_dir), "--model", str(model_dir),
         "--input-ids", json.dumps(INPUT_IDS), "--capture", str(capture_path),
         "--out", str(session_path)],
        capture_output=True, text=True, env=env,
    )
    if completed.returncode != 0:
        raise SystemExit("measurement capture failed:\n" + completed.stdout + "\n" + completed.stderr)
    return load_json(session_path)


def session_norm(session: dict, artifact_id: str) -> float:
    artifact = next((a for a in session["artifacts"] if a["id"] == artifact_id), None)
    if artifact is None:
        raise SystemExit(f"session 缺 artifact `{artifact_id}`")
    if artifact.get("status") != "observed":
        raise SystemExit(f"artifact `{artifact_id}` 未观测成功：{artifact.get('status')}")
    return float(artifact["summary"]["norm"])


def invoke_spectrum(atlas: Path, matrix, work_dir: Path, tag: str) -> dict:
    import numpy as np

    values = np.asarray(matrix, dtype=np.float64)
    rows, cols = values.shape
    request = {
        "operation": "weights.spectrum",
        "inputs": {
            "request": {
                "kind": "inline",
                "value": {
                    "schema": "atlas.weight_spectrum_request/1",
                    "value": {
                        "matrix": [float(x) for x in values.reshape(-1)],
                        "rows": int(rows),
                        "cols": int(cols),
                        "relative_tolerance": 1e-12,
                        "entropy_floor": 1e-12,
                        "top_k": int(min(rows, cols)),
                    },
                },
            }
        },
    }
    request_path = work_dir / f"spectrum_{tag}.json"
    dump_json(request_path, request)
    completed = subprocess.run(
        [str(atlas), "component", "invoke", str(request_path)],
        capture_output=True, text=True,
    )
    payload = completed.stdout.strip()
    if not payload:
        raise SystemExit(f"component invoke 无输出：{completed.stderr}")
    return json.loads(payload)


def recovery_status(measured, expected, tolerance_value) -> str:
    if measured is None or expected is None or tolerance_value is None:
        return "undetermined"
    if tolerance_value <= 0.0:
        return "undetermined"
    return "recovered" if abs(measured - expected) <= tolerance_value else "mismatch"


def invoke_assess(
    atlas: Path, case: dict, spec: dict, rows: list[dict], work_dir: Path, spec_digest: str | None = None
) -> dict | None:
    """把「每条可判定回收行的 |measured-expected| ≤ 容差」交给既有 `envelope.assess`。"""
    requirements, statistics, predicates = [], [], []
    for index, row in enumerate(rows):
        if row.get("expected") is None or row.get("status") == "needs_backend":
            continue
        statistic_id = f"margin_{index}"
        identity = {
            "id": statistic_id,
            "quantity": "foundry.recovery_margin",
            "estimator": GENERATOR,
            "scope": case["case_id"],
        }
        requirements.append({
            "id": f"req_{index}",
            "role": "measurement",
            "required": True,
            "identity": identity,
            "accepted_statuses": ["observed"],
        })
        statistics.append({
            "identity": identity,
            "status": "observed",
            "value": abs(float(row["measured"]) - float(row["expected"])),
            "uncertainty": 0.0,
            "evidence": {"id": row["provenance"], "schema": "atlas.operation_result/1"},
        })
        predicates.append({
            "compare": {
                "statistic": statistic_id,
                "op": "le",
                "bound": {
                    "value": float(row["tolerance"]),
                    "declared_by": GENERATOR,
                    "reference": row["tolerance_source"],
                },
            }
        })
    if not requirements:
        return None
    request = {
        "schema": "atlas.answerable_request/1",
        "id": f"foundry.{case['case_id']}",
        "envelope": {
            "schema": "atlas.answerable_envelope/1",
            "id": f"foundry.{case['case_id']}.envelope",
            "problem_family": "foundry_recovery",
            "target_question": {
                "id": case["case_id"],
                "statement": "planted truth recovered within declared tolerance",
            },
            "requirements": requirements,
            "assumptions": [],
            "predicate": {"all": {"items": predicates}},
            "invalidation": [],
        },
        "evidence": {
            "schema": "atlas.evidence_summary/1",
            "id": f"foundry.{case['case_id']}.evidence",
            "model": {
                "kind": "spec_sha256",
                "value": spec["meta"]["id"] + "#" + (spec_digest or file_digest(CASES / case["spec"])),
            },
            "statistics": statistics,
        },
    }
    request_path = work_dir / "assess_request.json"
    dump_json(request_path, request)
    invocation = {
        "operation": "envelope.assess",
        "inputs": {
            "request": {
                "kind": "inline",
                "value": {"schema": "atlas.answerable_request/1", "value": request},
            }
        },
    }
    invocation_path = work_dir / "assess_invocation.json"
    dump_json(invocation_path, invocation)
    completed = subprocess.run(
        [str(atlas), "component", "invoke", str(invocation_path)],
        capture_output=True, text=True,
    )
    payload = completed.stdout.strip()
    if not payload:
        raise SystemExit(f"envelope.assess 无输出：{completed.stderr}")
    result = json.loads(payload)
    if result.get("status") != "ready":
        raise SystemExit(f"envelope.assess 未产出判定：{payload}")
    value = result["output"]["value"]
    return {
        "request_id": request["id"],
        "envelope": value["envelope"],
        "id": value["id"],
        "status": value["status"],
        "satisfied": value.get("satisfied", []),
        "missing": value.get("missing", []),
        "blocked": value.get("blocked", []),
    }


def recover_case(atlas: Path, case: dict, spec: dict, truth: dict, work_root: Path) -> dict:
    work_dir = work_root / case["case_id"]
    work_dir.mkdir(parents=True, exist_ok=True)
    session = None
    if case.get("capture"):
        session = run_capture(atlas, ARTIFACTS / case["variant"], CASES / case["capture"], work_dir / "capture")
    truth_by_quantity = {row["quantity"]: row for row in truth["rows"]}
    rows = []
    for row in case["rows"]:
        expected_row = truth_by_quantity.get(row["quantity"])
        measured = None
        provenance = ""
        status = "undetermined"
        if row["kind"] == "session_norm":
            measured = session_norm(session, row["artifact"])
            provenance = f"measurement:{session['id']}#artifacts/{row['artifact']}"
        elif row["kind"] == "spectrum":
            matrix = load_planted(case, ARTIFACTS, row["buffer"], delta=row.get("delta", False))
            result = invoke_spectrum(atlas, matrix, work_dir, row["quantity"])
            provenance = f"component:weights.spectrum#{row['buffer']}"
            if result.get("status") != "ready":
                status = "needs_backend"
            else:
                values = result["output"]["value"]["singular_values"]
                if row["index"] >= len(values):
                    raise SystemExit(f"Atlas 谱没有第 {row['index']} 个奇异值")
                measured = float(values[row["index"]])
        else:
            raise SystemExit(f"未知读数类型 `{row['kind']}`")
        if status != "needs_backend":
            if case["mode"] == "null":
                status = "undetermined"
            else:
                status = recovery_status(
                    measured,
                    expected_row["expected_value"] if expected_row else None,
                    expected_row["tolerance"] if expected_row else None,
                )
        rows.append({
            "quantity": row["quantity"],
            "location": (expected_row or {}).get("location", row["quantity"]),
            "measured": measured,
            "expected": expected_row["expected_value"] if expected_row else None,
            "tolerance": expected_row["tolerance"] if expected_row else None,
            "tolerance_source": expected_row["tolerance_source"] if expected_row else None,
            "status": status,
            "truth_ref": f"{CASES / case['truth']}#/rows/{truth['rows'].index(expected_row)}" if expected_row else None,
            "provenance": provenance or "producer:no-reading",
            "evidence_surface": "worker_capture" if row["kind"] == "session_norm" else "static_tensor",
            "session": session["id"] if session else None,
        })
    case_report = {
        "case_id": case["case_id"],
        "mode": case["mode"],
        "null_of": case.get("null_of"),
        "relationship": "planted_structure_recovery",
        "sessions": [session["id"]] if session else [],
        "rows": rows,
    }
    if case["mode"] == "planted":
        assessment = invoke_assess(atlas, case, spec, rows, work_dir)
        if assessment is None:
            raise SystemExit(f"用例 {case['case_id']} 没有可判定的回收行，无法走 envelope.assess")
        case_report["assessment"] = assessment
    return case_report


def report_counts(cases: list[dict]) -> dict:
    counts = {"planted_cases": 0, "null_cases": 0, "rows": 0, "recovered": 0,
              "mismatch": 0, "undetermined": 0, "needs_backend": 0, "refuted": 0,
              "session_backed_rows": 0, "no_session_rows": 0}
    for case in cases:
        counts["planted_cases" if case["mode"] == "planted" else "null_cases"] += 1
        for row in case["rows"]:
            counts["rows"] += 1
            if row.get("session"):
                counts["session_backed_rows"] += 1
            else:
                counts["no_session_rows"] += 1
            key = row["status"]
            if key in counts:
                counts[key] += 1
    return counts


# —— 架构空间 fuzz（T5.4）：种子化采样 + 失败分类 ——

# 生成器**确实未实现**的轴（layernorm/gelu/post-norm 均已实现，见 build_artifact）。
FUZZ_UNSUPPORTED = [
    ("moe", "4e2"),
    ("ssm", "d8"),
    ("lora", "r4"),
    ("quantization", "int8"),
    ("attention_kind", "linear"),
]

FUZZ_MATRICES = [
    [[5.0, 0.0], [0.0, 2.0]],
    [[3.0, 0.0], [0.0, 0.0]],
    [[7.0, 0.0], [0.0, 1.0]],
    [[4.0, 0.0], [0.0, 0.0]],
]


def _make_spec(rng: random.Random, seed: int, index: int, override: dict) -> dict:
    d_model, heads = rng.choice([(32, 4), (48, 4), (64, 4), (64, 8)])
    if rng.random() < 0.5:
        attention, kv_heads = "mha", heads
    else:
        ratio = rng.choice([r for r in (2, 4) if heads % r == 0])
        attention, kv_heads = "gqa", heads // ratio
    block = {
        "kind": "dense",
        "d_model": d_model,
        "heads": heads,
        "kv_heads": kv_heads,
        "norm_kind": "rmsnorm",
        "norm_placement": "pre",
        "attention_kind": attention,
        "activation": "silu",
        "mlp_ratio": 2.0,
    }
    if "kind" in override and override["kind"] == "moe":
        block["kind"] = "moe"
        block["moe"] = {"experts": 4, "top_k": 2, "route_bias": False}
    if "kind" in override and override["kind"] == "ssm":
        block["kind"] = "ssm"
        block["ssm"] = {"d_state": 8, "dt_rank": 2, "conv": 2}
    for key in ("norm_kind", "norm_placement", "activation", "attention_kind"):
        if key in override:
            block[key] = override[key]
    spec = {
        "schema": "atlas.model_spec/1",
        "meta": {
            "id": f"fuzz.s{index:02d}",
            "version": "1",
            "seed": seed * 1000 + index,
            "generator_version": GENERATOR_VERSION,
            "tolerances": {"zero_abs": 1e-6, "oracle_abs": 1e-4, "spectrum_abs": 1e-6},
            "description": "fuzz 采样：逐轴组合，未实现轴必须诚实拒绝",
        },
        "architecture": {
            "blocks": [dict(block), dict(block)],
            "vocab_size": 64,
            "ctx_len": 32,
            "tie_embeddings": bool(rng.random() < 0.5),
            "lm_head_bias": False,
        },
        "weights": {"rules": [], "default_dist": "normal", "default_params": {"std": 0.02}},
        "planted": {
            "structures": [
                {
                    "kind": "planted_buffer",
                    "location": "fuzz.buffer",
                    "params": {"matrix": rng.choice(FUZZ_MATRICES)},
                }
            ]
        },
    }
    if override.get("lora"):
        spec["lora"] = {"targets": ["q_proj"], "rank": 4, "alpha": 8.0, "merge": False}
    if override.get("quantization"):
        spec["quantization"] = {"format": "int8", "bits": 8}
    return spec


def sample_specs(seed: int, count: int) -> list[dict]:
    """前 N 个样本逐轴覆盖未实现声明，其余为可铸造组合；顺序按种子打乱。"""
    rng = random.Random(seed)
    specs: list[dict] = []
    index = 0
    for axis, value in FUZZ_UNSUPPORTED:
        if len(specs) >= count:
            break
        override = {"kind": axis} if axis in ("moe", "ssm") else {axis: value}
        specs.append(_make_spec(rng, seed, index, override))
        index += 1
    while len(specs) < count:
        specs.append(_make_spec(rng, seed, index, {}))
        index += 1
    rng.shuffle(specs)
    return specs


def fuzz_axes(spec: dict) -> dict:
    arch = spec["architecture"]
    first = arch["blocks"][0]
    kv_heads = first.get("kv_heads") or first["heads"]
    moe = first.get("moe")
    ssm = first.get("ssm")
    lora = spec.get("lora")
    quant = spec.get("quantization")
    return {
        "attention_kind": str(first.get("attention_kind")),
        "gqa_ratio": str(int(first["heads"]) // int(kv_heads)),
        "norm_kind": str(first.get("norm_kind")),
        "norm_placement": str(first.get("norm_placement")),
        "activation": str(first.get("activation")),
        "moe": "none" if not moe else f"{moe['experts']}e{moe['top_k']}",
        "ssm": "none" if not ssm else f"d{ssm['d_state']}",
        "tied_embeddings": "true" if arch["tie_embeddings"] else "false",
        "lora": "none" if not lora else f"r{lora['rank']}",
        "quantization": "none" if not quant else str(quant["format"]),
    }


def fuzz_counts(cases: list[dict]) -> dict:
    counts = {"samples": len(cases), "ok": 0, "honest_refusal": 0, "failures": 0,
              "crash": 0, "silent_wrong": 0, "architecture_guess": 0}
    for case in cases:
        if case["outcome"] in counts:
            counts[case["outcome"]] += 1
    counts["failures"] = counts["crash"] + counts["silent_wrong"] + counts["architecture_guess"]
    return counts


def fuzz_coverage(cases: list[dict]) -> dict:
    seen: dict[str, set[str]] = {}
    for case in cases:
        for axis, value in case["axes"].items():
            seen.setdefault(axis, set()).add(value)
    return {axis: sorted(values) for axis, values in sorted(seen.items())}


def run_fuzz_sample(atlas: Path, spec: dict, work_root: Path) -> dict:
    import numpy as np

    started = time.monotonic()
    sample_id = spec["meta"]["id"]
    sample_dir = work_root / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    spec_path = sample_dir / "spec.json"
    dump_json(spec_path, spec)
    case = {
        "sample_id": sample_id,
        "axes": fuzz_axes(spec),
        "spec_digest": file_digest(spec_path),
    }

    def finish(outcome: str, reason: str | None = None, report_digest: str | None = None) -> dict:
        case.update({
            "outcome": outcome,
            "reason": reason,
            "report_digest": report_digest,
            "duration_ms": max(0, int(round((time.monotonic() - started) * 1000))),
        })
        return case

    try:
        reasons = unsupported_axes(spec)
        if reasons:
            raise Refusal("；".join(reasons))
        artifact_dir = sample_dir / "artifact"
        build_artifact(spec_path, artifact_dir)
        leftover = unsupported_axes(spec)
        if leftover:
            return finish("architecture_guess", "；".join(leftover))
        mismatches = verify_artifact_config(spec, artifact_dir)
        if mismatches:
            return finish("architecture_guess", "；".join(mismatches))

        declared = np.asarray(spec["planted"]["structures"][0]["params"]["matrix"], dtype=np.float64)
        planted = read_safetensors(artifact_dir / "planted.safetensors")
        if "fuzz.buffer" not in planted:
            return finish("silent_wrong", "铸出的工件里没有 fuzz.buffer")
        built = planted["fuzz.buffer"].detach().cpu().numpy().astype(np.float64)
        if built.shape != declared.shape or not np.array_equal(built, declared):
            return finish("silent_wrong", "planted.safetensors 与声明矩阵不一致")

        session = run_capture(
            atlas, artifact_dir, CASES / "causal_head" / "capture.json", sample_dir / "capture"
        )
        norm = session_norm(session, "attn0")
        spectrum = invoke_spectrum(atlas, built, sample_dir, "fuzz")
        if spectrum.get("status") != "ready":
            return finish("silent_wrong", f"weights.spectrum 未就绪：{spectrum.get('status')}")
        measured = float(spectrum["output"]["value"]["singular_values"][0])
        expected_values = singular_values(declared)
        tol, tol_source = tolerance(spec, "spectrum_abs")
        status = recovery_status(measured, expected_values[0], tol)
        truth = {
            "schema": "atlas.planted_truth/1",
            "spec_id": spec["meta"]["id"],
            "spec_digest": case["spec_digest"],
            "generator": GENERATOR,
            "generator_version": GENERATOR_VERSION,
            "rows": [
                {
                    "quantity": "planted_top_singular_value",
                    "location": "fuzz.buffer",
                    "expected_value": expected_values[0],
                    "tolerance": tol,
                    "tolerance_source": tol_source,
                    "derivation": "种植矩阵的 float64 SVD",
                }
            ],
        }
        truth_path = sample_dir / "truth.json"
        dump_json(truth_path, truth)
        rows = [
            {
                "quantity": "layer0_attn_input_norm",
                "location": "layer0.self_attn.o_proj/input",
                "measured": norm,
                "expected": None,
                "tolerance": None,
                "tolerance_source": None,
                "status": "undetermined",
                "truth_ref": None,
                "provenance": f"measurement:{session['id']}#artifacts/attn0",
                "evidence_surface": "worker_capture",
                "session": session["id"],
            },
            {
                "quantity": "planted_top_singular_value",
                "location": "fuzz.buffer",
                "measured": measured,
                "expected": expected_values[0],
                "tolerance": tol,
                "tolerance_source": tol_source,
                "status": status,
                "truth_ref": f"{truth_path}#/rows/0",
                "provenance": "component:weights.spectrum#fuzz.buffer",
                "evidence_surface": "static_tensor",
                "session": session["id"],
            },
        ]
        foundry_case = {
            "case_id": sample_id,
            "mode": "planted",
            "null_of": None,
            "relationship": "planted_structure_recovery",
            "sessions": [session["id"]],
            "rows": rows,
        }
        assessment = invoke_assess(
            atlas, foundry_case, spec, rows, sample_dir, spec_digest=case["spec_digest"]
        )
        if assessment is None:
            return finish("silent_wrong", "没有可判定的回收行")
        foundry_case["assessment"] = assessment
        report = {
            "schema": "atlas.foundry_report/1",
            "generator": GENERATOR,
            "generator_version": GENERATOR_VERSION,
            "spec_digest": case["spec_digest"],
            "truth_digest": file_digest(truth_path),
            "cases": [foundry_case],
            "counts": report_counts([foundry_case]),
            "note": "fuzz 单采样回收报告",
        }
        report_path = sample_dir / "report.json"
        dump_json(report_path, report)
        checked = subprocess.run(
            [str(atlas), "check", str(report_path)], capture_output=True, text=True
        )
        output = (checked.stdout or "") + (checked.stderr or "")
        if checked.returncode != 0 or "[fail]" in output or "运行失败" in output:
            return finish("silent_wrong", "atlas check 拒绝回收报告：" + output.strip()[:600])
        if status != "recovered":
            return finish(
                "silent_wrong",
                f"回收状态 {status}：measured={measured} expected={expected_values[0]} tol={tol}",
            )
        return finish("ok", None, file_digest(report_path))
    except Refusal as refusal:
        return finish("honest_refusal", str(refusal))
    except BaseException:
        return finish("crash", traceback.format_exc(limit=4)[:900])


def cmd_fuzz(args) -> None:
    atlas = Path(args.atlas).resolve()
    if not atlas.exists():
        raise SystemExit(f"atlas 二进制不存在：{atlas}")
    work_root = Path(args.work).resolve()
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    specs = sample_specs(int(args.seed), int(args.samples))
    started = time.monotonic()
    cases = []
    for spec in specs:
        case = run_fuzz_sample(atlas, spec, work_root)
        cases.append(case)
        print(f"{case['sample_id']} {case['outcome']}")
    elapsed_ms = max(1, int(round((time.monotonic() - started) * 1000)))
    report = {
        "schema": "atlas.fuzz_report/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "seed": int(args.seed),
        "cases": cases,
        "counts": fuzz_counts(cases),
        "coverage": fuzz_coverage(cases),
        "measured": {
            "elapsed_ms": elapsed_ms,
            "samples": len(cases),
            "cases_per_hour": round(len(cases) * 3_600_000.0 / elapsed_ms, 6),
        },
        "note": (
            "开放轴采样；moe/ssm/lora/quantization/post-norm/layernorm/gelu/linear 未实现，"
            "诚实拒绝并计入覆盖；每个可铸造样本跑 build→truth→capture→spectrum→assess→check"
        ),
    }
    dump_json(Path(args.report).resolve(), report)
    print(json.dumps(report["counts"], ensure_ascii=False))


def cmd_build(args) -> None:
    for case in CASE_TABLE:
        if case["mode"] == "null":
            continue
        spec_path = CASES / case["spec"]
        spec = build_artifact(spec_path, ARTIFACTS / case["variant"])
        # 先建 base（若声明），再建 task/merged。
        if case.get("base_spec"):
            base_path = CASES / case["base_spec"]
            build_artifact(base_path, ARTIFACTS / case["base_variant"])
        truth = make_truth(case, spec, spec_path, ARTIFACTS)
        dump_json(CASES / case["truth"], truth)
        # 可识别性证书与真值同目录：证书锁规格，维数由结构形状直接算出。
        certificate = make_identifiability(spec, spec_path)
        dump_json((CASES / case["truth"]).with_name("identifiability.json"), certificate)
        print(f"built {case['variant']}")
    # null 对照也要有工件与空真值。
    for case in CASE_TABLE:
        if case["mode"] != "null":
            continue
        spec_path = CASES / case["spec"]
        spec = build_artifact(spec_path, ARTIFACTS / case["variant"])
        dump_json(CASES / case["truth"], base_truth(spec, spec_path))
        print(f"built {case['variant']}")


def cmd_oracle(args) -> None:
    for case in CASE_TABLE:
        if case["mode"] != "planted":
            continue
        if not any(row.get("truth") == "oracle" for row in case["rows"]):
            continue
        truth_path = CASES / case["truth"]
        truth = load_json(truth_path)
        spec_path = CASES / case["spec"]
        spec = load_json(spec_path)
        truth["rows"].extend(oracle_rows(case, spec))
        dump_json(truth_path, truth)
        print(f"oracle {case['case_id']}")


def cmd_recover(args) -> None:
    atlas = Path(args.atlas).resolve()
    if not atlas.exists():
        raise SystemExit(f"atlas 二进制不存在：{atlas}")
    work_root = Path(args.work).resolve()
    case_reports = []
    spec_digests, truth_digests = {}, {}
    for case in CASE_TABLE:
        spec_path = CASES / case["spec"]
        truth_path = CASES / case["truth"]
        spec = load_json(spec_path)
        truth = load_json(truth_path)
        spec_digests[case["case_id"]] = file_digest(spec_path)
        truth_digests[case["case_id"]] = file_digest(truth_path)
        case_reports.append(recover_case(atlas, case, spec, truth, work_root))
        print(f"recovered {case['case_id']}")
    report = {
        "schema": "atlas.foundry_report/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "spec_digest": digest(spec_digests),
        "truth_digest": digest(truth_digests),
        "cases": case_reports,
        "counts": report_counts(case_reports),
        "note": "种植真值回收；null 对照全 undetermined；4x4 谱如实 needs_backend；\n"
        "session_backed_rows 只计真实前向回收的行，static_tensor 行不冒充执行证据",
    }
    dump_json(Path(args.report).resolve(), report)
    print(json.dumps(report["counts"], ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", default=str(DEFAULT_ARTIFACTS))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    sub.add_parser("oracle")
    recover = sub.add_parser("recover")
    recover.add_argument("--atlas", default=str(DEFAULT_ATLAS))
    recover.add_argument("--work", default="/tmp/atlas_foundry")
    recover.add_argument("--report", default=str(CASES / "report.json"))
    fuzz = sub.add_parser("fuzz")
    fuzz.add_argument("--atlas", default=str(DEFAULT_ATLAS))
    fuzz.add_argument("--work", default="/tmp/atlas_foundry_fuzz")
    fuzz.add_argument("--report", default=str(CASES / "fuzz_report.json"))
    fuzz.add_argument("--samples", type=int, default=16)
    fuzz.add_argument("--seed", type=int, default=1109)
    sub.add_parser("all")
    args = parser.parse_args()
    global ARTIFACTS
    ARTIFACTS = Path(args.artifacts).resolve()
    if args.command == "fuzz":
        cmd_fuzz(args)
        return
    if args.command in ("build", "all"):
        cmd_build(args)
    if args.command in ("oracle", "all"):
        cmd_oracle(args)
    if args.command in ("recover", "all"):
        if not hasattr(args, "atlas"):
            args.atlas = str(DEFAULT_ATLAS)
            args.work = "/tmp/atlas_foundry"
            args.report = str(CASES / "report.json")
        cmd_recover(args)


if __name__ == "__main__":
    main()
