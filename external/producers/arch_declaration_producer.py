#!/usr/bin/env python3
"""arch-declaration-producer (P1/E22)：HF config → atlas.arch_declaration/1。

`atlas.arch_declaration/1` 是 attention 组件族（rope/gqa/saturation/linear_state/
lipschitz/alibi_decay 等 8+ op）的输入端口契约——但它此前没有从真实模型 config
的生产者，全部 op 停在 synthetic-only。本脚本补上那条边：

    HF PretrainedConfig（或 GGUF metadata / JSON config 文件）
      → 提取 rope_theta / num_heads / kv_heads / head_dim / hidden_size /
        num_layers / max_position_embeddings / bytes_per_element
      → atlas.arch_declaration/1 JSON
      → attention.* 的 op 可以消费它产出真实架构的预测读数

边界：本脚本只读 config 元数据，不读权重 payload、不执行前向。
输出可直接经 `atlas component invoke attention.rope` 消费。

用法：
  python3 external/producers/arch_declaration_producer.py \
      --config model_config.json [--dtype-bytes 2] [--out arch-decl.json]
  # 或从 transformers AutoConfig 读取：
  python3 external/producers/arch_declaration_producer.py \
      --model /path/to/model [--dtype-bytes 2] --out arch-decl.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def from_config_dict(cfg: Dict[str, Any], dtype_bytes: int) -> Dict[str, Any]:
    """从 config dict 提取 arch_declaration 字段（不猜，缺的留 None）。"""
    def get(*keys: str) -> Any:
        for key in keys:
            if key in cfg and cfg[key] is not None:
                return cfg[key]
        return None

    rope_theta = get("rope_theta", "rotary_emb_base")
    num_heads = get("num_attention_heads", "n_head", "num_heads")
    kv_heads = get("num_key_value_heads", "n_kv_heads", "num_kv_heads")
    hidden = get("hidden_size", "d_model", "n_embd")
    layers = get("num_hidden_layers", "n_layer", "num_layers")
    max_pos = get("max_position_embeddings", "n_positions", "max_seq_len")
    head_dim = get("head_dim")

    # head_dim 缺省从 hidden/heads 推（仅当两者都在且整除）。
    if head_dim is None and num_heads and hidden:
        if hidden % num_heads == 0:
            head_dim = hidden // num_heads

    # rope_dim：缺省 = head_dim（full rotary）。
    rope_dim = get("rotary_dim", "rope_dim")
    if rope_dim is None and head_dim:
        rope_dim = head_dim

    declaration = {
        "schema": "atlas.arch_declaration/1",
        "rope_theta": float(rope_theta) if rope_theta is not None else None,
        "rope_dim": int(rope_dim) if rope_dim is not None else None,
        "max_position_embeddings": int(max_pos) if max_pos is not None else None,
        "num_attention_heads": int(num_heads) if num_heads is not None else None,
        "num_key_value_heads": int(kv_heads) if kv_heads is not None else None,
        "head_dim": int(head_dim) if head_dim is not None else None,
        "hidden_size": int(hidden) if hidden is not None else None,
        "num_hidden_layers": int(layers) if layers is not None else None,
        "bytes_per_element": int(dtype_bytes),
        "yarn": None,
        "linear": None,
        "partial_rotary_factor": None,
        "qk_rope_head_dim": None,
        "saturation": None,
        "entropy": None,
    }
    # G1：混合 RoPE（Spark2_5 风格：每种 attention 类型独立 θ / partial factor）。
    # 检测到 rope_parameters 是 per-type dict 时产出 hybrid_rope——单值字段留空
    # （把混合 RoPE 压成单值会丢信息）。
    rope_params = get("rope_parameters")
    if isinstance(rope_params, dict) and rope_params:
        variants = []
        for layer_type, params in rope_params.items():
            if not isinstance(params, dict):
                continue
            variant_theta = params.get("rope_theta")
            if variant_theta is None:
                continue
            variants.append({
                "layer_type": layer_type,
                "rope_theta": float(variant_theta),
                "rope_dim": int(params.get("rope_dim")) if params.get("rope_dim") is not None else None,
                "partial_rotary_factor": float(params["partial_rotary_factor"]) if params.get("partial_rotary_factor") is not None else None,
            })
        if variants:
            declaration["hybrid_rope"] = variants
            declaration["rope_theta"] = None
            # rope_dim 保留：类型级缺省时回落全局 rope_dim（G1 的 RopeVariant 语义）。
            layer_types_declared = get("layer_types")
            if isinstance(layer_types_declared, list) and layer_types_declared:
                declaration["layer_types"] = list(layer_types_declared)
    return declaration


def from_transformers(model_path: str, dtype_bytes: int) -> Dict[str, Any]:
    """从 transformers AutoConfig 读取（需要 transformers 已安装）。"""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_path)
    return from_config_dict(cfg.to_dict(), dtype_bytes)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=None, help="config JSON 文件路径")
    parser.add_argument("--model", default=None, help="transformers 模型路径")
    parser.add_argument("--dtype-bytes", type=int, default=2,
                        help="每元素字节数（bf16=2, fp16=2, fp32=4）")
    parser.add_argument("--out", required=True, help="输出 JSON 路径")
    args = parser.parse_args(argv)

    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        # GGUF config 可能嵌套在 metadata 里
        if "metadata" in cfg:
            cfg = {**cfg, **cfg.get("metadata", {})}
        declaration = from_config_dict(cfg, args.dtype_bytes)
    elif args.model:
        declaration = from_transformers(args.model, args.dtype_bytes)
    else:
        print("[P1] 需要 --config 或 --model", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(declaration, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print(f"[P1] arch_declaration 已写 {out}："
          f"heads={declaration['num_attention_heads']} "
          f"kv_heads={declaration['num_key_value_heads']} "
          f"head_dim={declaration['head_dim']} "
          f"rope_theta={declaration['rope_theta']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
