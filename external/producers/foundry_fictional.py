#!/usr/bin/env python3
"""虚构模型研究线：穷举构造 · 数学验证 · 共享/协作/涌现探针。

本脚本是 Atlas 核心之外的用户生产者（`external/producers/`），不被 `atlas_runtime`
import。它复用 `model_foundry.py` 的铸造与读数原语，把 Foundry 从「几个手工用例」
推广为「声明式轴空间上的穷举/发现式构造」。

四件事：

1. `enumerate`：读 `axes.json`，穷举全积（含 gqa 的 kv_heads 依赖取值），
   逐条按 `unsupported_axes()` 判 `castable` / `honest_refusal`，写穷举矩阵。
2. `cast`：对可铸造规格逐個铸造 HF 工件（单模型、逐个，遵守本机准入）。
3. `validate`：用**独立于 Atlas 的** numpy/torch 路径导出解析真值（奇异值、范数、
   种植矩阵），与 Atlas 的 `weights.spectrum` 读数对账，写数学验证报告。
4. `probe`：从 catalog 与能力图计算共享性、协作深度与涌现 target，并尽量用虚构
   模型的真值验证涌现组合读数。
5. `recurse`：在 Atlas 上跑递归范式——把真实产物写成 `atlas.recursion_request/1`，
   由 `atlas recursion next` 算出具名缺口、下一轮动作与不动点，再用 `atlas check`
   复算报告；可执行 `cast_spec` / `measure_spec` 并把结果写回下一轮状态。
6. `substitute`：消费孪生证据与调用方提供的锚点对，生成并校验逐量替代证书。

用法：
    python3 external/producers/foundry_fictional.py enumerate \
        --axes ../foundry/axes.json --out ../foundry/indexes/exhaustive_matrix.json
    python3 external/producers/foundry_fictional.py cast --limit 24 \
        --specs-dir ../foundry/specs --artifacts-dir ../foundry/artifacts
    python3 external/producers/foundry_fictional.py validate \
        --specs-dir ../foundry/specs --artifacts-dir ../foundry/artifacts \
        --out ../foundry/reports/math_validation.json
    python3 external/producers/foundry_fictional.py probe --out ../foundry/indexes/emergence.json
    python3 external/producers/foundry_fictional.py substitute --pairs anchors.json \
        --twins ../foundry/reports/axis_twins.json --out ../foundry/reports/substitution.json

依赖：torch / transformers / safetensors / numpy；运行前需要 Atlas 二进制
`target/debug/atlas` 与 DCU 库路径（见 AGENTS.md / env.sh）。
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
FOUNDRY = ROOT.parent / "foundry"
DEFAULT_ATLAS = ROOT / "target" / "debug" / "atlas"
DEFAULT_AXES = FOUNDRY / "axes.json"

# 复用既有 Foundry 的铸造与读数原语（同一生产者目录，不重复实现）。
sys.path.insert(0, str(HERE.parent))
import model_foundry as mf  # noqa: E402

GENERATOR = "foundry_fictional.py"
GENERATOR_VERSION = "1"

# 数学验证选取的张量：覆盖注意力、MLP、嵌入三类权重。
VALIDATE_TENSORS = [
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
    "model.embed_tokens.weight",
]
TOP_K = 5


# ———————————————————— 规格生成 ————————————————————

def iter_axis_combos(axes_doc: dict):
    """穷举轴全积；gqa 的 kv_heads 取 heads 的真约数（依赖取值）。"""
    axes = axes_doc["axes"]
    keys = list(axes.keys())
    for values in itertools.product(*[axes[k] for k in keys]):
        combo = dict(zip(keys, values))
        heads = int(combo["heads"])
        if combo["attention_kind"] == "mha":
            kv_options = [heads]
        else:
            kv_options = [k for k in range(1, heads) if heads % k == 0]
        for kv in kv_options:
            out = dict(combo)
            out["kv_heads"] = kv
            yield out


def spec_id(index: int, combo: dict) -> str:
    return "fictional_{:04d}".format(index)


def make_spec(index: int, combo: dict, axes_doc: dict) -> dict:
    """把一组轴取值编译成 atlas.model_spec/1（数据驱动，无默认「看着像」）。"""
    fixed = axes_doc["fixed"]
    tol = axes_doc["tolerances"]
    d_model = int(combo["d_model"])
    heads = int(combo["heads"])
    kv_heads = int(combo["kv_heads"])
    block = {
        "kind": "dense",
        "d_model": d_model,
        "heads": heads,
        "kv_heads": kv_heads,
        "norm_kind": combo["norm_kind"],
        "norm_placement": combo["norm_placement"],
        "attention_kind": combo["attention_kind"],
        "activation": combo["activation"],
        "mlp_ratio": float(combo["mlp_ratio"]),
    }
    return {
        "schema": "atlas.model_spec/1",
        "meta": {
            "id": spec_id(index, combo),
            "version": "1",
            "seed": int(combo["seed"]),
            "generator_version": f"{GENERATOR}/{GENERATOR_VERSION}",
            "tolerances": dict(tol),
            "description": (
                "穷举构造的虚构 dense Llama 家族模型；layer0 的 V/O 清零（死头），"
                "并种植一个已知谱的 buffer 作为解析真值。"
            ),
            "axes": {k: combo[k] for k in combo},
        },
        "architecture": {
            "blocks": [dict(block) for _ in range(int(combo["layers"]))],
            "vocab_size": int(fixed["vocab_size"]),
            "ctx_len": int(fixed["ctx_len"]),
            "tie_embeddings": bool(combo["tie_embeddings"]),
            "lm_head_bias": False,
        },
        "weights": {
            "rules": [
                {"target": "*norm.weight", "dist": "constant", "params": {"value": 1.0}},
            ],
            "default_dist": "normal",
            "default_params": {"std": 0.02},
        },
        "planted": {
            "structures": [
                {
                    "kind": "dead_attention",
                    "location": "layer0",
                    "params": {"zero": ["v_proj.weight", "o_proj.weight"]},
                },
                {
                    "kind": "planted_buffer",
                    "location": "fictional.buffer",
                    "params": {"matrix": [[5.0, 0.0], [0.0, 2.0]]},
                },
                {
                    "kind": "planted_buffer",
                    "location": "fictional.buffer_large",
                    "params": {"matrix": [[5.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0],
                                           [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]},
                },
            ]
        },
    }


def cmd_enumerate(args) -> None:
    axes_doc = mf.load_json(Path(args.axes))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    castable = 0
    index = 0
    for combo in iter_axis_combos(axes_doc):
        spec = make_spec(index, combo, axes_doc)
        reasons = mf.unsupported_axes(spec)
        verdict = "castable" if not reasons else "honest_refusal"
        if verdict == "castable":
            castable += 1
        rows.append({
            "index": index,
            "spec_id": spec["meta"]["id"],
            "axes": {k: combo[k] for k in combo},
            "verdict": verdict,
            "reasons": reasons,
            "spec_digest": mf.digest(spec),
        })
        index += 1
    doc = {
        "schema": "atlas.foundry_exhaustive_matrix/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "axes_schema": axes_doc.get("schema"),
        "counts": {"total": len(rows), "castable": castable, "honest_refusal": len(rows) - castable},
        "rows": rows,
    }
    mf.dump_json(out_path, doc)
    print(f"enumerate: total={len(rows)} castable={castable} refusal={len(rows) - castable} -> {out_path}")


# ———————————————————— 覆盖阵列（选规格） ————————————————————

def _pair_key(name_a: str, value_a, name_b: str, value_b) -> tuple:
    """轴值对的规范键；用 canonical JSON 编码避免 `True` 与 `"True"` 撞键。"""
    return (
        (name_a, json.dumps(value_a, sort_keys=True)),
        (name_b, json.dumps(value_b, sort_keys=True)),
    )


def _axis_pairs(axes: dict) -> list:
    names = sorted(axes)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append(_pair_key(names[i], axes[names[i]], names[j], axes[names[j]]))
    return pairs


def _pair_text(pair: tuple) -> str:
    (name_a, value_a), (name_b, value_b) = pair
    return f"{name_a}={json.loads(value_a)} × {name_b}={json.loads(value_b)}"


def cmd_select(args) -> None:
    """贪心 2 阶覆盖阵列：选尽量少的可铸造规格覆盖所有实际出现的轴值对。

    这是 `cast --limit` 的反面：前缀枚举只覆盖前几行（轴值高度相关），
    覆盖阵列让十来个规格两两覆盖所有轴值对，检查的杀伤面因此可度量。
    """
    matrix_path = Path(args.matrix) if args.matrix else FOUNDRY / "indexes" / "exhaustive_matrix.json"
    matrix = mf.load_json(matrix_path)
    rows = [row for row in matrix["rows"] if row.get("verdict") == "castable"]
    if not rows:
        raise SystemExit(f"矩阵里没有可铸造行：{matrix_path}")
    required = set()
    for row in rows:
        required.update(_axis_pairs(row["axes"]))
    uncovered = set(required)
    selected = []
    selected_ids = set()
    while uncovered:
        best = None
        for row in rows:
            if row["spec_id"] in selected_ids:
                continue
            pairs = _axis_pairs(row["axes"])
            gain = sum(1 for pair in pairs if pair in uncovered)
            if gain == 0:
                continue
            # 同增益时取矩阵里更靠前的行，保证确定性。
            key = (gain, -int(row["index"]))
            if best is None or key > best[0]:
                best = (key, row, pairs)
        if best is None:
            break
        _, row, pairs = best
        new_pairs = [pair for pair in pairs if pair in uncovered]
        uncovered.difference_update(new_pairs)
        selected_ids.add(row["spec_id"])
        selected.append({
            "spec_id": row["spec_id"],
            "index": row["index"],
            "axes": row["axes"],
            "new_pairs": len(new_pairs),
            "covers": sorted(_pair_text(pair) for pair in new_pairs),
        })
    doc = {
        "schema": "atlas.foundry_coverage_array/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "matrix_digest": mf.file_digest(matrix_path),
        "order": 2,
        "axes": sorted({name for row in rows for name in row["axes"]}),
        "counts": {
            "candidates": len(rows),
            "selected": len(selected),
            "required_pairs": len(required),
            "covered_pairs": len(required) - len(uncovered),
            "uncovered_pairs": len(uncovered),
        },
        "selected": selected,
        "uncovered": sorted(_pair_text(pair) for pair in uncovered),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mf.dump_json(out_path, doc)
    if args.ids_out:
        ids_path = Path(args.ids_out)
        ids_path.parent.mkdir(parents=True, exist_ok=True)
        ids_path.write_text("\n".join(row["spec_id"] for row in selected) + "\n", encoding="utf-8")
    print(
        "select: candidates={candidates} selected={selected} pairs={covered_pairs}/{required_pairs} "
        "uncovered={uncovered_pairs} -> {out}".format(**doc["counts"], out=out_path)
    )


# ———————————————————— Atlas 语言声明（model_graph） ——————————

def build_model_graph(spec: dict, artifact_dir: Path, spec_digest: str) -> dict:
    """把规格编译成 `atlas.model_graph/1`——**用 Atlas 自己的语言**声明模型。

    节点类型只用通用数据流原语（lookup/contract/normalize/softmax/activation/
    element_wise），不含任何模块名；`origin` 只作溯源，不参与结构判定。
    参数与缓冲事实从铸出的工件读取（容器事实），种植 buffer 作为**信息块**登记。
    """
    arch = spec["architecture"]
    blocks = arch["blocks"]
    first = blocks[0]
    d_model = int(first["d_model"])
    heads = int(first["heads"])
    vocab = int(arch["vocab_size"])
    ctx = int(arch["ctx_len"])
    nodes: list[dict] = []

    def named(**axes):
        return [{"axis": key, "length": value} for key, value in axes.items()]

    def add(nid, kind, inputs, attrs=None, origin=None, shape=None):
        node = {"id": nid, "kind": kind, "inputs": inputs}
        if attrs:
            node["attrs"] = attrs
        if origin:
            node["origin"] = origin
        if shape:
            node["shape"] = shape
        nodes.append(node)

    add("n_embed", "lookup", [], {"op": "embedding"}, "embed_tokens",
        named(batch=1, seq=ctx, d_model=d_model))
    prev = "n_embed"
    for index, block in enumerate(blocks):
        p = f"n{index}_"
        norm_attrs = {"op": block["norm_kind"], "placement": block["norm_placement"]}
        add(p + "norm1", "normalize", [prev], norm_attrs, f"layers.{index}.input_layernorm",
            named(batch=1, seq=ctx, d_model=d_model))
        add(p + "q", "contract", [p + "norm1"], {"axis": "d_model"}, f"layers.{index}.self_attn.q_proj")
        add(p + "k", "contract", [p + "norm1"], {"axis": "d_model"}, f"layers.{index}.self_attn.k_proj")
        add(p + "v", "contract", [p + "norm1"], {"axis": "d_model"}, f"layers.{index}.self_attn.v_proj")
        add(p + "attn", "contract", [p + "q", p + "k", p + "v"],
            {"op": "scaled_dot_product_attention", "heads": heads},
            f"layers.{index}.self_attn", named(batch=1, heads=heads, seq=ctx, seq2=ctx))
        add(p + "softmax", "softmax", [p + "attn"], {"axis": "last"}, f"layers.{index}.self_attn.softmax")
        add(p + "ctx", "contract", [p + "softmax", p + "v"], {"axis": "head_dim"},
            f"layers.{index}.self_attn.context")
        add(p + "o_proj", "contract", [p + "ctx"], {"axis": "d_model"}, f"layers.{index}.self_attn.o_proj")
        add(p + "res1", "element_wise", [prev, p + "o_proj"], {"op": "add"}, f"layers.{index}.residual1")
        add(p + "norm2", "normalize", [p + "res1"], norm_attrs,
            f"layers.{index}.post_attention_layernorm", named(batch=1, seq=ctx, d_model=d_model))
        add(p + "gate", "contract", [p + "norm2"], {"axis": "d_model"}, f"layers.{index}.mlp.gate_proj")
        add(p + "up", "contract", [p + "norm2"], {"axis": "d_model"}, f"layers.{index}.mlp.up_proj")
        add(p + "act", "activation", [p + "gate"], {"op": block["activation"]}, f"layers.{index}.mlp.act")
        add(p + "mul", "element_wise", [p + "act", p + "up"], {"op": "mul"}, f"layers.{index}.mlp.gate_mul")
        add(p + "down", "contract", [p + "mul"], {"axis": "mlp"}, f"layers.{index}.mlp.down_proj")
        add(p + "res2", "element_wise", [p + "res1", p + "down"], {"op": "add"}, f"layers.{index}.residual2")
        prev = p + "res2"

    add("n_final_norm", "normalize", [prev],
        {"op": first["norm_kind"], "placement": first["norm_placement"]}, "norm",
        named(batch=1, seq=ctx, d_model=d_model))
    add("n_lm_head", "contract", ["n_final_norm"], {"axis": "d_model"}, "lm_head",
        named(batch=1, seq=ctx, vocab=vocab))

    parameters = []
    for name, tensor in sorted(load_safetensors(artifact_dir / "model.safetensors").items()):
        parameters.append({
            "name": name,
            "shape": [int(x) for x in tensor.shape],
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "requires_grad": bool(tensor.requires_grad),
        })
    buffers = []
    planted_path = artifact_dir / "planted.safetensors"
    if planted_path.exists():
        for name, tensor in sorted(load_safetensors(planted_path).items()):
            buffers.append({"name": name, "shape": [int(x) for x in tensor.shape],
                            "dtype": str(tensor.dtype).replace("torch.", "")})

    return {
        "schema": "atlas.model_graph/1",
        "model_digest": spec_digest,
        "nodes": nodes,
        "axes": [
            {"name": "batch", "length": None},
            {"name": "seq", "length": int(arch["ctx_len"])},
            {"name": "d_model", "length": d_model},
            {"name": "heads", "length": heads},
            {"name": "vocab", "length": vocab},
        ],
        "parameters": parameters,
        "buffers": buffers,
        "missing": [],
    }


def cmd_declare(args) -> None:
    """为已铸造的模型生成 `atlas.model_graph/1` 声明（Atlas 自己的语言）。"""
    specs_dir = Path(args.specs_dir).resolve()
    artifacts_dir = Path(args.artifacts_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for spec_path in sorted(specs_dir.glob("*.json")):
        spec = mf.load_json(spec_path)
        artifact_dir = artifacts_dir / spec["meta"]["id"]
        if not (artifact_dir / "model.safetensors").exists():
            continue
        graph = build_model_graph(spec, artifact_dir, mf.file_digest(spec_path))
        mf.dump_json(out_dir / f"{spec['meta']['id']}.graph.json", graph)
        # 可识别性证书与声明同批导出：测量前先看哪些参数方向本来测不到。
        mf.dump_json(
            out_dir / f"{spec['meta']['id']}.identifiability.json",
            mf.make_identifiability(spec, spec_path),
        )
        written += 1
    print(f"declare: {written} graphs -> {out_dir}")


SHIPPED_PATTERNS = ["feed_forward_like", "attention_like", "norm_like", "attention_decomposed"]


def _invoke(atlas: Path, operation: str, inputs: dict, work_dir: Path, tag: str) -> dict:
    request = {"operation": operation, "inputs": inputs}
    request_path = work_dir / f"{tag}.json"
    mf.dump_json(request_path, request)
    completed = subprocess.run([str(atlas), "component", "invoke", str(request_path)],
                               capture_output=True, text=True)
    payload = completed.stdout.strip()
    if not payload:
        raise SystemExit(f"{operation} 无输出：{completed.stderr}")
    return json.loads(payload)


def cmd_validate_declare(args) -> None:
    """用 **Atlas 自己的语言**验证虚构模型：声明 → 结构模式匹配 → 方程渲染。

    对每个 `atlas.model_graph/1`：
    1. 用 `structure.pattern.match` 跑全部出厂模式，统计**精确命中**数；
    2. 用 `structure.equation.render` 把标注渲染成 `atlas.equation/1`
       （这同时验证了涌现 target `atlas.equation/1`）。

    独立真值来自**声明本身**：图由规格生成，模式的期望命中数由声明的层数/归一化
    数量直接推出，不依赖匹配器的输出。
    """
    atlas = Path(args.atlas) if args.atlas else DEFAULT_ATLAS
    if not atlas.exists():
        raise SystemExit(f"找不到 Atlas 二进制：{atlas}")
    specs_dir = Path(args.specs_dir).resolve()
    graphs_dir = Path(args.graphs_dir).resolve()
    work_root = Path(args.work).resolve() if args.work else FOUNDRY / "reports" / "_work"
    work_root.mkdir(parents=True, exist_ok=True)
    patterns = {name: mf.load_json(ROOT / "patterns" / f"{name}.json") for name in SHIPPED_PATTERNS}

    rows: list[dict] = []
    models = 0
    for graph_path in sorted(graphs_dir.glob("*.graph.json")):
        spec_id = graph_path.name[: -len(".graph.json")]
        spec_path = specs_dir / f"{spec_id}.json"
        if not spec_path.exists():
            continue
        spec = mf.load_json(spec_path)
        graph = mf.load_json(graph_path)
        artifact_dir = Path(args.artifacts_dir).resolve() / spec_id
        spec_digest = mf.file_digest(spec_path)
        models += 1
        work_dir = work_root / spec_id
        work_dir.mkdir(parents=True, exist_ok=True)

        layers = len(spec["architecture"]["blocks"])
        expected = {"feed_forward_like": layers, "attention_like": layers, "norm_like": 2 * layers + 1}
        annotations = {}
        for name, pattern_set in patterns.items():
            result = _invoke(
                atlas, "structure.pattern.match",
                {
                    "graph": {"kind": "inline", "value": {"schema": "atlas.model_graph/1", "value": graph}},
                    "patterns": {"kind": "inline", "value": {"schema": "atlas.pattern_set/1", "value": pattern_set}},
                },
                work_dir, f"match_{name}",
            )
            if result.get("status") != "ready":
                rows.append({
                    "quantity": f"pattern.{name}", "location": spec_id, "measured": None,
                    "reference": expected.get(name), "tolerance": None, "tolerance_source": None,
                    "comparison": "exact",
                    "status": "undetermined", "reason": f"匹配未就绪：{result.get('status')}",
                    "provenance": {"spec_digest": spec_digest, "operation": "structure.pattern.match",
                                   "code_version": os.environ.get("ATLAS_CODE_VERSION", "")},
                })
                continue
            out = result["output"]["value"]
            annotations[name] = out
            exact = [a for a in out.get("annotations", [])
                     if a.get("pattern_id") == name and a.get("confidence", {}).get("kind") == "exact"]
            want = expected.get(name)
            if want is None:
                # 没有声明期望的模式（如 attention_decomposed：本图用融合 attention 节点，
                # 分解模式不适用）——如实记 undetermined，不记 mismatch。
                status = "undetermined"
                reason = "该模式对本声明不适用（融合算子），无期望命中数"
            else:
                status = "recovered" if len(exact) >= want else "mismatch"
                reason = None
            rows.append({
                "quantity": f"pattern.{name}", "location": spec_id, "measured": len(exact),
                "reference": want, "tolerance": 0.0,
                "tolerance_source": f"{spec_id}#/architecture/blocks",
                "comparison": "at_least",
                "status": status, "reason": reason,
                "provenance": {"spec_digest": spec_digest, "operation": "structure.pattern.match",
                               "code_version": os.environ.get("ATLAS_CODE_VERSION", ""),
                               "confidence": "exact"},
            })

        # 方程渲染（涌现 target atlas.equation/1）
        annotation = annotations.get("feed_forward_like") or next(iter(annotations.values()), None)
        if annotation is not None:
            result = _invoke(
                atlas, "structure.equation.render",
                {
                    "graph": {"kind": "inline", "value": {"schema": "atlas.model_graph/1", "value": graph}},
                    "annotation": {"kind": "inline", "value": {"schema": "atlas.role_annotation/1", "value": annotation}},
                },
                work_dir, "render_equation",
            )
            if result.get("status") == "ready":
                eq = result["output"]["value"]
                equations = eq.get("equations", [])
                objects = annotation.get("annotations", [])
                texts = [e.get("text", "") for e in equations]
                # 不变量 1：每个被标注对象恰好渲染一次，且文本以 object_id 开头。
                rendered = [
                    e for e in equations
                    if isinstance(e.get("text"), str)
                    and e["text"].startswith(str(e.get("object_id", "")) + " ")
                ]
                rows.append({
                    "quantity": "equation.objects", "location": spec_id,
                    "measured": len(rendered), "reference": len(objects), "tolerance": 0,
                    "tolerance_source": "atlas.role_annotation/1#/annotations",
                    "comparison": "exact",
                    "status": "recovered" if len(rendered) == len(objects) == len(equations) else "mismatch",
                    "reason": None if len(rendered) == len(objects) == len(equations) else
                              f"objects={len(objects)} equations={len(equations)} 有效渲染={len(rendered)}",
                    "provenance": {"spec_digest": spec_digest, "operation": "structure.equation.render",
                                   "code_version": os.environ.get("ATLAS_CODE_VERSION", "")},
                })
                # 不变量 2：声明用到的算子符号必须全部出现在渲染文本里（spec → 文本）。
                blocks = spec["architecture"]["blocks"]
                declared_ops = [
                    "embedding", "scaled_dot_product_attention", "mul", "add",
                    *sorted({b["norm_kind"] for b in blocks}),
                    *sorted({b["activation"] for b in blocks}),
                ]
                missing_ops = [op for op in declared_ops if not any(op in text for text in texts)]
                rows.append({
                    "quantity": "equation.ops", "location": spec_id,
                    "measured": len(declared_ops) - len(missing_ops), "reference": len(declared_ops),
                    "tolerance": 0, "tolerance_source": f"{spec_id}#/architecture/blocks",
                    "comparison": "exact",
                    "status": "recovered" if not missing_ops else "mismatch",
                    "reason": None if not missing_ops else f"渲染文本缺少声明算子：{missing_ops}",
                    "provenance": {"spec_digest": spec_digest, "operation": "structure.equation.render",
                                   "code_version": os.environ.get("ATLAS_CODE_VERSION", "")},
                })
            else:
                rows.append({
                    "quantity": "equation.rendered", "location": spec_id, "measured": None,
                    "reference": len(annotation.get("annotations", [])), "tolerance": None,
                    "tolerance_source": None,
                    "comparison": "exact",
                    "status": "undetermined", "reason": f"渲染未就绪：{result.get('status')}",
                    "provenance": {"spec_digest": spec_digest, "operation": "structure.equation.render",
                                   "code_version": os.environ.get("ATLAS_CODE_VERSION", "")},
                })
        print(f"declare-validate {spec_id}: {len(rows)} rows so far")

    counts = {"recovered": 0, "mismatch": 0, "undetermined": 0}
    for row in rows:
        if row["status"] in counts:
            counts[row["status"]] += 1
    out = {
        "schema": "atlas.foundry_declare_validation/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "counts": {"models": models, "rows": len(rows), **counts},
        "rows": rows,
    }
    mf.dump_json(Path(args.out), out)
    print(f"validate_declare: models={models} rows={len(rows)} {counts}")


# ———————————————————— 铸造 ————————————————————

def cmd_cast(args) -> None:
    matrix_path = Path(args.matrix) if args.matrix else FOUNDRY / "indexes" / "exhaustive_matrix.json"
    matrix = mf.load_json(matrix_path)
    specs_dir = Path(args.specs_dir).resolve()
    artifacts_dir = Path(args.artifacts_dir).resolve()
    specs_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    castable = [r for r in matrix["rows"] if r["verdict"] == "castable"]
    if args.ids:
        wanted = {line.strip() for line in Path(args.ids).read_text(encoding="utf-8").splitlines()
                  if line.strip()}
        castable = [r for r in castable if r["spec_id"] in wanted]
        missing = wanted - {r["spec_id"] for r in castable}
        if missing:
            raise SystemExit(f"--ids 里这些 id 不在可铸造矩阵：{sorted(missing)[:5]}")
    if args.offset:
        castable = castable[int(args.offset):]
    if args.limit:
        castable = castable[: int(args.limit)]
    axes_doc = mf.load_json(Path(args.axes))
    results = []
    for row in castable:
        combo = row["axes"]
        spec = make_spec(row["index"], combo, axes_doc)
        spec_path = specs_dir / f"{row['spec_id']}.json"
        mf.dump_json(spec_path, spec)
        artifact_dir = artifacts_dir / row["spec_id"]
        try:
            mf.build_artifact(spec_path, artifact_dir)
            mismatches = mf.verify_artifact_config(spec, artifact_dir)
            manifest_path = artifact_dir / "foundry.json"
            artifact_manifest = mf.load_json(manifest_path) if manifest_path.is_file() else {}
            results.append({
                "spec_id": row["spec_id"], "verdict": "cast",
                "config_mismatches": mismatches,
                "artifact_dir": str(artifact_dir.relative_to(FOUNDRY)),
                "artifact_digest": mf.file_digest(artifact_dir / "model.safetensors"),
                "model_generator_version": str(artifact_manifest.get("generator_version") or ""),
                "realized_axes": artifact_manifest.get("realized_axes") or {},
            })
            print(f"cast {row['spec_id']}: ok")
        except mf.Refusal as exc:
            results.append({"spec_id": row["spec_id"], "verdict": "honest_refusal", "reasons": [str(exc)]})
            print(f"cast {row['spec_id']}: refused {exc}")
        except SystemExit as exc:
            results.append({"spec_id": row["spec_id"], "verdict": "failure", "reasons": [str(exc)]})
            print(f"cast {row['spec_id']}: FAILED {exc}")
    out = {
        "schema": "atlas.foundry_cast_report/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "counts": {
            "attempted": len(results),
            "cast": sum(1 for r in results if r["verdict"] == "cast"),
            "honest_refusal": sum(1 for r in results if r["verdict"] == "honest_refusal"),
            "failure": sum(1 for r in results if r["verdict"] == "failure"),
        },
        "results": results,
    }
    mf.dump_json(Path(args.out) if args.out else FOUNDRY / "reports" / "cast_report.json", out)
    print(f"cast: {out['counts']}")


# ———————————————————— 数学验证 ————————————————————

def load_safetensors(path: Path) -> dict:
    from safetensors.torch import load_file
    import torch
    return {k: v for k, v in load_file(str(path)).items()}


def atlas_spectrum(atlas: Path, matrix, work_dir: Path, tag: str) -> dict:
    return mf.invoke_spectrum(atlas, matrix, work_dir, tag)


def _ref_metrics(matrix) -> dict:
    """独立解析真值：奇异值与派生谱度量（numpy，不复用 Atlas）。"""
    import numpy as np

    sv = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    energy = float((sv ** 2).sum())
    smax = float(sv[0]) if len(sv) else 0.0
    total = float(sv.sum())
    p = sv / total if total > 0 else np.zeros_like(sv)
    p = np.maximum(p, 1e-12)
    entropy = float(-(p * np.log(p)).sum())
    return {
        "singular_values": [float(v) for v in sv],
        "frobenius_norm": float(np.sqrt(energy)),
        "spectral_norm": smax,
        "nuclear_norm": total,
        "effective_rank": float(np.exp(entropy)),
        "stable_rank": float(energy / (smax * smax)) if smax > 0 else None,
        "condition_number": float(smax / sv[-1]) if len(sv) and sv[-1] > 0 else None,
    }


def validate_model(atlas: Path, spec: dict, spec_path: Path, artifact_dir: Path, work_root: Path) -> list[dict]:
    """对单个虚构模型做解析真值对账。真值来自 numpy，读数来自 Atlas。

    诚实边界：`weights.spectrum` 只对 1x1/2x2 做精确 SVD；更大矩阵返回
    `needs_component`。本函数把它记为 `needs_backend`（不是失败），并单独验证
    **边界诚实性**——仪器必须声明缺后端，而不是给一个错数。
    """
    import numpy as np

    work_dir = work_root / spec["meta"]["id"]
    work_dir.mkdir(parents=True, exist_ok=True)
    state = load_safetensors(artifact_dir / "model.safetensors")
    spec_digest = mf.file_digest(spec_path)
    rows = []
    tol = float(spec["meta"]["tolerances"]["spectrum_abs"])
    tol_src = f"{spec['meta']['id']}#/meta/tolerances/spectrum_abs"

    def add(quantity, measured, reference, tolerance, tolerance_source, operation, location,
            status=None, kernel=None, comparison="exact"):
        provenance = {
            "spec_digest": spec_digest,
            "generator_version": f"{GENERATOR}/{GENERATOR_VERSION}",
            "code_version": os.environ.get("ATLAS_CODE_VERSION", ""),
            "artifact": str(artifact_dir.relative_to(FOUNDRY)),
            "operation": operation,
        }
        if kernel is not None:
            provenance["kernel"] = kernel
        rows.append({
            "quantity": quantity,
            "location": location,
            "measured": measured,
            "reference": reference,
            "tolerance": tolerance,
            "tolerance_source": tolerance_source,
            "comparison": comparison,
            "status": status if status is not None else mf.recovery_status(measured, reference, tolerance),
            "provenance": provenance,
        })

    def check_matrix(quantity_prefix, matrix, location):
        ref = _ref_metrics(matrix)
        result = atlas_spectrum(atlas, matrix, work_dir, location.replace(".", "_"))
        status = result.get("status")
        if status != "ready":
            issues = result.get("issues", [])
            code = issues[0].get("code") if issues else None
            honest = status == "needs_component" and code == "spectrum_backend_required"
            add(quantity_prefix, None, ref["singular_values"][0], None, None,
                "weights.spectrum", location,
                status="needs_backend" if honest else "mismatch")
            add(f"{quantity_prefix}#boundary_honesty", honest, True, None, None,
                "weights.spectrum", location,
                status="recovered" if honest else "mismatch", comparison="identity")
            return
        out = result["output"]["value"]
        kernel = out.get("kernel", "unknown")
        got_sv = [float(v) for v in out["singular_values"]]
        k = min(TOP_K, len(ref["singular_values"]), len(got_sv))
        for i in range(k):
            add(f"{quantity_prefix}#sigma{i}", got_sv[i], ref["singular_values"][i], tol, tol_src,
                "weights.spectrum", location, kernel=kernel)
        metrics = {m["name"]: m.get("value") for m in out.get("metrics", [])}
        for metric, ref_key in [
            ("frobenius_norm", "frobenius_norm"),
            ("spectral_norm", "spectral_norm"),
            ("nuclear_norm", "nuclear_norm"),
            ("effective_rank", "effective_rank"),
            ("stable_rank", "stable_rank"),
            ("condition_number", "condition_number"),
        ]:
            if metric not in metrics or metrics[metric] is None:
                continue
            ref_val = ref[ref_key]
            if ref_val is None:
                continue
            add(f"{quantity_prefix}#{metric}", float(metrics[metric]), ref_val, tol, tol_src,
                "weights.spectrum", location, kernel=kernel)

    for name in VALIDATE_TENSORS:
        if name not in state:
            add(name, None, None, None, None, "weights.spectrum", name)
            continue
        matrix = state[name].detach().cpu().numpy().astype(np.float64)
        check_matrix(name, matrix, name)

    # 种植 buffer 的谱：真值由种植矩阵直接给出（独立于 Atlas）。
    planted_path = artifact_dir / "planted.safetensors"
    if planted_path.exists():
        for key, tensor in load_safetensors(planted_path).items():
            matrix = tensor.detach().cpu().numpy().astype(np.float64)
            check_matrix(f"planted.{key}", matrix, key)
    return rows


def cmd_validate(args) -> None:
    atlas = Path(args.atlas) if args.atlas else DEFAULT_ATLAS
    if not atlas.exists():
        raise SystemExit(f"找不到 Atlas 二进制：{atlas}")
    specs_dir = Path(args.specs_dir).resolve()
    artifacts_dir = Path(args.artifacts_dir).resolve()
    work_root = Path(args.work).resolve() if args.work else FOUNDRY / "reports" / "_work"
    work_root.mkdir(parents=True, exist_ok=True)
    rows = []
    models = 0
    for spec_path in sorted(specs_dir.glob("*.json")):
        spec = mf.load_json(spec_path)
        artifact_dir = artifacts_dir / spec["meta"]["id"]
        if not (artifact_dir / "model.safetensors").exists():
            continue
        rows.extend(validate_model(atlas, spec, spec_path, artifact_dir, work_root))
        models += 1
        print(f"validate {spec['meta']['id']}: {len(rows)} rows so far")
    counts = {"recovered": 0, "mismatch": 0, "undetermined": 0, "needs_backend": 0}
    for row in rows:
        if row["status"] in counts:
            counts[row["status"]] += 1
    out = {
        "schema": "atlas.foundry_math_validation/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "counts": {"models": models, "rows": len(rows), **counts},
        "rows": rows,
    }
    mf.dump_json(Path(args.out), out)
    print(f"validate: models={models} rows={len(rows)} {counts}")


# ———————————————————— 轴实现检验（单轴孪生指纹） ————————————————————

#: 被检验的声明轴。`attention_kind` 的依赖轴 `kv_heads` 随其一并变化，
#: 因此比较时把 `kv_heads` 视作该轴的一部分，不算第二个差异。
TWIN_AXES = ["norm_kind", "norm_placement", "activation", "attention_kind"]
FINGERPRINT_INPUTS = [1, 2, 3, 4]


def _twin_row(spec: dict) -> dict:
    block = spec["architecture"]["blocks"][0]
    return {
        "d_model": int(block["d_model"]),
        "layers": len(spec["architecture"]["blocks"]),
        "heads": int(block["heads"]),
        "kv_heads": int(block["kv_heads"]),
        "mlp_ratio": float(block["mlp_ratio"]),
        "seed": int(spec["meta"]["seed"]),
        "tie_embeddings": bool(spec["architecture"]["tie_embeddings"]),
        "norm_kind": block["norm_kind"],
        "norm_placement": block["norm_placement"],
        "activation": block["activation"],
        "attention_kind": block["attention_kind"],
    }


def _single_axis_diff(left: dict, right: dict) -> str | None:
    diff = [key for key in left if left[key] != right[key]]
    if set(diff) == {"attention_kind", "kv_heads"}:
        return "attention_kind"
    if len(diff) == 1 and diff[0] in TWIN_AXES:
        return diff[0]
    return None


def _attention_alive(spec: dict) -> bool:
    """是否至少有一层注意力未被 `dead_attention` 置零。

    `dead_attention` 只在 location 指定的层 zero `v_proj` / `o_proj`；单层模型
    的注意力被置零后，`attention_kind` 再不同也不会改变输出——这样的对不是
    该轴的可判别孪生，不能拿来当实现证据。
    """
    dead = {str(structure.get("location", "")) for structure in spec["planted"]["structures"]
            if structure["kind"] == "dead_attention"}
    if "all" in dead:
        return False
    return any(f"layer{index}" not in dead
               for index in range(len(spec["architecture"]["blocks"])))


def _fingerprint(model) -> str:
    """同输入前向的 logits 指纹；量化到 1e-6 以吸收同实现内的 ULP 噪声。"""
    import hashlib

    import numpy as np
    import torch

    with torch.no_grad():
        logits = model(input_ids=torch.tensor([FINGERPRINT_INPUTS], dtype=torch.long)).logits
    array = np.round(logits.to(torch.float64).cpu().numpy(), 6)
    return "sha256:" + hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def cmd_twin(args) -> None:
    """对每个声明轴取单轴孪生，比较经 `foundry:` 适配器前向的指纹。

    两条证据合并：

    1. **控制孪生**（`--controls-dir`）：从同一个基规格派生，只有目标轴不同，
       且去掉 `dead_attention` 种植——否则 layer0 注意力被置零，`attention_kind`
       的差异会被植物结构吃掉（实测发生过，指纹完全相同）。
    2. **校准集孪生**（`--artifacts-dir`）：校准集里真实存在的单轴对；有就收，
       没有不编造。`attention_kind` 在单层校准集里通常没有干净对，由控制孪生覆盖。

    指纹只经 Atlas 的装载路径产生；不直接读 config 字段。
    """
    import copy
    import os

    from atlas_runtime import adapters

    artifacts_dir = Path(args.artifacts_dir).resolve()
    specs_dir = Path(args.specs_dir).resolve()
    controls_root = Path(args.controls_dir).resolve()
    control_specs = controls_root / "specs"
    control_artifacts = controls_root / "artifacts"

    def load_root(root: Path, spec_id: str):
        os.environ["ATLAS_FOUNDRY_DIR"] = str(root / "artifacts")
        return adapters.load(f"foundry:{spec_id}", device="cpu")

    control_specs.mkdir(parents=True, exist_ok=True)
    control_artifacts.mkdir(parents=True, exist_ok=True)
    base = mf.load_json(Path(args.base_spec) if args.base_spec
                        else specs_dir / "fictional_0000.json")
    base_seed = int(base["meta"]["seed"])
    pairs, digests = [], {}

    def record(axis: str, left: str, right: str, left_loaded, right_loaded,
               left_value: str, right_value: str, left_spec_path: Path, right_spec_path: Path) -> None:
        left_fp = _fingerprint(left_loaded.model)
        right_fp = _fingerprint(right_loaded.model)
        digests[left] = mf.file_digest(left_spec_path)
        digests[right] = mf.file_digest(right_spec_path)
        pairs.append({
            "axis": axis,
            "left_spec": left,
            "right_spec": right,
            "left_value": left_value,
            "right_value": right_value,
            "left_fingerprint": left_fp,
            "right_fingerprint": right_fp,
            "realized": left_fp != right_fp,
        })
        print(f"twin {axis}: {left} vs {right} realized={left_fp != right_fp}")

    # 1) 控制孪生：每个轴、每个基 seed、两种取值。
    control_values = {
        "norm_kind": ["rmsnorm", "layernorm"],
        "norm_placement": ["pre", "post"],
        "activation": ["silu", "gelu"],
        "attention_kind": ["mha", "gqa"],
    }
    for seed in range(base_seed, base_seed + args.control_seeds):
        for axis, values in control_values.items():
            built = {}
            for value in values:
                spec = copy.deepcopy(base)
                spec_id = f"control_{axis}_{value}_s{seed}"
                spec["meta"]["id"] = spec_id
                spec["meta"]["seed"] = seed
                block = spec["architecture"]["blocks"][0]
                block[axis] = value
                if axis == "attention_kind":
                    block["kv_heads"] = int(block["heads"]) if value == "mha" else 1
                # 控制工件只保留权重规则与规格轴；植物结构会屏蔽被测轴。
                spec["planted"]["structures"] = []
                spec_path = control_specs / f"{spec_id}.json"
                mf.dump_json(spec_path, spec)
                artifact_dir = control_artifacts / spec_id
                mf.build_artifact(spec_path, artifact_dir)
                mismatches = mf.verify_artifact_config(spec, artifact_dir)
                if mismatches:
                    raise SystemExit(f"控制工件 {spec_id} 不一致：{mismatches}")
                built[value] = (spec_id, spec_path, load_root(controls_root, spec_id))
            left, right = values
            record(axis, built[left][0], built[right][0], built[left][2], built[right][2],
                   left, right, built[left][1], built[right][1])

    # 2) 校准集里真实存在的单轴孪生（不含被植物结构屏蔽的对）。
    ids = sorted(p.name for p in artifacts_dir.iterdir()
                 if (p / "foundry.json").is_file())
    specs = {sid: mf.load_json(specs_dir / f"{sid}.json") for sid in ids}
    rows = {sid: _twin_row(spec) for sid, spec in specs.items()}
    used = 0
    for axis in TWIN_AXES:
        found = 0
        for index, left in enumerate(ids):
            if found >= args.per_axis:
                break
            for right in ids[index + 1:]:
                if _single_axis_diff(rows[left], rows[right]) != axis:
                    continue
                if axis == "attention_kind" and not (
                        _attention_alive(specs[left]) and _attention_alive(specs[right])):
                    continue
                left_loaded = load_root(artifacts_dir.parent, left)
                right_loaded = load_root(artifacts_dir.parent, right)
                record(axis, left, right, left_loaded, right_loaded,
                       str(rows[left][axis]), str(rows[right][axis]),
                       specs_dir / f"{left}.json", specs_dir / f"{right}.json")
                found += 1
                used += 1
                break

    out = {
        "schema": "atlas.foundry_axis_twins/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "spec_digest": mf.digest(digests),
        "axes": TWIN_AXES,
        "input_ids": FINGERPRINT_INPUTS,
        "pairs": pairs,
    }
    mf.dump_json(Path(args.out), out)
    counts = {axis: sum(1 for pair in pairs if pair["axis"] == axis and pair["realized"])
              for axis in TWIN_AXES}
    print(f"twin: pairs={len(pairs)} calibration_pairs={used} realized={counts}")


# ———————————————————— 涌现 target 的真值验证 ————————————————————

def cmd_validate_emergent(args) -> None:
    """用虚构模型的实测谱验证涌现 target `atlas.uncertainty_explanation/1`。

    链：`uncertainty.propagate`（沿推导 DAG 组合不确定度）→ `uncertainty.explain`。
    输入取自虚构模型权重的 Atlas 实测谱（`sigma0` 与 `frobenius_norm`，本身已由
    numpy 独立复核）；独立真值是**解析误差传播**：`sd = sqrt(sd_a² + sd_b²)`、
    `value = a + b`。这不是自证：输入来自真实测量，组合算得独立重算。
    """
    import numpy as np

    atlas = Path(args.atlas) if args.atlas else DEFAULT_ATLAS
    if not atlas.exists():
        raise SystemExit(f"找不到 Atlas 二进制：{atlas}")
    specs_dir = Path(args.specs_dir).resolve()
    artifacts_dir = Path(args.artifacts_dir).resolve()
    work_root = Path(args.work).resolve() if args.work else FOUNDRY / "reports" / "_work"
    work_root.mkdir(parents=True, exist_ok=True)

    # 计划一次，复用给所有模型（同一 target、同一操作面）。
    plan_path = work_root / "emergent_plan.json"
    completed = subprocess.run(
        [str(atlas), "capability", "plan", "--from", "atlas.error_budget_request/1",
         "--to", "atlas.uncertainty_explanation/1", "--prefer", "uncertainty.propagate",
         "--out", str(plan_path)],
        capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise SystemExit(f"涌现链计划失败：{completed.stdout}\n{completed.stderr}")
    plan = mf.load_json(plan_path)
    if not plan.get("complete"):
        raise SystemExit(f"涌现链计划不完整：{plan.get('meta', {}).get('diagnostics')}")

    rows = []
    models = 0
    for spec_path in sorted(specs_dir.glob("*.json")):
        spec = mf.load_json(spec_path)
        artifact_dir = artifacts_dir / spec["meta"]["id"]
        model_path = artifact_dir / "model.safetensors"
        if not model_path.exists():
            continue
        models += 1
        spec_digest = mf.file_digest(spec_path)
        state = load_safetensors(model_path)
        matrix = state[VALIDATE_TENSORS[0]].detach().cpu().numpy().astype(np.float64)
        tag = f"emergent_{spec['meta']['id']}"
        result = atlas_spectrum(atlas, matrix, work_root / tag, tag)
        if result.get("status") != "ready":
            rows.append(_emergent_row(spec, artifact_dir, spec_digest, "undetermined",
                                      reason="谱读数未就绪，无法喂给涌现链"))
            continue
        value = result["output"]["value"]
        a = float(value["singular_values"][0])
        metrics = {m["name"]: m.get("value") for m in value.get("metrics", [])}
        b = metrics.get("frobenius_norm")
        if b is None:
            rows.append(_emergent_row(spec, artifact_dir, spec_digest, "undetermined",
                                      reason="谱未给 frobenius_norm"))
            continue
        b = float(b)
        sd_a = float(spec["meta"]["tolerances"]["spectrum_abs"])
        sd_b = sd_a
        request = {
            "id": f"foundry.{spec['meta']['id']}.spectrum_budget",
            "target": "ub_total",
            "inputs": [
                {"name": "a", "value": a, "unit": "scalar", "components": ["s_a"]},
                {"name": "b", "value": b, "unit": "scalar", "components": ["s_b"]},
            ],
            "derivation": [
                {"id": "ub_total",
                 "formula": "formula ub_total(a: scalar, b: scalar) -> scalar = 1.0 * a + 1.0 * b",
                 "unit": "scalar", "depends": ["a", "b"]},
            ],
            "components": [
                {"name": "s_a", "kind": "numerical", "applies_to": ["a"],
                 "uncertainty": {"kind": "sd", "value": sd_a, "unit": "scalar", "n": 1,
                                 "method": "foundry spectrum tolerance"},
                 "combinable": True, "provenance": {"source": "foundry"}},
                {"name": "s_b", "kind": "numerical", "applies_to": ["b"],
                 "uncertainty": {"kind": "sd", "value": sd_b, "unit": "scalar", "n": 1,
                                 "method": "foundry spectrum tolerance"},
                 "combinable": True, "provenance": {"source": "foundry"}},
            ],
            "correlations": [{"left": "a", "right": "b", "coefficient": 0.0,
                              "basis": "foundry 声明：两个读数独立"}],
            "applicability": f"虚构模型 {spec['meta']['id']} 的谱不确定性",
        }
        inputs_path = work_root / f"{tag}_inputs.json"
        mf.dump_json(inputs_path, {"atlas.error_budget_request/1": request})
        run_path = work_root / f"{tag}_run.json"
        completed = subprocess.run(
            [str(atlas), "capability", "run", "--plan", str(plan_path),
             "--inputs", str(inputs_path), "--out", str(run_path)],
            capture_output=True, text=True,
        )
        if completed.returncode != 0:
            rows.append(_emergent_row(spec, artifact_dir, spec_digest, "undetermined",
                                      reason=f"capability run 失败：{completed.stderr[:200]}"))
            continue
        run = mf.load_json(run_path)
        steps = run.get("steps", {})
        budget_step = next((v for v in steps.values() if v.get("operation") == "uncertainty.propagate"), None)
        explain_step = next((v for v in steps.values() if v.get("operation") == "uncertainty.explain"), None)
        if not budget_step or not explain_step:
            rows.append(_emergent_row(spec, artifact_dir, spec_digest, "undetermined", reason="链缺步骤"))
            continue
        budget = budget_step["output"]["value"]
        explanation = explain_step["output"]["value"]
        ref_value = a + b
        ref_sd = (sd_a * sd_a + sd_b * sd_b) ** 0.5
        got_value = budget.get("value")
        got_sd = (budget.get("distribution") or {}).get("sd")
        tol = float(spec["meta"]["tolerances"]["spectrum_abs"])
        rows.append(_emergent_row(
            spec, artifact_dir, spec_digest,
            "recovered" if (got_value is not None and abs(got_value - ref_value) <= tol) else "mismatch",
            quantity="ub_total.value", measured=got_value, reference=ref_value, tolerance=tol,
            operation="uncertainty.propagate", provenance_extra={"budget_id": budget.get("id")},
        ))
        rows.append(_emergent_row(
            spec, artifact_dir, spec_digest,
            "recovered" if (got_sd is not None and abs(got_sd - ref_sd) <= tol) else "mismatch",
            quantity="ub_total.sd", measured=got_sd, reference=ref_sd, tolerance=tol,
            operation="uncertainty.propagate", provenance_extra={"budget_status": budget.get("status")},
        ))
        rows.append(_emergent_row(
            spec, artifact_dir, spec_digest,
            "recovered" if (explanation.get("budget") == budget.get("id")
                            and explanation.get("status") == budget.get("status")) else "mismatch",
            quantity="explanation.consistency", measured=explanation.get("budget"),
            reference=budget.get("id"), tolerance=0.0,
            operation="uncertainty.explain", comparison="identity",
            provenance_extra={"explanation_status": explanation.get("status")},
        ))
        print(f"emergent(uncertainty) {spec['meta']['id']}: value={got_value} sd={got_sd}")

    targets = [{
        "target": "atlas.uncertainty_explanation/1",
        "chain": ["uncertainty.propagate", "uncertainty.explain"],
        "counts": {"models": models, "rows": len(rows), **_count_rows(rows)},
        "rows": rows,
    }]

    # 第二个涌现 target：能力协商 → 解释（结构真值：契约状态与解释一致性）
    cap_rows = _validate_capability_emergent(atlas, specs_dir, artifacts_dir, work_root)
    targets.append({
        "target": "atlas.capability_explanation/1",
        "chain": ["capability.negotiate", "capability.explain"],
        "counts": {"models": models, "rows": len(cap_rows), **_count_rows(cap_rows)},
        "rows": cap_rows,
    })

    out = {
        "schema": "atlas.foundry_emergent_validation/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "targets": targets,
    }
    mf.dump_json(Path(args.out), out)
    for target in targets:
        print(f"validate_emergent[{target['target']}]: {target['counts']}")


def _count_rows(rows) -> dict:
    counts = {"recovered": 0, "mismatch": 0, "undetermined": 0}
    for row in rows:
        if row["status"] in counts:
            counts[row["status"]] += 1
    return counts


def _validate_capability_emergent(atlas: Path, specs_dir: Path, artifacts_dir: Path, work_root: Path) -> list[dict]:
    """验证涌现 target `atlas.capability_explanation/1`。

    链：`capability.negotiate` → `capability.explain`。对每个虚构模型声明一个
    目标量 `weight_spectrum`（带 `required_surfaces`），并声明对应的 provider 面；
    独立真值是**契约状态**：声明齐备 ⇒ `answerable`，解释必须与契约一致。
    """
    plan_path = work_root / "emergent_capability_plan.json"
    completed = subprocess.run(
        [str(atlas), "capability", "plan", "--from", "atlas.capability_request/1",
         "--to", "atlas.capability_explanation/1", "--out", str(plan_path)],
        capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise SystemExit(f"capability 涌现链计划失败：{completed.stdout}\n{completed.stderr}")
    plan = mf.load_json(plan_path)
    if not plan.get("complete"):
        raise SystemExit(f"capability 涌现链计划不完整：{plan.get('meta', {}).get('diagnostics')}")

    rows: list[dict] = []
    for spec_path in sorted(specs_dir.glob("*.json")):
        spec = mf.load_json(spec_path)
        artifact_dir = artifacts_dir / spec["meta"]["id"]
        if not (artifact_dir / "model.safetensors").exists():
            continue
        spec_digest = mf.file_digest(spec_path)
        request = {
            "id": f"foundry.{spec['meta']['id']}.capability",
            "question": f"虚构模型 {spec['meta']['id']} 的权重谱 top-1 奇异值",
            "targets": [{
                "quantity": "weight_spectrum",
                "object": spec["meta"]["id"],
                "required_surfaces": ["weights"],
                "requires_model_access": False,
            }],
            "surfaces": [{"surface": "weights", "status": "ready",
                          "evidence_grades": ["real_evidence"], "origin": "foundry"}],
            "providers": [{
                "id": "weights", "kind": "component", "available": True,
                "capabilities": [{"quantity": "weight_spectrum", "status": "ready",
                                  "pathways": ["explicit_matrix"],
                                  "evidence_grades": ["real_evidence"]}],
            }],
        }
        inputs_path = work_root / f"emergent_cap_{spec['meta']['id']}_inputs.json"
        mf.dump_json(inputs_path, {"atlas.capability_request/1": request})
        run_path = work_root / f"emergent_cap_{spec['meta']['id']}_run.json"
        completed = subprocess.run(
            [str(atlas), "capability", "run", "--plan", str(plan_path),
             "--inputs", str(inputs_path), "--out", str(run_path)],
            capture_output=True, text=True,
        )
        if completed.returncode != 0:
            rows.append(_emergent_row(spec, artifact_dir, spec_digest, "undetermined",
                                      reason=f"capability run 失败：{completed.stderr[:200]}"))
            continue
        run = mf.load_json(run_path)
        steps = run.get("steps", {})
        contract = next((v for v in steps.values() if v.get("operation") == "capability.negotiate"), None)
        explain = next((v for v in steps.values() if v.get("operation") == "capability.explain"), None)
        if not contract or not explain:
            rows.append(_emergent_row(spec, artifact_dir, spec_digest, "undetermined", reason="链缺步骤"))
            continue
        cv = contract["output"]["value"]
        ev = explain["output"]["value"]
        rows.append(_emergent_row(
            spec, artifact_dir, spec_digest,
            "recovered" if cv.get("status") == "answerable" else "mismatch",
            quantity="contract.status", measured=cv.get("status"), reference="answerable", tolerance=0.0,
            operation="capability.negotiate", comparison="identity",
            provenance_extra={"targets": [t.get("status") for t in cv.get("targets", [])]},
        ))
        rows.append(_emergent_row(
            spec, artifact_dir, spec_digest,
            "recovered" if (ev.get("contract") == cv.get("id")
                            and ev.get("status") == cv.get("status")) else "mismatch",
            quantity="explanation.consistency", measured=ev.get("contract"),
            reference=cv.get("id"), tolerance=0.0,
            operation="capability.explain", comparison="identity",
            provenance_extra={"explanation_status": ev.get("status")},
        ))
        print(f"emergent(capability) {spec['meta']['id']}: {cv.get('status')}")
    return rows


def _emergent_row(spec, artifact_dir, spec_digest, status, quantity="emergent", measured=None,
                  reference=None, tolerance=None, operation="", reason=None,
                  provenance_extra=None, comparison="exact"):
    row = {
        "quantity": quantity,
        "location": spec["meta"]["id"],
        "measured": measured,
        "reference": reference,
        "tolerance": tolerance,
        "tolerance_source": (f"{spec['meta']['id']}#/meta/tolerances/spectrum_abs"
                             if tolerance is not None else None),
        "comparison": comparison,
        "status": status,
        "reason": reason,
        "provenance": {
            "spec_digest": spec_digest,
            "generator_version": f"{GENERATOR}/{GENERATOR_VERSION}",
            "code_version": os.environ.get("ATLAS_CODE_VERSION", ""),
            "artifact": str(artifact_dir.relative_to(FOUNDRY)),
            "operation": operation,
        },
    }
    if provenance_extra:
        row["provenance"].update(provenance_extra)
    return row


# ———————————————————— 共享 / 协作 / 涌现 ————————————————————

def run_atlas(atlas: Path, argv: list[str]) -> dict:
    completed = subprocess.run([str(atlas)] + argv, capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"atlas {' '.join(argv)} 失败：{completed.stdout}\n{completed.stderr}")
    return json.loads(completed.stdout)


def _report_gated(atlas: Path, path: Path) -> bool:
    """报告必须先过 `atlas check` 才能被递归当真值消费。"""
    if not path.exists():
        return False
    result = subprocess.run([str(atlas), "check", str(path)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        print(f"报告未过闸，忽略 {path.name}: {result.stdout.strip()[:200]}")
        return False
    return True


def cmd_probe(args) -> None:
    atlas = Path(args.atlas) if args.atlas else DEFAULT_ATLAS
    if not atlas.exists():
        raise SystemExit(f"找不到 Atlas 二进制：{atlas}")
    audit = run_atlas(atlas, ["capability", "audit", "--json"])
    catalog = run_atlas(atlas, ["component", "catalog", "--json"])

    # 生产/消费表（从 catalog 的操作声明直接推导）。
    def op_output(op) -> str | None:
        out = op.get("output")
        return out.get("schema") if isinstance(out, dict) else out

    def op_inputs(op) -> list[str]:
        return [i.get("schema") for i in op.get("inputs", []) if isinstance(i, dict)]

    producers: dict[str, list[str]] = {}
    consumers: dict[str, list[str]] = {}
    for op in catalog["operations"]:
        out = op_output(op)
        if out:
            producers.setdefault(out, []).append(op["id"])
        for inp in op_inputs(op):
            consumers.setdefault(inp, []).append(op["id"])

    available = set(audit.get("producerless_inputs", []))
    one_hop = set()
    for op in catalog["operations"]:
        out = op_output(op)
        inputs = op_inputs(op)
        if out and inputs and all(i in available for i in inputs):
            one_hop.add(out)

    # —— 协作深度：从可用输入出发的最长链（0 = 外部输入，1 = 单跳，≥2 = 协作）——
    depth = {s: 0 for s in available}
    changed = True
    while changed:
        changed = False
        for op in catalog["operations"]:
            out = op_output(op)
            inputs = op_inputs(op)
            if not out or not inputs or out in depth:
                continue
            if all(i in depth for i in inputs):
                depth[out] = max(depth[i] for i in inputs) + 1
                changed = True

    emergent = sorted(s for s in depth if depth[s] >= 2)
    depth_hist: dict[str, int] = {}
    for d in depth.values():
        depth_hist[str(d)] = depth_hist.get(str(d), 0) + 1

    sharing = []
    for schema, ops in sorted(consumers.items()):
        comps = sorted({op.split(".")[0] for op in ops})
        if len(comps) >= 2:
            sharing.append({"schema": schema, "consumer_components": comps, "consumers": ops})

    # 跨组件边：生产者组件 ≠ 消费者组件。这是语义桥的直接体现——
    # 一座桥把一个 schema 从「零/单组件」变成跨组件流动。
    cross_edges = []
    for schema, ops in sorted(consumers.items()):
        producer_comps = sorted({op.split(".")[0] for op in producers.get(schema, [])})
        consumer_comps = sorted({op.split(".")[0] for op in ops})
        if producer_comps and consumer_comps and set(producer_comps) != set(consumer_comps):
            cross_edges.append({
                "schema": schema,
                "producer_components": producer_comps,
                "consumer_components": consumer_comps,
            })

    # —— 为每个涌现 target 生成见证链（atlas capability plan），并记录缺失的基输入 ——
    witnesses = []
    for target in emergent:
        argv = ["capability", "plan", "--from", ",".join(sorted(available)), "--to", target]
        completed = subprocess.run([str(atlas)] + argv, capture_output=True, text=True)
        try:
            plan = json.loads(completed.stdout)
        except json.JSONDecodeError:
            plan = {"complete": False, "missing": [target], "nodes": [],
                    "error": (completed.stdout + completed.stderr)[:400]}
        witnesses.append({
            "target_schema": target,
            "collaboration_depth": depth[target],
            "complete": bool(plan.get("complete")),
            "nodes": [
                {"id": n.get("id"), "operation": n.get("operation"), "output_schema": n.get("output_schema")}
                for n in plan.get("nodes", [])
            ],
            "missing_base_inputs": plan.get("missing", []),
            "diagnostics": (plan.get("meta") or {}).get("diagnostics", {}),
        })

    out = {
        "schema": "atlas.foundry_emergence/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "audit": {
            "components": audit.get("components"),
            "operations": audit.get("operations"),
            "schemas": audit.get("schemas"),
            "direct_links": audit.get("direct_links"),
            "components_with_cross_links": audit.get("components_with_cross_links"),
        },
        "counts": {
            "available_inputs": len(available),
            "one_hop_reachable": sum(1 for d in depth.values() if d == 1),
            "closure_size": len(depth),
            "collaborative_schemas": len(emergent),
            "shared_schemas": len(sharing),
            "cross_component_edges": len(cross_edges),
            "emergent_targets": len(emergent),
            "complete_witness_chains": sum(1 for w in witnesses if w["complete"]),
        },
        "collaboration_depth_histogram": depth_hist,
        "sharing": sharing,
        "cross_component_edges": cross_edges,
        "emergent_targets": emergent,
        "witnesses": witnesses,
        "validation": [],
    }

    # 用虚构模型的真值验证涌现 target：优先读专门的涌现验证报告；
    # 没有报告的 target 如实 undetermined（不假装）。
    # 报告必须先过 `atlas check`：闸外的报告不进入递归，避免手改计数被当真值。
    emergent_path = FOUNDRY / "reports" / "emergent_validation.json"
    validated_targets: dict[str, str] = {}
    if _report_gated(atlas, emergent_path):
        ev = mf.load_json(emergent_path)
        for entry in ev.get("targets", []):
            counts = entry.get("counts", {})
            if counts.get("recovered", 0) > 0 and counts.get("mismatch", 0) == 0:
                validated_targets[entry.get("target")] = str(emergent_path.relative_to(FOUNDRY))
    # 方程渲染的真值在 declare 验证里（每个标注对象恰好渲染一次 + 声明算子全覆盖）。
    declare_path = FOUNDRY / "reports" / "declare_validation.json"
    if _report_gated(atlas, declare_path):
        dv = mf.load_json(declare_path)
        equation_rows = [r for r in dv.get("rows", []) if str(r.get("quantity", "")).startswith("equation.")]
        if equation_rows and all(r.get("status") == "recovered" for r in equation_rows):
            validated_targets["atlas.equation/1"] = str(declare_path.relative_to(FOUNDRY))
    for target in emergent:
        if target in validated_targets:
            out["validation"].append({
                "target_schema": target,
                "status": "recovered",
                "reason": None,
                "evidence": validated_targets[target],
            })
        else:
            out["validation"].append({
                "target_schema": target,
                "status": "undetermined",
                "reason": "无虚构模型真值映射（不假装）",
            })

    mf.dump_json(Path(args.out), out)
    print(f"probe: {out['counts']}")


# ———————————————————— 发现式构造 ————————————————————

def cmd_discover(args) -> None:
    """从穷举矩阵、数学验证与能力图缺口反推「下一批该构造什么」。

    发现不是合成：每条发现必须指向一个真实产物的具名缺口，并给出可执行的下一步；
    无法执行的如实标 `needs_backend`，不猜。
    """
    matrix_path = FOUNDRY / "indexes" / "exhaustive_matrix.json"
    validation_path = FOUNDRY / "reports" / "math_validation.json"
    emergence_path = FOUNDRY / "indexes" / "emergence.json"
    matrix = mf.load_json(matrix_path) if matrix_path.exists() else {"counts": {}, "rows": []}
    validation = mf.load_json(validation_path) if validation_path.exists() else {"counts": {}, "rows": []}
    emergence = mf.load_json(emergence_path) if emergence_path.exists() else {"counts": {}, "witnesses": [], "sharing": []}

    findings = []

    # 1) 生成器未实现的轴（来自穷举矩阵的诚实拒绝）。
    refusal_reasons: dict[str, int] = {}
    for row in matrix.get("rows", []):
        for reason in row.get("reasons", []):
            key = reason.split(" 未实现")[0].split("=")[-1].strip() if "未实现" in reason else reason
            refusal_reasons[key] = refusal_reasons.get(key, 0) + 1
    if refusal_reasons:
        findings.append({
            "id": "generator_unsupported_axes",
            "kind": "generator_gap",
            "evidence": {
                "honest_refusal_rows": matrix.get("counts", {}).get("honest_refusal", 0),
                "top_reasons": sorted(refusal_reasons.items(), key=lambda kv: -kv[1])[:8],
            },
            "proposal": "在生成器里实现这些轴（layernorm / post-norm / gelu / moe / ssm / lora / quantization），或如实保留拒绝。",
            "verdict": "needs_backend",
        })

    # 2) 大矩阵谱缺 SVD 后端（来自数学验证的 needs_backend 行）。
    nb = [r for r in validation.get("rows", []) if r.get("status") == "needs_backend"]
    if nb:
        findings.append({
            "id": "svd_backend_gap",
            "kind": "backend_gap",
            "evidence": {
                "needs_backend_rows": len(nb),
                "sample_locations": sorted({r.get("location") for r in nb})[:6],
                "instrument_behavior": "weights.spectrum 在短边 >64 或长边 >1024 时返回 needs_component/spectrum_backend_required，不给错数",
            },
            "proposal": "注册或实现一个声明的 SVD 后端并接线到 weights.spectrum；或扩展精确内核到更大矩阵。",
            "verdict": "needs_backend",
        })

    # 3) 涌现 target 缺语义验证。
    unvalidated = [v for v in emergence.get("validation", []) if v.get("status") != "recovered"]
    validated = [v for v in emergence.get("validation", []) if v.get("status") == "recovered"]
    if unvalidated:
        findings.append({
            "id": "emergent_targets_unvalidated",
            "kind": "semantic_gap",
            "evidence": {
                "validated_targets": [v.get("target_schema") for v in validated],
                "unvalidated_targets": [v.get("target_schema") for v in unvalidated],
                "reason": unvalidated[0].get("reason") if unvalidated else None,
            },
            "proposal": "为其余涌现 target 构造其输入请求并用虚构模型真值验证组合读数。",
            "verdict": "needs_backend",
        })

    # 4) 共享稀疏：分别看「多消费者共享」与「跨组件边」（语义桥的直接体现）。
    sharing = emergence.get("sharing", [])
    cross_edges = emergence.get("cross_component_edges", [])
    if len(sharing) <= 5 or len(cross_edges) <= 5:
        findings.append({
            "id": "sparse_semantic_sharing",
            "kind": "connectivity_gap",
            "evidence": {
                "shared_schemas": [s.get("schema") for s in sharing],
                "cross_component_edges": [
                    {"schema": e.get("schema"),
                     "from": e.get("producer_components"),
                     "to": e.get("consumer_components")}
                    for e in cross_edges
                ],
                "note": "多消费者共享仍集中在原语值类型；跨组件边已开始由语义桥补齐",
            },
            "proposal": "继续补有语义依据的桥（下一座候选：order_report → prescribe.fitness、"
                        "behavior_witness → response/contrast），不为数字加假连接。",
            "verdict": "needs_backend",
        })

    out = {
        "schema": "atlas.foundry_discovery/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "counts": {"findings": len(findings)},
        "findings": findings,
    }
    mf.dump_json(Path(args.out), out)
    print(f"discover: {out['counts']}")
    for f in findings:
        print(f"  - {f['id']} [{f['verdict']}]")


# ———————————————————— 递归范式（在 Atlas 上运行） ————————————————————

def _artifact_model_id(row: dict) -> str:
    artifact = (row.get("provenance") or {}).get("artifact") or ""
    return artifact.rsplit("/", 1)[-1]


def _rows_by_model(validation: dict) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in validation.get("rows", []):
        grouped.setdefault(_artifact_model_id(row), []).append(row)
    return grouped


def _validation_status(rows: list[dict]) -> str:
    """cast / measured / validated：证据状态只由逐行对账结果决定。"""
    if not rows:
        return "cast"
    if all(row.get("status") == "recovered" for row in rows):
        return "validated"
    return "measured"


def _evidence_grade(counts: dict) -> str:
    """目标量的证据等级：没有失配、没有悬空、至少一条回收 ⇒ recovered。"""
    if counts.get("recovered", 0) > 0 and counts.get("mismatch", 0) == 0 and counts.get("undetermined", 0) == 0:
        return "recovered"
    return "partial"


def _declared_axes(matrix: dict) -> list[dict]:
    """声明轴 = 穷举矩阵里真正出现过的轴与取值（gqa 的 kv_heads 由候选自身给出）。"""
    rows = matrix.get("rows", [])
    names = sorted({name for row in rows for name in row.get("axes", {})})
    axes = []
    for name in names:
        values = sorted({str(row["axes"][name]) for row in rows if name in row.get("axes", {})})
        axes.append({"name": name, "declared": values, "observed": [], "weight": 1.0})
    return axes


def _capability_closure(atlas: Path, depth: int, max_nodes: int) -> dict | None:
    """把能力闭包原件塞进递归状态：递归的「补组件协作边」动作由它产生。"""
    try:
        audit = run_atlas(atlas, ["capability", "audit", "--json"])
    except SystemExit as exc:
        print(f"closure: 跳过（capability audit 失败：{exc}）")
        return None
    available = audit.get("producerless_inputs", [])
    if not available:
        print("closure: 跳过（没有生产者缺失的输入 schema）")
        return None
    try:
        return run_atlas(atlas, [
            "capability", "closure",
            "--available", ",".join(sorted(available)),
            "--depth", str(depth),
            "--max-nodes", str(max_nodes),
        ])
    except SystemExit as exc:
        print(f"closure: 跳过（{exc}）")
        return None


def build_recursion_state(round_no: int, prior_report: str | None, matrix: dict, specs_dir: Path,
                          artifacts_dir: Path, validation: dict, validation_ref: str,
                          emergent: dict, closure: dict | None, budget: dict, scope: str) -> dict:
    """从真实产物组装 `atlas.recursion_request/1`：不猜、不补、不改状态。"""
    grouped = _rows_by_model(validation)
    population = []
    for spec_path in sorted(specs_dir.glob("*.json")):
        spec = mf.load_json(spec_path)
        model_id = spec["meta"]["id"]
        artifact_dir = artifacts_dir / model_id
        if not (artifact_dir / "model.safetensors").exists():
            continue
        population.append({
            "spec_id": model_id,
            "spec_digest": mf.digest(spec),
            "axes": {name: str(value) for name, value in spec["meta"].get("axes", {}).items()},
            "status": _validation_status(grouped.get(model_id, [])),
        })
    population_ids = {entry["spec_id"] for entry in population}

    candidates = []
    for row in matrix.get("rows", []):
        if row.get("verdict") != "castable" or row["spec_id"] in population_ids:
            continue
        candidates.append({
            "spec_id": row["spec_id"],
            "spec_digest": row["spec_digest"],
            "axes": {name: str(value) for name, value in row.get("axes", {}).items()},
            "status": "planned",
        })

    axes = _declared_axes(matrix)
    observed: dict[str, set[str]] = {}
    for entry in population:
        for name, value in entry["axes"].items():
            observed.setdefault(name, set()).add(value)
    for axis in axes:
        axis["observed"] = sorted(observed.get(axis["name"], set()))

    targets = [{
        "quantity": "weights.spectrum",
        "required_status": "recovered",
        "observed_status": _evidence_grade(validation.get("counts", {})),
        "models": int(validation.get("counts", {}).get("models", 0)),
    }]
    for entry in emergent.get("targets", []):
        counts = entry.get("counts", {})
        models = len({
            (row.get("provenance") or {}).get("artifact")
            for row in entry.get("rows", [])
            if (row.get("provenance") or {}).get("artifact")
        })
        targets.append({
            "quantity": entry.get("target", "emergent"),
            "required_status": "recovered",
            "observed_status": _evidence_grade(counts),
            "models": models,
        })

    return {
        "schema": "atlas.recursion_request/1",
        "id": "foundry.axis_coverage.recursion",
        "round": round_no,
        "prior_report": prior_report,
        "axes": axes,
        "targets": targets,
        "population": population,
        "candidates": candidates,
        "closure": closure,
        "scope": {"kind": scope},
        "budget": budget,
        "meta": {
            "generator": f"{GENERATOR}/{GENERATOR_VERSION}",
            "objective": "在声明轴空间上穷举铸造并验证；不动点 = 轴覆盖 + 目标证据达标 + 能力闭包无前沿 + （穷举时）候选清零",
            "scope": scope,
            "validation_report": validation_ref,
            "fidelity_note": (
                "「接近真实模型」被表达为声明轴（注意力形态 / 归一化 / 激活 / 深度 / 宽度 / 绑定 / 种子）"
                "上的覆盖；轴权重默认 1，调用方可按目标画像覆盖。"
            ),
        },
    }


def _execute_actions(report: dict, matrix_by_id: dict, axes_doc: dict, specs_dir: Path,
                     artifacts_dir: Path, atlas: Path, work_root: Path,
                     max_new: int, max_measure: int) -> tuple[list[str], dict[str, list[dict]]]:
    """执行本轮动作里能在本机安全完成的部分：铸造新规格、测量已铸造规格。"""
    cast_ids: list[str] = []
    measure_ids: list[str] = []
    for action in report.get("actions", []):
        if action["kind"] == "cast_spec":
            cast_ids.append(action["subject"].split(":", 1)[1])
        elif action["kind"] == "measure_spec":
            measure_ids.append(action["subject"].split(":", 1)[1])

    casted: list[str] = []
    for spec_id in cast_ids[:max_new]:
        row = matrix_by_id.get(spec_id)
        if row is None:
            print(f"cast {spec_id}: 跳过（矩阵里没有该规格）")
            continue
        spec = make_spec(row["index"], row["axes"], axes_doc)
        spec_path = specs_dir / f"{spec_id}.json"
        mf.dump_json(spec_path, spec)
        artifact_dir = artifacts_dir / spec_id
        try:
            mf.build_artifact(spec_path, artifact_dir)
            mismatches = mf.verify_artifact_config(spec, artifact_dir)
        except mf.Refusal as exc:
            print(f"cast {spec_id}: refused {exc}")
            continue
        if mismatches:
            raise SystemExit(f"铸造出的工件与声明不一致：{spec_id}: {mismatches[:3]}")
        casted.append(spec_id)
        print(f"cast {spec_id}: ok")

    measured: dict[str, list[dict]] = {}
    for spec_id in measure_ids[:max_measure]:
        spec_path = specs_dir / f"{spec_id}.json"
        artifact_dir = artifacts_dir / spec_id
        if not spec_path.exists() or not (artifact_dir / "model.safetensors").exists():
            continue
        spec = mf.load_json(spec_path)
        measured[spec_id] = validate_model(atlas, spec, spec_path, artifact_dir, work_root)
        print(f"measure {spec_id}: {len(measured[spec_id])} rows")
    return casted, measured


def _merge_validation(validation: dict, new_rows: dict[str, list[dict]]) -> dict:
    grouped = _rows_by_model(validation)
    grouped.update(new_rows)
    rows = [row for model_id in sorted(grouped) for row in grouped[model_id]]
    counts = {"recovered": 0, "mismatch": 0, "undetermined": 0, "needs_backend": 0}
    for row in rows:
        status = row.get("status")
        if status in counts:
            counts[status] += 1
    models = len({_artifact_model_id(row) for row in rows if _artifact_model_id(row)})
    return {
        "schema": "atlas.foundry_math_validation/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "counts": {"models": models, "rows": len(rows), **counts},
        "rows": rows,
    }


def cmd_recurse(args) -> None:
    """在 Atlas 上跑递归范式：状态 → 缺口 → 动作 → 执行 → 下一轮，直到不动点或轮次上限。

    判定不在 Python 里：`atlas recursion next` 生成报告，`atlas check` 复算报告；
    本函数只负责组装状态、执行动作、把执行结果写回下一轮状态。
    """
    atlas = Path(args.atlas) if args.atlas else DEFAULT_ATLAS
    if not atlas.exists():
        raise SystemExit(f"找不到 Atlas 二进制：{atlas}")
    if args.max_new_specs > args.max_actions or args.max_measurements > args.max_actions:
        raise SystemExit("--max-new-specs / --max-measurements 不能超过 --max-actions（预算必须自洽）")
    specs_dir = Path(args.specs_dir).resolve()
    artifacts_dir = Path(args.artifacts_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(args.work).resolve() if args.work else FOUNDRY / "reports" / "_work"
    work_root.mkdir(parents=True, exist_ok=True)

    matrix = mf.load_json(Path(args.matrix) if args.matrix else FOUNDRY / "indexes" / "exhaustive_matrix.json")
    axes_doc = mf.load_json(Path(args.axes))
    validation_path = Path(args.validation) if args.validation else FOUNDRY / "reports" / "math_validation.json"
    validation = (mf.load_json(validation_path) if _report_gated(atlas, validation_path)
                  else {"counts": {}, "rows": []})
    emergent_path = Path(args.emergent) if args.emergent else FOUNDRY / "reports" / "emergent_validation.json"
    emergent = (mf.load_json(emergent_path) if _report_gated(atlas, emergent_path)
                else {"targets": []})
    closure = None if args.no_closure else _capability_closure(atlas, args.closure_depth, args.closure_nodes)

    budget = {
        "max_actions": args.max_actions,
        "max_new_specs": args.max_new_specs,
        "max_measurements": args.max_measurements,
    }
    matrix_by_id = {
        row["spec_id"]: row
        for row in matrix.get("rows", [])
        if row.get("verdict") == "castable"
    }
    prior = None
    chain: list[dict] = []
    for round_no in range(1, args.rounds + 1):
        request = build_recursion_state(
            round_no, prior, matrix, specs_dir, artifacts_dir, validation,
            str(validation_path), emergent, closure, budget, args.scope,
        )
        request_path = out_dir / f"round_{round_no}.request.json"
        report_path = out_dir / f"round_{round_no}.report.json"
        mf.dump_json(request_path, request)
        completed = subprocess.run(
            [str(atlas), "recursion", "next", str(request_path), "--out", str(report_path)],
            capture_output=True, text=True,
        )
        if completed.returncode != 0:
            raise SystemExit(f"atlas recursion next 失败：{completed.stdout}\n{completed.stderr}")
        report = mf.load_json(report_path)
        checked = subprocess.run([str(atlas), "check", str(report_path)], capture_output=True, text=True)
        if checked.returncode != 0:
            raise SystemExit(f"递归报告未通过 atlas check：\n{checked.stdout}\n{checked.stderr}")
        print(
            f"round {round_no}: gaps={len(report['gaps'])} actions={len(report['actions'])} "
            f"converged={report['convergence']['converged']}"
        )
        for action in report["actions"][: args.verbose_actions]:
            print(f"  - {action['kind']:16s} {action['subject']}  gain={action['expected_gain']}")
        chain.append({
            "round": round_no,
            "request": str(request_path),
            "report_ref": str(report_path),
            "request_digest": report["request_digest"],
            "report_digest": report["report_digest"],
            "next_state_digest": report["next_state_digest"],
            "gaps": [gap["kind"] for gap in report["gaps"]],
            "actions": len(report["actions"]),
            "converged": report["convergence"]["converged"],
            # 内嵌完整报告：链规则靠它重算三个摘要与相邻轮次绑定，
            # 而不是相信上面这几个抄写值。
            "report": report,
        })
        prior = report["report_digest"]
        if report["convergence"]["converged"] or not args.execute:
            continue
        casted, measured = _execute_actions(
            report, matrix_by_id, axes_doc, specs_dir, artifacts_dir, atlas, work_root,
            args.execute_new, args.execute_measure,
        )
        if casted or measured:
            validation = _merge_validation(validation, measured)
            validation_path = out_dir / f"round_{round_no + 1}.validation.json"
            mf.dump_json(validation_path, validation)
        if not casted and not measured:
            print(f"round {round_no}: 没有可执行动作，递归在此停住（缺口仍然具名）")
            break

    linked = True
    previous = None
    for entry in chain:
        request = mf.load_json(Path(entry["request"]))
        if previous is not None and request.get("prior_report") != previous:
            linked = False
        previous = entry["report_digest"]
    chain_doc = {
        "schema": "atlas.foundry_recursion_chain/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "counts": {
            "rounds": len(chain),
            "converged": sum(1 for entry in chain if entry["converged"]),
        },
        "chain_linked": linked,
        "rounds": chain,
    }
    mf.dump_json(out_dir / "chain.json", chain_doc)
    print(f"recurse: {chain_doc['counts']} chain_linked={linked} -> {out_dir / 'chain.json'}")


# ———————————————————— 检查杀伤率（P0.6） ————————————————————

def _numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _iter_rows(report: dict):
    if isinstance(report.get("rows"), list):
        yield from report["rows"]
    for target in report.get("targets") or []:
        for row in target.get("rows") or []:
            yield row


def _mutate_exact_row(report: dict, label: str):
    for row in _iter_rows(report):
        if (row.get("status") == "recovered"
                and row.get("comparison", "exact") == "exact"
                and _numeric(row.get("measured")) and _numeric(row.get("reference"))):
            tolerance = float(row.get("tolerance") or 0.0)
            row["measured"] = float(row["reference"]) + 10.0 * tolerance + 1.0
            return f"{label}：把 recovered(exact) 行的 measured 推出容差"
    return None


def _mutate_at_least_row(report: dict, label: str):
    for row in _iter_rows(report):
        if (row.get("status") == "recovered"
                and row.get("comparison") == "at_least"
                and _numeric(row.get("measured")) and _numeric(row.get("reference"))):
            row["measured"] = float(row["reference"]) - 1.0
            return f"{label}：把 recovered(at_least) 行的 measured 降到 reference 以下"
    return None


def _mutate_identity_row(report: dict, label: str):
    for row in _iter_rows(report):
        if row.get("status") == "recovered" and row.get("comparison") == "identity":
            measured = row.get("measured")
            row["measured"] = (not measured) if isinstance(measured, bool) else f"{measured}#kill"
            return f"{label}：把 recovered(identity) 行的 measured 改成不相等"
    return None


def _mutate_counts(report: dict, label: str):
    counts = report.get("counts")
    if not isinstance(counts, dict) or not isinstance(counts.get("recovered"), int):
        return None
    counts["recovered"] += 1
    return f"{label}：把 counts.recovered 加 1（行统计不再配平）"


def _mutate_undetermined_reason(report: dict, label: str):
    for row in _iter_rows(report):
        if row.get("status") == "undetermined":
            row["reason"] = None
            return f"{label}：删掉 undetermined 行的 reason"
    return None


def _mutate_cast_mismatch(report: dict, label: str):
    for result in report.get("results") or []:
        if result.get("verdict") == "cast":
            result.setdefault("config_mismatches", []).append("kill: 声明的轴与 config 不一致")
            return f"{label}：给 cast 结果注入一条 config 不一致"
    return None


def _mutate_twin_realized(report: dict, label: str):
    for pair in report.get("pairs") or []:
        pair["realized"] = not bool(pair.get("realized"))
        return f"{label}：翻转一对孪生的 realized（指纹未变）"
    return None


def _mutate_chain_digest(report: dict, label: str):
    rounds = report.get("rounds") or []
    if not rounds:
        return None
    rounds[0]["report_digest"] = "sha256:" + "0" * 64
    return f"{label}：篡改链里第 1 轮的 report_digest"


KILL_CHECKS = [
    ("math", _mutate_exact_row),
    ("math", _mutate_counts),
    ("declare", _mutate_exact_row),
    ("declare", _mutate_at_least_row),
    ("declare", _mutate_undetermined_reason),
    ("emergent", _mutate_exact_row),
    ("emergent", _mutate_identity_row),
    ("cast", _mutate_cast_mismatch),
    ("twins", _mutate_twin_realized),
    ("chain", _mutate_chain_digest),
]


def cmd_killrate(args) -> None:
    """对每类报告注入一条错误公式读数，确认 `atlas check` 能杀；杀不掉的记 vacuous。

    这不是「再跑一遍正例」：每个变体只改一处（一条读数 / 一个计数 / 一个摘要），
    对应规则必须报 mismatch 或违例。全放行说明该检查在当前夹具上是空转的。
    """
    atlas = Path(args.atlas) if args.atlas else DEFAULT_ATLAS
    if not atlas.exists():
        raise SystemExit(f"找不到 Atlas 二进制：{atlas}")
    reports = {
        "math": Path(args.math),
        "declare": Path(args.declare),
        "emergent": Path(args.emergent),
        "cast": Path(args.cast),
        "twins": Path(args.twins),
        "chain": Path(args.chain),
    }
    work = Path(args.work) if args.work else FOUNDRY / "reports" / "killrate_work"
    work.mkdir(parents=True, exist_ok=True)
    results = []
    for family, mutate in KILL_CHECKS:
        path = reports[family]
        check_id = f"{family}.{mutate.__name__.removeprefix('_mutate_')}"
        if not path.exists():
            results.append({"check": check_id, "family": family, "verdict": "skipped",
                            "detail": f"缺少报告 {path}"})
            continue
        report = mf.load_json(path)
        description = mutate(report, family)
        if description is None:
            results.append({"check": check_id, "family": family, "verdict": "skipped",
                            "detail": "报告里没有适配这种变体的行（夹具缺失，不能算通过）"})
            continue
        mutant = work / f"{check_id.replace('.', '_')}.json"
        mf.dump_json(mutant, report)
        completed = subprocess.run([str(atlas), "check", str(mutant)],
                                   capture_output=True, text=True)
        killed = completed.returncode != 0
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip().startswith("[fail]")]
        detail = lines[0] if lines else description
        results.append({
            "check": check_id,
            "family": family,
            "verdict": "killed" if killed else "vacuous",
            "mutation": description,
            "evidence": detail[:300],
        })
        mutant.unlink(missing_ok=True)
    doc = {
        "schema": "atlas.foundry_killrate/1",
        "generator": GENERATOR,
        "generator_version": GENERATOR_VERSION,
        "reports": {family: str(path.relative_to(FOUNDRY)) if path.is_relative_to(FOUNDRY) else str(path)
                    for family, path in reports.items()},
        "counts": {
            "checks": len(results),
            "killed": sum(1 for item in results if item["verdict"] == "killed"),
            "vacuous": sum(1 for item in results if item["verdict"] == "vacuous"),
            "skipped": sum(1 for item in results if item["verdict"] == "skipped"),
        },
        "checks": results,
        "vacuous": [item["check"] for item in results if item["verdict"] == "vacuous"],
    }
    mf.dump_json(Path(args.out), doc)
    print("killrate: {checks} checks, {killed} killed, {vacuous} vacuous, {skipped} skipped -> {out}"
          .format(**doc["counts"], out=args.out))
    for item in results:
        if item["verdict"] != "killed":
            print(f"  {item['verdict']}: {item['check']} - {item['detail']}")
    if doc["vacuous"]:
        raise SystemExit(1)


def cmd_substitute(args) -> None:
    """逐量替代证书：消费 twin 的轴孪生证据 + 调用方给的预报/实测对，
    经 `foundry.substitute` 重算判定。四条判据缺哪条记哪条，不外推。

    判据来源（全部是已有产物，不新造测量）：
      1. 独立真值：--pairs 的每行给 truth_ref + tolerance_source；
      2. 单轴孪生：--twins 是 `twin` 命令的 atlas.foundry_axis_twins/1 产物，
         按量声明的 axis 取 realized（多对时全部 realized 才算 Pass）；
      3. 真实锚点留出对账：--pairs 逐量给 {quantity, location, axis,
         anchor_measured, anchor_expected, anchor_tolerance, domain,
         in_domain, truth_ref, tolerance_source, provenance}；
      4. 适用域：pairs 里的 domain 显式声明。
    """
    atlas = Path(args.atlas) if args.atlas else DEFAULT_ATLAS
    if not atlas.exists():
        raise SystemExit(f"找不到 Atlas 二进制：{atlas}")
    twins = mf.load_json(Path(args.twins)) if args.twins else {"pairs": []}
    realized_by_axis: dict[str, list[bool]] = {}
    for pair in twins.get("pairs", []):
        realized_by_axis.setdefault(pair["axis"], []).append(bool(pair["realized"]))
    pairs = mf.load_json(Path(args.pairs))
    rows = []
    for item in pairs["rows"]:
        axis = item.get("axis")
        flags = realized_by_axis.get(axis, []) if axis else []
        rows.append({
            "quantity": item["quantity"],
            "location": item["location"],
            "truth_ref": item.get("truth_ref"),
            "tolerance_source": item.get("tolerance_source"),
            "axis": axis,
            "axis_realized": all(flags) if flags else None,
            "anchor_measured": item.get("anchor_measured"),
            "anchor_expected": item.get("anchor_expected"),
            "anchor_tolerance": item.get("anchor_tolerance"),
            "domain": item.get("domain"),
            "in_domain": bool(item.get("in_domain")),
            "verdict": "undetermined",
            "provenance": item.get("provenance", f"pairs:{args.pairs}"),
        })
    request = {"generator": GENERATOR, "generator_version": GENERATOR_VERSION,
               "spec_digest": pairs["spec_digest"], "anchor_digest": pairs["anchor_digest"],
               "rows": rows}
    work = Path(args.work) if args.work else Path(args.out).parent
    work.mkdir(parents=True, exist_ok=True)
    result = _invoke(atlas, "foundry.substitute",
                     {"request": {"kind": "inline",
                                  "value": {"schema": "atlas.substitution_request/1", "value": request}}},
                     work, "substitute-request")
    if result.get("status") != "ready":
        raise SystemExit(f"foundry.substitute 未就绪：{json.dumps(result.get('issues'), ensure_ascii=False)}")
    certificate = result["output"]["value"]
    mf.dump_json(Path(args.out), certificate)
    checked = subprocess.run([str(atlas), "check", str(args.out)], capture_output=True, text=True)
    if checked.returncode != 0:
        raise SystemExit(f"替代证书未过 atlas check：{checked.stdout[:300]}")
    counts = certificate["counts"]
    print("substitute: rows={rows} recovered={recovered} refuted={refuted} undetermined={undetermined} -> {out}"
          .format(**counts, out=args.out))


# ———————————————————— CLI ————————————————————

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("enumerate", help="穷举轴空间并分类可铸造/诚实拒绝")
    p.add_argument("--axes", default=str(DEFAULT_AXES))
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_enumerate)

    p = sub.add_parser("select", help="2 阶覆盖阵列：用尽量少的规格覆盖所有轴值对")
    p.add_argument("--matrix", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--ids-out", default=None, help="把选中的 spec_id 写成每行一个，供 cast --ids 使用")
    p.set_defaults(func=cmd_select)

    p = sub.add_parser("cast", help="对可铸造规格逐个铸造 HF 工件")
    p.add_argument("--axes", default=str(DEFAULT_AXES))
    p.add_argument("--matrix", default=None)
    p.add_argument("--specs-dir", required=True)
    p.add_argument("--artifacts-dir", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--ids", default=None, help="只铸造文件里列出的 spec_id（每行一个）")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_cast)

    p = sub.add_parser("declare", help="生成 atlas.model_graph/1（Atlas 自己的语言）")
    p.add_argument("--specs-dir", required=True)
    p.add_argument("--artifacts-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.set_defaults(func=cmd_declare)

    p = sub.add_parser("validate", help="用解析真值验证 Atlas 数学读数")
    p.add_argument("--atlas", default=None)
    p.add_argument("--specs-dir", required=True)
    p.add_argument("--artifacts-dir", required=True)
    p.add_argument("--work", default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("validate-declare", help="用 Atlas 语言验证：模式匹配 + 方程渲染")
    p.add_argument("--atlas", default=None)
    p.add_argument("--specs-dir", required=True)
    p.add_argument("--artifacts-dir", required=True)
    p.add_argument("--graphs-dir", required=True)
    p.add_argument("--work", default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_validate_declare)

    p = sub.add_parser("validate-emergent", help="用虚构模型实测谱验证涌现 target")
    p.add_argument("--atlas", default=None)
    p.add_argument("--specs-dir", required=True)
    p.add_argument("--artifacts-dir", required=True)
    p.add_argument("--work", default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_validate_emergent)

    p = sub.add_parser("twin", help="单轴孪生指纹：检验声明轴是否真的进入计算图")
    p.add_argument("--specs-dir", required=True)
    p.add_argument("--artifacts-dir", required=True)
    p.add_argument("--controls-dir", default=str(FOUNDRY / "controls"))
    p.add_argument("--base-spec", default=None)
    p.add_argument("--control-seeds", type=int, default=2)
    p.add_argument("--per-axis", type=int, default=2)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_twin)

    p = sub.add_parser("probe", help="共享/协作/涌现探针")
    p.add_argument("--atlas", default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("discover", help="从缺口反推下一批构造（发现式）")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_discover)

    p = sub.add_parser("recurse", help="在 Atlas 上跑递归范式：状态→缺口→动作→不动点")
    p.add_argument("--atlas", default=None)
    p.add_argument("--axes", default=str(DEFAULT_AXES))
    p.add_argument("--matrix", default=None)
    p.add_argument("--specs-dir", required=True)
    p.add_argument("--artifacts-dir", required=True)
    p.add_argument("--validation", default=None)
    p.add_argument("--emergent", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--work", default=None)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--scope", choices=["exhaustive", "axis_coverage"], default="exhaustive",
                   help="不动点范围：exhaustive 要求候选清零；axis_coverage 只看轴覆盖（结构切片）")
    p.add_argument("--max-actions", type=int, default=32)
    p.add_argument("--max-new-specs", type=int, default=8)
    p.add_argument("--max-measurements", type=int, default=8)
    p.add_argument("--execute", action="store_true", help="执行 cast_spec / measure_spec 动作")
    p.add_argument("--execute-new", type=int, default=8)
    p.add_argument("--execute-measure", type=int, default=8)
    p.add_argument("--no-closure", action="store_true")
    p.add_argument("--closure-depth", type=int, default=8)
    p.add_argument("--closure-nodes", type=int, default=4096)
    p.add_argument("--verbose-actions", type=int, default=8)
    p.set_defaults(func=cmd_recurse)

    p = sub.add_parser("killrate", help="注入错误读数，测每类报告的检查杀伤率")
    p.add_argument("--atlas", default=None)
    p.add_argument("--math", default=str(FOUNDRY / "reports" / "math_validation.json"))
    p.add_argument("--declare", default=str(FOUNDRY / "reports" / "declare_validation.json"))
    p.add_argument("--emergent", default=str(FOUNDRY / "reports" / "emergent_validation.json"))
    p.add_argument("--cast", default=str(FOUNDRY / "reports" / "cast_report.json"))
    p.add_argument("--twins", default=str(FOUNDRY / "reports" / "axis_twins.json"))
    p.add_argument("--chain", default=str(FOUNDRY / "reports" / "recursion" / "chain.json"))
    p.add_argument("--work", default=None)
    p.add_argument("--out", default=str(FOUNDRY / "reports" / "killrate.json"))
    p.set_defaults(func=cmd_killrate)

    p = sub.add_parser("substitute", help="生成并校验逐量替代证书")
    p.add_argument("--atlas", default=None)
    p.add_argument("--twins", default=None, help="twin 命令产生的 atlas.foundry_axis_twins/1")
    p.add_argument("--pairs", required=True, help="逐量锚点对与适用域声明")
    p.add_argument("--work", default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_substitute)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
