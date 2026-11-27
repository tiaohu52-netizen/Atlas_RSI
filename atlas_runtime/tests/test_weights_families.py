#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""atlas_runtime 家族扩展层自检（零 GPU，CPU，秒级）

四个验收点：
  F1 Rust weights.structure operation 接管结构识别
  F2 4 个结构差异大的 GGUF 夹具，**同一份** weights.resolve_structure 全部声明成功
     （unmapped=0、n_params 与写入量自洽、层类型分布能区分混合结构）
  F3 真实 GGUF（Ternary-Bonsai-2-27B-PTQ1_0.gguf）**只读索引**即可完整声明
  F4 纪律：resolve_structure 只经 Rust operation，不留 Python 名称分类副本
"""
import inspect
import json
import os
import re
import sys

import pytest

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PKG_PARENT)

from atlas_runtime import paths, weights
from atlas_runtime.weights_families import (FIXTURE_DIR, FIXTURE_SPECS, build_fixture,
                                            declare_weights)
from atlas_runtime.contract.generated import artifact_id

FIXTURE_ORDER = ["dense_llama", "moe_mixtral", "mixed_qwen35", "gpt2_style"]

FAILED = []


def chk(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILED.append(name)


def layer_role_vocab(decl):
    """层类型分布里出现的角色集合（只取层内角色，不含 embed/lm_head 等根级块）。"""
    vocab = set()
    for k in (decl.get("capabilities", {}).get("layer_kinds") or {}):
        vocab.update(k.split("+"))
    return vocab


def kind_count(decl, needle):
    """层类型分布里含某个角色的层数。"""
    return sum(v for k, v in (decl.get("capabilities", {}).get("layer_kinds") or {}).items()
               if needle in k.split("+"))


def test_resolve_structure_routes_index_through_rust(monkeypatch):
    src = weights.WeightSource(
        origin="synthetic://weights-index",
        meta={"general.architecture": "probe"},
        tensors={"blk.0.attn_q.weight": (0, [2, 3], 0)},
        kind="gguf",
    )
    expected = {"schema": weights.SCHEMA_IDS["weight_structure"], "layers": []}

    class Process:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(args, **kwargs):
        with open(args[3], encoding="utf-8") as handle:
            request = json.load(handle)
        payload = request["inputs"]["index"]["value"]
        assert request["operation"] == "weights.structure"
        assert payload["schema"] == weights.SCHEMA_IDS["weight_index"]
        assert payload["value"]["tensors"] == {"blk.0.attn_q.weight": [2, 3]}
        with open(args[5], "w", encoding="utf-8") as handle:
            json.dump({"status": "ready", "output": {
                "schema": weights.SCHEMA_IDS["weight_structure"], "value": expected,
            }}, handle)
        return Process()

    monkeypatch.setattr("subprocess.run", fake_run)
    assert weights.resolve_structure(src) == expected


def test_resolve_structure_surfaces_missing_operation(monkeypatch):
    from atlas_runtime.ir_eval import IrEvalError

    class Process:
        returncode = 1
        stdout = ""
        stderr = "needs_backend"

    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: Process())
    with pytest.raises(IrEvalError, match="needs_backend"):
        weights.resolve_structure(weights.WeightSource(origin="synthetic://missing", kind="gguf"))


def main():
    print("=" * 90)
    print("F1 Rust weights.structure operation 接线")
    print("=" * 90)
    chk("weight_index / weight_structure 来自生成契约",
        weights.SCHEMA_IDS["weight_index"] == "atlas.weight_index/1"
        and weights.SCHEMA_IDS["weight_structure"] == "atlas.weight_structure/1")
    chk("resolve_structure 委托唯一 Rust operation",
        "return structure_via_cli(src)" in inspect.getsource(weights.resolve_structure))
    chk("结构识别不再由 Python 名称匹配执行",
        "return structure_via_cli(src)" in inspect.getsource(weights.resolve_structure)
        and "subprocess.run" in inspect.getsource(weights.structure_via_cli))

    print()
    print("=" * 90)
    print("F2 4 个结构差异大的 GGUF 夹具：同一份 resolve_structure 全部声明成功")
    print("=" * 90)
    decls = {}
    for name in FIXTURE_ORDER:
        spec = FIXTURE_SPECS[name]
        info = build_fixture(name)          # 已有则复用（夹具是随仓库走的产物）
        path = info["path"]
        size_mb = info["bytes"] / (1024 * 1024)
        decl = declare_weights(path)
        decls[name] = (decl, info, spec)
        chk("[%s] 夹具 ≤ 8 MB" % name, size_mb <= 8.0, "%.2f MB" % size_mb)
        chk("[%s] unmapped = 0" % name, decl["structure"]["n_unmapped"] == 0,
            str(decl["structure"]["unmapped"][:4]))
        chk("[%s] n_params 与写入量自洽" % name,
            decl["n_params"] == info["n_params"],
            "%d vs %d" % (decl["n_params"], info["n_params"]))
        chk("[%s] 声明形状正确（schema/roles/capabilities）" % name,
            decl.get("schema") == artifact_id("model_manifest", 1) and bool(decl.get("roles"))
            and bool(decl.get("capabilities")), str(sorted(decl)))
        chk("[%s] 层数 = %d" % (name, spec["n_layers"]), decl["n_layers"] == spec["n_layers"],
            str(decl["n_layers"]))

    # ---- dense_llama：12 层稠密，层角色只有 attention/mlp/norm ----
    decl = decls["dense_llama"][0]
    vocab = layer_role_vocab(decl)
    chk("[dense_llama] 层角色只有 attention/mlp/norm",
        vocab == {"attention-like", "mlp-like", "norm-like"}, str(sorted(vocab)))
    chk("[dense_llama] 宽度/头数来自 metadata",
        decl["capabilities"]["width"] == FIXTURE_SPECS["dense_llama"]["width"]
        and decl["capabilities"]["heads"] == FIXTURE_SPECS["dense_llama"]["n_heads"],
        str(decl["capabilities"]))
    chk("[dense_llama] 不是 MoE", not decl["capabilities"]["is_moe"])

    # ---- moe_mixtral：is_moe / n_experts=4 / 层类型分布出现 moe-expert ----
    decl = decls["moe_mixtral"][0]
    chk("[moe_mixtral] is_moe = True", decl["capabilities"]["is_moe"] is True)
    chk("[moe_mixtral] n_experts = 4", decl["capabilities"]["n_experts"] == 4,
        str(decl["capabilities"]["n_experts"]))
    chk("[moe_mixtral] 层类型分布里出现 moe-expert",
        kind_count(decl, "moe-expert") == 4, str(decl["capabilities"]["layer_kinds"]))
    chk("[moe_mixtral] 层类型分布里出现 moe-router",
        kind_count(decl, "moe-router") == 4, str(decl["capabilities"]["layer_kinds"]))
    chk("[moe_mixtral] 稠密层与 MoE 层两种结构都被区分",
        len(decl["capabilities"]["layer_kinds"]) == 2, str(decl["capabilities"]["layer_kinds"]))

    # ---- mixed_qwen35：16 层 = 8 attn + 8 ssm ----
    decl = decls["mixed_qwen35"][0]
    chk("[mixed_qwen35] attn 层 8 层", kind_count(decl, "attention-like") == 8,
        str(decl["capabilities"]["layer_kinds"]))
    chk("[mixed_qwen35] ssm 层 8 层", kind_count(decl, "ssm-like") == 8,
        str(decl["capabilities"]["layer_kinds"]))
    chk("[mixed_qwen35] 混合结构被 layer_kinds 区分开（2 类）",
        len(decl["capabilities"]["layer_kinds"]) == 2, str(decl["capabilities"]["layer_kinds"]))

    # ---- gpt2_style：Conv1D 命名，宽度从张量形状推出 ----
    decl, info, spec = decls["gpt2_style"]
    meta, tindex, _ = weights.read_gguf_index(info["path"])
    width_keys = [k for k in meta if k.endswith("embedding_length") or k.endswith("hidden_size")]
    chk("[gpt2_style] metadata 里没有宽度键（逼出形状推导路径）", not width_keys, str(width_keys))
    shape_width = 0
    for _name, (kind, dims, _off) in tindex.items():
        if len(dims) >= 2:
            shape_width = max(shape_width, int(dims[-2]))
    chk("[gpt2_style] 宽度由张量形状推出且等于模型宽度",
        decl["capabilities"]["width"] == shape_width == spec["width"],
        "decl=%s shape=%s spec=%s" % (decl["capabilities"]["width"], shape_width, spec["width"]))
    chk("[gpt2_style] 层角色正确（attention/mlp/norm）",
        layer_role_vocab(decl) == {"attention-like", "mlp-like", "norm-like"},
        str(sorted(layer_role_vocab(decl))))
    chk("[gpt2_style] 根级块是 embed + norm（gpt2 输出嵌入与输入共享）",
        set(decl["roles"]) == {"attention-like", "mlp-like", "norm-like", "embed-like"},
        str(sorted(decl["roles"])))

    # ---- 4 个夹具的层类型分布彼此可分（混合结构没被抹平）----
    sig = {n: tuple(sorted((d["capabilities"]["layer_kinds"] or {}).items())) for n, (d, _i, _s) in decls.items()}
    chk("4 个夹具的层类型分布互不相同（至少 moe/混合 与稠密可分）",
        len(set(sig.values())) == len(FIXTURE_ORDER), str(sig))

    # ---- 写入器是确定性的：现写一份应与仓库里的夹具逐字节一致 ----
    import hashlib
    import tempfile
    tmp_dir = tempfile.mkdtemp(prefix="atlas_fixture_")
    for name in FIXTURE_ORDER:
        spec = dict(FIXTURE_SPECS[name])
        tmp_path = os.path.join(tmp_dir, name + ".gguf")
        from atlas_runtime.weights_families import write_gguf
        write_gguf(tmp_path, **spec)
        h1 = hashlib.sha256(open(tmp_path, "rb").read()).hexdigest()
        h2 = hashlib.sha256(open(decls[name][1]["path"], "rb").read()).hexdigest()
        chk("[%s] 写入器确定性（现写 == 仓库夹具）" % name, h1 == h2, "%s vs %s" % (h1[:12], h2[:12]))

    print()
    print("=" * 90)
    print("F3 真实 GGUF：只读索引即可完整声明（不加载 5.9 GB 权重）")
    print("=" * 90)
    try:
        real_gguf = str(paths.gguf_path())
    except paths.MissingArtifact as e:
        chk("真实 GGUF 存在", False, e)
    else:
        rmeta, rtensors, _rstart = weights.read_gguf_index(real_gguf)
        arch = rmeta.get("general.architecture", "?")
        # 真值一律从文件自己的 metadata / 张量名里读，**不写死常量**
        true_layers = rmeta.get("%s.block_count" % arch)
        true_width = rmeta.get("%s.embedding_length" % arch)
        true_heads = rmeta.get("%s.attention.head_count" % arch)
        true_kv = rmeta.get("%s.attention.head_count_kv" % arch)
        attn_ids = set()
        ssm_ids = set()
        for tn in rtensors:
            m = re.match(r"^blk\.(\d+)\.attn_q\.", tn)
            if m:
                attn_ids.add(int(m.group(1)))
            m = re.match(r"^blk\.(\d+)\.attn_qkv\.", tn)
            if m:
                ssm_ids.add(int(m.group(1)))
        rdecl = declare_weights(real_gguf)
        rcap = rdecl["capabilities"]
        chk("真实 GGUF 层数与 metadata 一致", rdecl["n_layers"] == true_layers,
            "%s vs %s" % (rdecl["n_layers"], true_layers))
        chk("真实 GGUF 宽度与 metadata 一致", rcap["width"] == true_width,
            "%s vs %s" % (rcap["width"], true_width))
        chk("真实 GGUF 头数与 metadata 一致", rcap["heads"] == true_heads,
            "%s vs %s" % (rcap["heads"], true_heads))
        chk("真实 GGUF kv 头数与 metadata 一致", rcap["kv_heads"] == true_kv,
            "%s vs %s" % (rcap["kv_heads"], true_kv))
        chk("真实 GGUF unmapped = 0", rdecl["structure"]["n_unmapped"] == 0,
            str(rdecl["structure"]["unmapped"][:4]))
        chk("真实 GGUF attn 层数与张量名统计一致",
            kind_count(rdecl, "attention-like") == len(attn_ids),
            "%s vs %s" % (kind_count(rdecl, "attention-like"), len(attn_ids)))
        chk("真实 GGUF ssm 层数与张量名统计一致",
            kind_count(rdecl, "ssm-like") == len(ssm_ids),
            "%s vs %s" % (kind_count(rdecl, "ssm-like"), len(ssm_ids)))
        chk("真实 GGUF 混合结构被 layer_kinds 区分开",
            len(rcap["layer_kinds"]) == 2, str(rcap["layer_kinds"]))
        chk("真实 GGUF n_params 与索引一致",
            rdecl["n_params"] == sum(
                int(d[0]) * int(d[1]) * int(d[2]) if len(d) == 3 else
                (int(d[0]) * int(d[1]) if len(d) == 2 else int(d[0]))
                for _k, (_t, d, _o) in rtensors.items()),
            str(rdecl["n_params"]))

    print()
    print("=" * 90)
    print("F4 纪律：resolve_structure 只经 Rust operation")
    print("=" * 90)
    src_fn = inspect.getsource(weights.resolve_structure)
    src_mod = inspect.getsource(weights)
    chk("resolve_structure delegates to the Rust operation",
        "return structure_via_cli(src)" in src_fn)
    chk("Python 名称分类副本不在生产路径中执行",
        "return structure_via_cli(src)" in src_fn
        and "def structure_via_cli" in src_mod)
    chk("fixture declarations still use the shared structure output",
        all(decls[n][0]["class"].startswith("weights:")
            and decls[n][0]["capabilities"]["weight_kind"] == "gguf"
            for n in FIXTURE_ORDER),
        str({n: decls[n][0]["class"] for n in FIXTURE_ORDER}))

    print()
    print("=" * 90)
    for n in FIXTURE_ORDER:
        d, i, _s = decls[n]
        c = d["capabilities"]
        print("  %-13s L=%-3d W=%-5s H=%-4s moe=%-5s E=%-4s params=%-9d kinds=%s" % (
            n, d["n_layers"], c["width"], c["heads"], c["is_moe"], c["n_experts"],
            d["n_params"], c["layer_kinds"]))
    print("=" * 90)
    if FAILED:
        print("RESULT: FAIL %d -> %s" % (len(FAILED), FAILED))
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
