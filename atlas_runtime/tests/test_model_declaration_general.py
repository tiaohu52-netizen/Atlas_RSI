#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_model_declaration_general.py -- **声明闸必须是结构闸**（不认架构）

`validate_declaration` 站在「任何模型能进来」（ATLAS.md §1.4 判据一）的入口上。
本文件把入口钉住两组要求：

  G1 **非 12-block、非 GPT-2 命名的声明必须能进门**：主干的链、深度、以及「谁是中段
     重复块」都只能从声明自己的字段推出（component 的 ``stage`` / ``role`` / ``module``
     / ``params`` + ``meta.config``），闸里不许出现 id 字面量、角色名单或固定深度。
  G2 **模型自报的事实够用**：合成家族模型（``atlas_runtime.synth``）经
     ``atlas_runtime.declaration.declare`` 判出的角色/参数量装配成声明后必须过闸，
     且同一个闸、同一段装配代码同时放行稠密、MoE、单层模型。

反向不变量（环路、孤立组件、stage 被拆段、入口分叉、入口外汇合、主干分支、重复边、
块数与 config 层数不符、同 (stage, role) 参数量互相矛盾、缺层数事实）都必须**具名失败**。

既有测试/夹具：仓库此前没有任何测试 import ``model_declaration``（声明闸零覆盖），
本文件是新增覆盖，不修改、不削弱、不跳过任何已有测试。
"""
from __future__ import annotations

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime import model_declaration as md  # noqa: E402
from atlas_runtime.contract.generated import artifact_id

# --------------------------------------------------------------------- 声明夹具
# 夹具是**数据**：这里的 id / module / role 属于夹具自己扮演的模型；闸只允许用「声明里
# 已有的字段」推理，源码里不得出现这些字面量。
CANON_W = 32
CANON_HEADS = 4
CANON_VOCAB = 64
CANON_POS = 16
BLOCK_PARAMS = 4096


def cfg_of(n_layer: int) -> dict:
    """声明自带的 canonical config（schema 定义的 config 层，见 ``_CONFIG_KEYS``）。"""
    return {
        "n_layer": n_layer,
        "n_head": CANON_HEADS,
        "n_embd": CANON_W,
        "vocab_size": CANON_VOCAB,
        "n_positions": CANON_POS,
    }


def comp(cid: str, module: str, role: str, stage: str, params: int, **extra) -> dict:
    item = {"id": cid, "module": module, "role": role, "stage": stage,
            "shape": extra.pop("shape", [CANON_POS, CANON_W]), "params": params}
    item.update(extra)
    return item


def edge(eid: str, src: str, dst: str, scope: str = "main", label: str = "hidden") -> dict:
    return {"id": eid, "from": src, "to": dst, "label": label,
            "scope": scope, "residual": False}


def doc_of(components: list, flow: list, n_layer: int, *,
           config: dict | None = None, measurements: list | None = None) -> dict:
    return {
        "schema": md.SCHEMA,
        "meta": {
            "model_id": "fixture",
            "weight_hash": "0" * 64,
            "family": None,
            "architecture": None,
            "config": cfg_of(n_layer) if config is None else config,
            "config_path": "fixture/config.json",
        },
        "components": components,
        "flow": flow,
        "evidence": {
            "measurements": list(measurements or []),
            "parameter_total": sum(c["params"] for c in components),
        },
    }


def stack(depth: int, *, block_role=lambda i: "decoder_block",
          block_stage: str = "block", block_module=lambda i: "decoder.layers.%d" % i,
          block_id=lambda i: "L%d" % i, block_params=lambda i: BLOCK_PARAMS,
          embed_tables: int = 1, embed_stage: str = "embedding",
          embed_role=lambda j: "embed_like",
          embed_params=lambda j: CANON_VOCAB * CANON_W,
          tail_norm: bool = True, out_stage: str = "output",
          detail: bool = True, config_layers: int | None = None) -> dict:
    """一条通用主干：入口侧组件 → ``depth`` 个重复块 → 出口侧组件。

    命名刻意避开 GPT-2 适配器留下的字面量（没有 ``emb.wte`` / ``block.0`` / ``ln_f`` /
    ``lm_head`` / ``transformer_block``），默认深度也不是 12。
    """
    components: list = []
    flow: list = []
    embed_ids = []
    for j in range(embed_tables):
        cid = "tok_emb" if j == 0 else "aux_emb%d" % j
        embed_ids.append(cid)
        components.append(comp(cid, "stem.embed.%d" % j, embed_role(j), embed_stage,
                               embed_params(j)))
    block_ids = []
    for i in range(depth):
        cid = block_id(i)
        block_ids.append(cid)
        components.append(comp(cid, block_module(i), block_role(i), block_stage,
                               block_params(i)))
    prev = block_ids[-1]
    if tail_norm:
        components.append(comp("final_norm", "decoder.out_norm", "final_norm",
                               out_stage, 2 * CANON_W))
        flow.append(edge("f.norm", prev, "final_norm"))
        prev = "final_norm"
    components.append(comp("head", "decoder.readout", "readout", out_stage, 0))
    flow.append(edge("f.head", prev, "head"))

    for cid in embed_ids:
        flow.append(edge("f.in.%s" % cid, cid, block_ids[0]))
    for i in range(depth - 1):
        flow.append(edge("f.chain.%d" % i, block_ids[i], block_ids[i + 1]))

    if detail:
        for i in range(depth):
            cid = "%s.mlp" % block_ids[i]
            components.append(comp(cid, "%s.mlp" % block_module(i), "feed_forward",
                                   "%s.detail" % block_stage, 1024))
            flow.append(edge("d.in.%d" % i, block_ids[i], cid,
                             scope="%s.detail" % block_stage))
            flow.append(edge("d.out.%d" % i, cid, block_ids[i],
                             scope="%s.detail" % block_stage))

    n_layer = depth if config_layers is None else config_layers
    return doc_of(components, flow, n_layer)


def test_family_config_keys_map_to_canonical_declaration_fields():
    source = {
        "model_type": "llama",
        "num_hidden_layers": 30,
        "num_attention_heads": 9,
        "hidden_size": 576,
        "vocab_size": 49152,
        "max_position_embeddings": 8192,
    }
    assert md._require_config(source) == {
        "n_layer": 30,
        "n_head": 9,
        "n_embd": 576,
        "vocab_size": 49152,
        "n_positions": 8192,
    }


def test_family_config_mapping_reports_missing_key_and_unknown_family():
    missing = {
        "model_type": "llama",
        "num_hidden_layers": 30,
        "num_attention_heads": 9,
        "hidden_size": 576,
        "vocab_size": 49152,
    }
    with pytest.raises(ValueError, match="n_positions.*max_position_embeddings"):
        md._require_config(missing)
    # 未知家族不再以「不支持的家族」硬拒（X9/GAP-8 别名解析数据化）：空 config
    # 逐字段报「试过哪些源键」——报错从「我不认识你」变成「我试了这些键，还缺它们」。
    with pytest.raises(ValueError, match="unmapped-family") as info:
        md._require_config({"model_type": "unmapped-family"})
    message = str(info.value)
    for canonical in md._config_fields():
        assert canonical in message


def test_unknown_family_resolves_through_alias_table():
    """未知家族（如 qwen2/mistral 这类 HF llama 式键名）按别名并集解析，不硬拒。

    别名并集从已知家族映射推导（_alias_keys），不另写键名单。键值形状镜像真实
    SmolLM2-135M config（model_type=llama；本测试用另一个未登记家族名 + 同套 HF
    键名，另外携带 rope_theta / rms_norm_eps 等无关键——数据化路径必须容忍
    无关键，只要 canonical 五字段可解析即通过）。
    """
    source = {
        "model_type": "unregistered-family",
        "num_hidden_layers": 30,
        "num_attention_heads": 9,
        "hidden_size": 576,
        "vocab_size": 49152,
        "max_position_embeddings": 8192,
        "rope_theta": 100000.0,
        "rms_norm_eps": 1e-05,
        "tie_word_embeddings": True,
    }
    assert md._require_config(source) == {
        "n_layer": 30,
        "n_head": 9,
        "n_embd": 576,
        "vocab_size": 49152,
        "n_positions": 8192,
    }


def test_unknown_family_reports_each_missing_key_with_tried_aliases():
    """未知家族取不全时：报错逐字段点名缺哪个 canonical、试过哪些同义源键。"""
    partial = {
        "model_type": "unregistered-family",
        "num_hidden_layers": 30,
        "vocab_size": 49152,
    }
    with pytest.raises(ValueError) as info:
        md._require_config(partial)
    message = str(info.value)
    assert "n_head" in message and "num_attention_heads" in message
    assert "n_embd" in message and "hidden_size" in message
    assert "n_positions" in message and "max_position_embeddings" in message
    # 取到了的字段不出现在缺失报告里（缺失条目的形态是「<canonical>（试过 …）」；
    # 消息尾部的别名表示例里出现同名字样不算缺失）
    assert "n_layer（试过" not in message
    assert "n_head（试过" in message


# --------------------------------------------------------------------- G1 正向
def test_non_12_depth_stack_passes_the_gate():
    """深度不是 12、id 不是 block.N、role 不是 transformer_block 的模型能进门。"""
    for depth in (1, 2, 3, 7, 24):
        md.validate_declaration(stack(depth))


def test_entry_side_may_have_several_declared_sources():
    """入口侧多张表一起汇入第一个块（位置/频率/多模态补丁都算），与家族无关。"""
    md.validate_declaration(stack(3, embed_tables=2))


def test_single_entry_source_and_no_tail_norm_passes():
    md.validate_declaration(stack(4, embed_tables=1, tail_norm=False))


def test_heterogeneous_layers_pass_when_the_declaration_distinguishes_them():
    """稠密段 + MoE 段（同一 stage、不同 role）：块数仍按声明数与 config 核对。"""
    doc = stack(8, block_role=lambda i: "dense_block" if i < 4 else "moe_block",
                block_params=lambda i: BLOCK_PARAMS if i < 4 else 4 * BLOCK_PARAMS)
    md.validate_declaration(doc)


def test_detail_scope_components_are_not_required_on_main():
    """detail scope 的组件不进主干覆盖要求；一旦改 stage 就必须接线。"""
    doc = stack(3, detail=True)
    main_before = len([e for e in doc["flow"] if e["scope"] == "main"])
    md.validate_declaration(doc)
    for c in doc["components"]:
        if c["id"] == "L1.mlp":
            c["stage"] = "block"
            break
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "L1.mlp" in str(info.value)
    assert main_before == len([e for e in doc["flow"] if e["scope"] == "main"])


# --------------------------------------------------------------------- G2 真实合成模型
def components_from_manifest(manifest: dict, model: object) -> dict:
    """从**模型自己的声明**（``atlas.declaration/2``）取 module/role/params 装配主干。

    重复块的 role 是「该层直接子模块的自报角色签名」，不是本文件挑的字面量；层数取自
    模型真实的层数，config 的 canonical 字段由夹具侧映射后交给闸去核对。
    """
    tree = manifest["tree"]
    by_name = {t["name"]: t for t in tree}
    children: dict = {}
    for t in tree:
        if "." in t["name"]:
            children.setdefault(t["name"].rsplit(".", 1)[0], []).append(t)

    layers = []
    for name, t in by_name.items():
        if name.startswith("model.layers."):
            rest = name[len("model.layers."):]
            if rest.isdigit():
                layers.append((int(rest), name, t))
    layers.sort()
    depth = len(layers)
    block_ids = ["L%d" % idx for idx, _n, _t in layers]

    components: list = []
    flow: list = []
    embed_names = [n for n in manifest["roles"].get("embed-like", [])
                   if not n.startswith("model.layers.")]
    assert len(embed_names) == 1, embed_names
    embed = embed_names[0]
    components.append(comp("e0", embed, by_name[embed]["role"], "embedding",
                           by_name[embed]["params"]))
    for (idx, name, t), cid in zip(layers, block_ids):
        sig = "+".join(sorted({c["role"] for c in children.get(name, [])
                               if c["role"] != "other"}))
        assert sig, name
        components.append(comp(cid, name, sig, "block", t["params"], block_index=idx))

    # 读出层：取**根级**模块（名字里没有点）里自报为 lm_head 的那个。小合成模型的每个
    # 线性层出维都可能等于词表 ⇒ 只按角色筛会命中一串，层级筛才是声明里的事实。
    head_names = [n for n in manifest["roles"].get("lm_head", []) if "." not in n]
    assert len(head_names) == 1, head_names
    head = head_names[0]
    norm_names = [n for n in manifest["roles"].get("norm-like", [])
                  if not n.startswith("model.layers.")]
    if norm_names:
        norm = norm_names[0]
        components.append(comp("n0", norm, by_name[norm]["role"], "output",
                               by_name[norm]["params"]))
    components.append(comp("h0", head, by_name[head]["role"], "output",
                           by_name[head]["params"]))

    prev = "e0"
    for cid in block_ids + (["n0"] if norm_names else []) + ["h0"]:
        flow.append(edge("f.%s" % cid, prev, cid))
        prev = cid

    for (idx, name, _t), cid in zip(layers, block_ids):
        for c in children.get(name, []):
            if c["role"] == "other":
                continue
            did = "%s.%s" % (cid, c["name"].rsplit(".", 1)[-1])
            components.append(comp(did, c["name"], c["role"], "block.detail", c["params"]))
            flow.append(edge("d.%s" % did, did, cid, scope="block.detail"))

    conf = cfg_of(depth)
    conf["n_embd"] = int(model.config.hidden_size)
    conf["n_head"] = int(model.config.num_attention_heads)
    conf["vocab_size"] = int(model.config.vocab_size)
    return doc_of(components, flow, depth, config=conf)


def test_synthetic_moe_model_declaration_passes_the_gate():
    """3 层 MoE 合成模型（非 12 层，角色由 declaration.py 判出）能进门。"""
    import torch  # noqa: F401  （运行期库由 env.sh 提供）

    from atlas_runtime import declaration as runtime_decl
    from atlas_runtime import synth

    model = synth.moe_toy(num_hidden_layers=3, num_experts=4, hidden_size=CANON_W,
                          num_attention_heads=CANON_HEADS, num_key_value_heads=CANON_HEADS,
                          vocab_size=CANON_VOCAB)
    doc = components_from_manifest(runtime_decl.declare(model, name="synth:moe"), model)
    md.validate_declaration(doc)
    blocks = [c for c in doc["components"] if c["stage"] == "block"]
    assert len(blocks) == 3
    # 重复块身份确实来自模型自报的角色（MoE 层的角色签名里含路由/专家块）
    assert any("moe" in c["role"] for c in blocks), [c["role"] for c in blocks]


def test_synthetic_dense_and_one_layer_models_pass_the_gate():
    """同一段装配代码 + 同一个闸放行 2 层稠密与 1 层 copy 模型，不需要任何特判。"""
    import torch  # noqa: F401

    from atlas_runtime import declaration as runtime_decl
    from atlas_runtime import synth

    models = [synth.dense_toy(num_hidden_layers=2, hidden_size=CANON_W,
                              num_attention_heads=CANON_HEADS,
                              num_key_value_heads=CANON_HEADS, vocab_size=CANON_VOCAB),
              synth.copy_toy()]
    for model in models:
        doc = components_from_manifest(runtime_decl.declare(model, name="synth"), model)
        md.validate_declaration(doc)
        depth = len([c for c in doc["components"] if c["stage"] == "block"])
        assert depth == int(model.config.num_hidden_layers)


# --------------------------------------------------------------------- GPT-2 家族不回归
def _gpt2_family_doc(root, n_layer: int) -> dict:
    """用生成器产出一个 ``n_layer`` 层的家族声明（config 与回执都由夹具显式给出）。"""
    import pathlib

    config = cfg_of(n_layer)
    config["model_type"] = "gpt2"
    config["layer_norm_epsilon"] = 1e-5
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    weight_hash = "a" * 64
    cfg_path = root / "config.json"
    cfg_path.write_text(json.dumps(config), encoding="utf-8")
    impact_path = root / "impact.json"
    impact_path.write_text(json.dumps({"schema": artifact_id("impact", 1),
                                       "model": {"weight_hash": weight_hash},
                                       "records": []}), encoding="utf-8")
    token_path = root / "tokenview.json"
    token_path.write_text(json.dumps({"schema": artifact_id("tokenview", 1),
                                      "model": {"weight_hash": weight_hash},
                                      "logit_lens": {"depths": [], "agreement": []}}),
                          encoding="utf-8")
    return md.build_declaration(config, cfg_path, root, "fixture-model", weight_hash,
                                json.loads(impact_path.read_text(encoding="utf-8")),
                                json.loads(token_path.read_text(encoding="utf-8")),
                                impact_path, token_path)


def test_generated_family_document_still_passes_at_its_own_depth():
    """生成器本来就按 config 层数建链；闸必须按声明里的层数放行（12 层为回归基线）。"""
    import tempfile

    rendered = {}
    for n_layer in (12, 5):
        with tempfile.TemporaryDirectory() as td:
            doc = _gpt2_family_doc(td, n_layer)
            md.validate_declaration(doc)
            rendered[n_layer] = json.dumps(doc, ensure_ascii=False, sort_keys=True)
    # 只有块数不同 ⇒ 两份声明不同（证明链确实随 config 层数生成，不是常量 12）
    assert rendered[12] != rendered[5]


def test_generator_does_not_emit_dangling_measurement_refs(tmp_path):
    """回执里没有 head 消融记录时，生成器不得写出指向不存在测量的引用（闸抓的是悬空引用）。"""
    doc = _gpt2_family_doc(tmp_path / "refs", 12)
    known = {m["id"] for m in doc["evidence"]["measurements"]}
    dangling = [(c["id"], r) for c in doc["components"]
                for r in (c.get("measurements") or []) if r not in known]
    assert dangling == []
    md.validate_declaration(doc)


def test_generated_chain_edge_ids_follow_the_config_depth():
    """主干的汇出边 id 随 config 层数生成（原来被写死成 main.block11-ln_f）。"""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        doc = _gpt2_family_doc(td + "/d5", 5)
    ids = [e["id"] for e in doc["flow"] if e["scope"] == "main"]
    assert "main.block4-ln_f" in ids and "main.block11-ln_f" not in ids
    md.validate_declaration(doc)


def test_family_document_shape_is_pinned(tmp_path):
    """钉住生成器既有产出（id/module/role/scope），防止改动越界到生成器语义。"""
    doc = _gpt2_family_doc(tmp_path / "pin", 12)
    ids = [c["id"] for c in doc["components"]]
    assert ids[:3] == ["emb.wte", "emb.wpe", "block.0"]
    assert "block.11" in ids and "ln_f" in ids and "lm_head" in ids
    assert [c["role"] for c in doc["components"] if c["id"] == "block.0"] == ["transformer_block"]
    assert len([c for c in doc["components"] if c["stage"] == "block"]) == 12
    main = [e for e in doc["flow"] if e["scope"] == "main"]
    pairs = {(e["from"], e["to"]) for e in main}
    assert {("emb.wte", "block.0"), ("emb.wpe", "block.0")} <= pairs
    assert ("block.11", "ln_f") in pairs and ("ln_f", "lm_head") in pairs
    assert [e["id"] for e in main][-1] == "main.ln_f-lm_head"


def test_generated_document_is_reproducible(tmp_path):
    """同一输入两次生成的声明逐字节一致（夹具声明不会被静默改写）。"""
    a = _gpt2_family_doc(tmp_path / "a", 12)
    b = _gpt2_family_doc(tmp_path / "b", 12)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# --------------------------------------------------------------------- 反向不变量
def test_cycle_with_no_entry_is_rejected():
    doc = stack(3)
    doc["flow"] = [e for e in doc["flow"] if e["scope"] != "main"]
    doc["flow"] += [edge("c.a", "L0", "L1"), edge("c.b", "L1", "L2"),
                    edge("c.c", "L2", "L0")]
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "环" in str(info.value)


def test_unreachable_branch_is_rejected():
    """入口唯一、出口唯一，但仍有一小段环路接不上主干 ⇒ 具名点出走不到的组件。"""
    doc = stack(3)
    doc["components"] += [comp("p", "side.p", "side", "side", 1),
                          comp("q", "side.q", "side", "side", 1)]
    doc["flow"] += [edge("s.p", "p", "q", scope="main"), edge("s.q", "q", "p", scope="main")]
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "走不到" in str(info.value)
    assert "p" in str(info.value)


def test_stage_split_into_two_runs_is_rejected():
    """同一个 stage 在主干上被拆成两段（重复段/接线错误）。"""
    components = [comp("e0", "stem.e", "embed_like", "embedding", 2048),
                  comp("b0", "dec.l.0", "decoder_block", "block", BLOCK_PARAMS),
                  comp("b1", "dec.l.1", "decoder_block", "block", BLOCK_PARAMS),
                  comp("n0", "dec.out_norm", "final_norm", "output", 64),
                  comp("h0", "dec.readout", "readout", "output", 0),
                  comp("b2", "dec.l.2", "decoder_block", "block", BLOCK_PARAMS)]
    flow = [edge("s0", "e0", "b0"), edge("s1", "b0", "b1"), edge("s2", "b1", "n0"),
            edge("s3", "n0", "h0"), edge("s4", "h0", "b2")]
    doc = doc_of(components, flow, 3)
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "stage" in str(info.value)
    assert "'block'" in str(info.value) or "\"block\"" in str(info.value)


def test_entry_sources_going_different_ways_is_rejected():
    doc = stack(3, embed_tables=2)
    # aux_emb1 不再汇入第一个块，而是自成一链
    for e in doc["flow"]:
        if e["id"] == "f.in.aux_emb1":
            e["to"] = "final_norm"
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "入口" in str(info.value)


def test_branching_main_flow_is_rejected():
    doc = stack(3)
    doc["components"].append(comp("alt", "decoder.alt", "decoder_block", "block",
                                  BLOCK_PARAMS))
    doc["flow"].append(edge("f.branch", "L0", "alt"))
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "L0" in str(info.value)
    assert "后继" in str(info.value)


def test_duplicate_main_edge_is_rejected():
    doc = stack(2)
    doc["flow"].append(edge("f.dup", "L0", "L1"))
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "重复边" in str(info.value)


def test_declared_block_count_must_match_config_layer_count():
    doc = stack(3, config_layers=4)
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    msg = str(info.value)
    assert "3" in msg and "4" in msg and "n_layer" in msg


def test_missing_layer_count_is_a_named_missing_fact():
    doc = stack(2)
    del doc["meta"]["config"]["n_layer"]
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "n_layer" in str(info.value)


def test_missing_config_is_a_named_missing_fact():
    doc = stack(2)
    doc["meta"].pop("config")
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "meta.config" in str(info.value)


def test_no_interior_block_group_is_a_named_failure():
    """入口 stage 直接接到出口 stage ⇒ 没有可核对的重复块，具名失败而不是放过。"""
    components = [comp("e0", "stem.e", "embed_like", "embedding", 2048),
                  comp("h0", "dec.readout", "readout", "output", 512)]
    doc = doc_of(components, [edge("t0", "e0", "h0")], 1)
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "stage" in str(info.value)


def test_repeated_components_of_same_stage_and_role_must_agree_on_params():
    doc = stack(3)
    for c in doc["components"]:
        if c["id"] == "L2":
            c["params"] = 999
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "params" in str(info.value)


def test_same_module_twice_on_main_is_rejected():
    doc = stack(3)
    for c in doc["components"]:
        if c["id"] == "L2":
            c["module"] = "decoder.layers.1"
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "module" in str(info.value)


def test_empty_main_scope_is_rejected():
    doc = stack(2)
    for e in doc["flow"]:
        if e["scope"] == "main":
            e["scope"] = "detail"
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "main" in str(info.value)


def test_flow_edge_without_scope_is_rejected():
    doc = stack(2)
    doc["flow"][0].pop("scope")
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "scope" in str(info.value)


# --------------------------------------------------------------------- 保留的通用检查
def test_pre_existing_general_checks_are_kept():
    """重复 id、未知测量引用、flow 端点不存在、schema、缺字段——一条都不能松。"""
    doc = stack(2)
    doc["components"].append(comp("L0", "dup.module", "decoder_block", "block",
                                  BLOCK_PARAMS))
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "重复" in str(info.value)

    doc = stack(2)
    for c in doc["components"]:
        if c["id"] == "L0":
            c["measurements"] = ["nope"]
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "测量" in str(info.value)

    doc = stack(2)
    doc["flow"].append(edge("f.ghost", "L0", "does_not_exist"))
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "端点" in str(info.value)

    doc = stack(2)
    doc["schema"] = "atlas.model.declaration/0"
    with pytest.raises(ValueError):
        md.validate_declaration(doc)

    doc = stack(2)
    for c in doc["components"]:
        if c["id"] == "L1":
            c.pop("stage")
    with pytest.raises(ValueError) as info:
        md.validate_declaration(doc)
    assert "stage" in str(info.value)


def test_gate_messages_do_not_name_an_architecture_as_the_required_shape():
    """失败信息只点名出问题的字段/组件，不把某个架构或某个 id 形状当成要求。"""
    cases = [
        stack(3, config_layers=4),                                    # 块数与层数不符
        stack(2, embed_tables=2, tail_norm=False),                     # 先放行
    ]
    md.validate_declaration(cases[1])
    with pytest.raises(ValueError) as info:
        md.validate_declaration(cases[0])
    msg = str(info.value)
    doc = stack(3)
    del doc["meta"]["config"]["n_layer"]
    with pytest.raises(ValueError) as info2:
        md.validate_declaration(doc)
    msg2 = str(info2.value)
    for text in (msg, msg2):
        for forbidden in ("12", "gpt2", "GPT-2", "ln_f", "lm_head", "transformer_block",
                          "emb.wte", "block.0"):
            assert forbidden not in text, (forbidden, text)
