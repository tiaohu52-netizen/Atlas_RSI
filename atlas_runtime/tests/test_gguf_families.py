"""GGUF 非 llama 家族（gpt2 融合 Conv1D / mixtral 稀疏 MoE）的执行契约。

判据是**独立参照**，不是自洽：同一份从容器里解码出来的权重，
  * 装进 transformers 的 GPT2LMHeadModel（官方实现）⇒ 与我们的装配逐位置 logits 比较；
  * 装进 transformers 的 MixtralSparseMoeBlock ⇒ 与我们的稀疏层输出比较。
比的是「给定同一份权重，两家实现对同一语义的读数一致」⇒ 覆盖融合 QKV 的切分顺序、
学习式位置表、无偏置 LayerNorm、gelu(tanh) 前馈、tied 输出投影，以及
路由（softmax → top-k → 重新归一化）与专家（silu(w1)⊙w3 → w2）。

qwen35 的 GDN 六条递推语义与维度关系按发布契约登记在布局表的
unsupported_families.qwen35.gdn_semantics / dimension_relations；树内 mixed_qwen35.gguf 的
参数不构成这些关系的实例（逐条数字见 artifact_violations），装载按结构化拒绝。
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from atlas_runtime import adapters, gguf_module, gguf_quant
from atlas_runtime.gguf_module import GGUFUnsupported
from atlas_runtime.weights_families import build_fixture


def _decoded(path: str, tensors: dict, data_start: int, name: str) -> np.ndarray:
    """容器里的一个张量 ⇒ (ne0, ne1) 的 float32（ggml ne 序，与 torch 的 (out, in) 相反）。"""
    kind, dims, offset = tensors[name]
    return np.ascontiguousarray(
        gguf_quant.decode_tensor(path, data_start, (kind, dims, offset)).astype(np.float32))


def _gpt2_reference(path: str, metadata: dict, tensors: dict, data_start: int):
    """把同一份解码权重装进 transformers 的 GPT-2（独立实现）。"""
    from transformers import GPT2Config, GPT2LMHeadModel

    hidden = int(tensors["wte.weight"][1][0])
    vocab = int(tensors["wte.weight"][1][1])
    positions = int(tensors["wpe.weight"][1][1])
    inner = int(tensors["h.0.ffn_c_fc.weight"][1][1])
    layers = int(metadata["gpt2.block_count"])
    config = GPT2Config(
        vocab_size=vocab, n_positions=positions, n_embd=hidden, n_layer=layers,
        n_head=int(metadata["gpt2.attention.head_count"]), n_inner=inner,
        activation_function="gelu_new",
        layer_norm_epsilon=float(metadata["gpt2.attention.layer_norm_rms_epsilon"]),
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, scale_attn_weights=True)
    reference = GPT2LMHeadModel(config).eval()
    state = {
        "transformer.wte.weight": torch.from_numpy(_decoded(path, tensors, data_start, "wte.weight").T),
        "transformer.wpe.weight": torch.from_numpy(_decoded(path, tensors, data_start, "wpe.weight").T),
        "transformer.ln_f.weight": torch.from_numpy(_decoded(path, tensors, data_start, "ln_f.weight")),
    }
    for index in range(layers):
        state["transformer.h.%d.ln_1.weight" % index] = torch.from_numpy(
            _decoded(path, tensors, data_start, "h.%d.ln_1_norm.weight" % index))
        state["transformer.h.%d.ln_2.weight" % index] = torch.from_numpy(
            _decoded(path, tensors, data_start, "h.%d.ln_2_norm.weight" % index))
        # Conv1D 的 (in, out) 布局：**原样**装进 GPT-2（不转置）
        state["transformer.h.%d.attn.c_attn.weight" % index] = torch.from_numpy(
            _decoded(path, tensors, data_start, "h.%d.attn_c_attn.weight" % index))
        state["transformer.h.%d.attn.c_proj.weight" % index] = torch.from_numpy(
            _decoded(path, tensors, data_start, "h.%d.attn_c_proj.weight" % index))
        state["transformer.h.%d.mlp.c_fc.weight" % index] = torch.from_numpy(
            _decoded(path, tensors, data_start, "h.%d.ffn_c_fc.weight" % index))
        state["transformer.h.%d.mlp.c_proj.weight" % index] = torch.from_numpy(
            _decoded(path, tensors, data_start, "h.%d.ffn_c_proj.weight" % index))
    state["lm_head.weight"] = state["transformer.wte.weight"]
    missing, unexpected = reference.load_state_dict(state, strict=False)
    assert not unexpected, unexpected
    # 只允许缺**偏置**，且它们必须恰好是零（我们的装配没有偏置参数，语义才等价）
    for key in missing:
        assert ".bias" in key, key
        assert float(reference.state_dict()[key].abs().max()) == 0.0, key
    return reference


def test_gpt2_fixture_enters_the_execution_path():
    """gpt2 夹具不再结构化拒绝：可执行、可读出、融合投影被切成规范 q/k/v。"""
    fixture = build_fixture("gpt2_style")
    loaded = adapters.load("gguf:" + fixture["path"], device="cpu")
    try:
        manifest = loaded.manifest
        assert manifest["execution"]["status"] == "ready"
        assert manifest["execution"]["device"] == "cpu"
        assert manifest["capabilities"]["execution"] is True
        assert manifest["artifact"]["architecture"] == "gpt2"
        assert manifest["gguf"]["layout"] == "gpt2_conv1d"
        assert manifest["roles"]["attention-like"]
        assert manifest["roles"]["mlp-like"]
        assert manifest["roles"]["embed-like"]
        assert manifest["roles"]["lm_head"] == ["lm_head"]
        # 一个融合张量 ⇒ 三个规范参数（不是把 c_attn 硬塞成一个模块）
        plan = manifest["gguf"]["tensor_plan"]
        assert plan["layers.0.self_attn.q_proj.weight"].endswith("h.0.attn_c_attn.weight")
        assert plan["layers.0.self_attn.k_proj.weight"].endswith("h.0.attn_c_attn.weight")
        assert plan["layers.0.self_attn.v_proj.weight"].endswith("h.0.attn_c_attn.weight")
        assert manifest["gguf"]["unmapped_tensors"] == []
        # 工件没有声明 GDN 一类的额外约定 ⇒ 不该凭空冒出 convention-default
        assert manifest["gguf"]["convention_defaults"] == []
        with torch.no_grad():
            logits = loaded.model(torch.tensor([[1, 7, 13]])).logits
        assert tuple(logits.shape) == (1, 3, 100)
        assert bool(torch.isfinite(logits).all())
    finally:
        loaded.close()


def test_gpt2_logits_match_the_transformers_implementation():
    """与 transformers 的 GPT-2 逐位置 logits 一致（同一份解码权重）。"""
    fixture = build_fixture("gpt2_style")
    metadata, tensors, data_start = gguf_module.read_container(fixture["path"])
    reference = _gpt2_reference(fixture["path"], metadata, tensors, data_start)
    loaded = adapters.load("gguf:" + fixture["path"], device="cpu")
    try:
        ids = torch.tensor([[1, 7, 13, 42, 9]])
        with torch.no_grad():
            mine = loaded.model(ids).logits
            theirs = reference(ids).logits
        assert tuple(mine.shape) == tuple(theirs.shape)
        assert float((mine - theirs).abs().max()) <= 1e-6
        assert torch.equal(mine.argmax(dim=-1), theirs.argmax(dim=-1))
    finally:
        loaded.close()


def test_gpt2_forward_is_causal_and_carries_no_rope():
    """因果性：改末位 token 不影响前面位置的 logits；带缓存解码与全序列前向一致。"""
    fixture = build_fixture("gpt2_style")
    loaded = adapters.load("gguf:" + fixture["path"], device="cpu")
    try:
        with torch.no_grad():
            first = loaded.model(torch.tensor([[1, 7, 13]])).logits
            second = loaded.model(torch.tensor([[1, 7, 55]])).logits
        assert torch.allclose(first[:, :2], second[:, :2], atol=1e-6)
        assert not torch.allclose(first[:, 2], second[:, 2])
        with torch.no_grad():
            prefix = loaded.model(torch.tensor([[1, 7]]))
            step = loaded.model(torch.tensor([[13]]), past_key_values=prefix.past_key_values)
        assert torch.allclose(step.logits[:, -1], first[:, -1], atol=1e-6)
    finally:
        loaded.close()


def _mixtral_reference_block(path: str, metadata: dict, tensors: dict, data_start: int, layer: int):
    """把同一份解码的路由/专家权重装进 transformers 的 MixtralSparseMoeBlock。"""
    from transformers import MixtralConfig
    from transformers.models.mixtral.modeling_mixtral import MixtralSparseMoeBlock

    hidden = int(metadata["mixtral.embedding_length"])
    experts = int(metadata["mixtral.expert_count"])
    top_k = int(metadata["mixtral.expert_used_count"])
    inner = int(tensors["blk.%d.ffn_gate_exps0.exps.0.w1.weight" % layer][1][1])
    config = MixtralConfig(hidden_size=hidden, intermediate_size=inner,
                           num_local_experts=experts, num_experts_per_tok=top_k,
                           hidden_act="silu", router_jitter_noise=0.0,
                           num_attention_heads=int(metadata["mixtral.attention.head_count"]),
                           num_key_value_heads=int(metadata["mixtral.attention.head_count_kv"]))
    block = MixtralSparseMoeBlock(config).eval()
    router = torch.from_numpy(
        _decoded(path, tensors, data_start, "blk.%d.ffn_gate_inp.weight" % layer).T)
    gate_up = torch.stack([
        torch.cat([torch.from_numpy(_decoded(
            path, tensors, data_start,
            "blk.%d.ffn_gate_exps%d.exps.%d.w1.weight" % (layer, e, e)).T),
            torch.from_numpy(_decoded(
                path, tensors, data_start,
                "blk.%d.ffn_gate_exps%d.exps.%d.w3.weight" % (layer, e, e)).T)],
            dim=0) for e in range(experts)])
    down = torch.stack([torch.from_numpy(_decoded(
        path, tensors, data_start,
        "blk.%d.ffn_gate_exps%d.exps.%d.w2.weight" % (layer, e, e)).T)
        for e in range(experts)])
    with torch.no_grad():
        block.gate.weight.copy_(router)
        block.experts.gate_up_proj.copy_(gate_up)
        block.experts.down_proj.copy_(down)
    return block


def test_mixtral_fixture_enters_the_execution_path_with_moe_roles():
    """mixtral 夹具不再结构化拒绝：稀疏层号由路由张量给出，路由/专家被声明认出来。"""
    fixture = build_fixture("moe_mixtral")
    loaded = adapters.load("gguf:" + fixture["path"], device="cpu")
    try:
        manifest = loaded.manifest
        assert manifest["execution"]["status"] == "ready"
        assert manifest["artifact"]["architecture"] == "mixtral"
        assert manifest["gguf"]["layout"] == "llama_dense_mixtral"
        assert manifest["capabilities"]["is_moe"] is True
        assert manifest["roles"]["moe-router"], manifest["roles"]
        experts = [name for name in manifest["roles"]["moe-expert"]
                   if name.rsplit(".", 1)[-1].isdigit()]
        assert len(experts) == 16, experts
        assert len(manifest["roles"]["mlp-like"]) == 4, manifest["roles"]["mlp-like"]
        plan = manifest["gguf"]["tensor_plan"]
        assert plan["layers.4.mlp.gate_inp.weight"].startswith("blk.4.ffn_gate_inp")
        assert plan["layers.4.mlp.experts.2.w2.weight"].endswith("exps2.exps.2.w2.weight")
        assert manifest["gguf"]["unmapped_tensors"] == []
        # 工件没有声明路由归一化口径 ⇒ 必须作为 convention-default 被**显式**标出
        assert "routing_topk_renormalize" in manifest["gguf"]["convention_defaults"]
        with torch.no_grad():
            logits = loaded.model(torch.tensor([[1, 7, 13]])).logits
        assert tuple(logits.shape) == (1, 3, 128)
        assert bool(torch.isfinite(logits).all())
    finally:
        loaded.close()


def test_mixtral_sparse_layer_matches_the_transformers_moe_block():
    """同一个稀疏层：路由 + 专家加权和与 transformers 的 MoE 块一致。"""
    fixture = build_fixture("moe_mixtral")
    metadata, tensors, data_start = gguf_module.read_container(fixture["path"])
    loaded = adapters.load("gguf:" + fixture["path"], device="cpu")
    try:
        torch.manual_seed(0)
        hidden = int(metadata["mixtral.embedding_length"])
        probe = torch.randn(2, 3, hidden)
        with torch.no_grad():
            mine = loaded.model.layers[4].mlp(probe)
        reference = _mixtral_reference_block(fixture["path"], metadata, tensors, data_start, 4)
        with torch.no_grad():
            theirs = reference(probe)
        assert tuple(mine.shape) == tuple(theirs.shape)
        scale = float(theirs.abs().max())
        assert scale > 0
        # 相对量级比对：这份随机权重解出来的输出量级很大，float32 的求和顺序差异是 1e-7 级
        assert float((mine - theirs).abs().max()) <= 1e-5 * scale
        assert torch.allclose(mine / scale, theirs / scale, rtol=1e-5, atol=1e-5)
    finally:
        loaded.close()


def test_mixtral_forward_is_causal_and_cache_consistent():
    fixture = build_fixture("moe_mixtral")
    loaded = adapters.load("gguf:" + fixture["path"], device="cpu")
    try:
        with torch.no_grad():
            first = loaded.model(torch.tensor([[1, 7, 13]])).logits
            second = loaded.model(torch.tensor([[1, 7, 55]])).logits
            prefix = loaded.model(torch.tensor([[1, 7]]))
            step = loaded.model(torch.tensor([[13]]), past_key_values=prefix.past_key_values)
        assert torch.allclose(first[:, :2], second[:, :2], atol=1e-4)
        assert torch.allclose(step.logits[:, -1], first[:, -1], rtol=1e-5, atol=1e-3)
    finally:
        loaded.close()


def test_qwen35_stays_a_structured_refusal_with_the_named_missing_fact():
    """qwen35 仍拒绝——拒绝必须点名违反的是哪条维度关系，并带上两组数字。"""
    fixture = build_fixture("mixed_qwen35")
    with pytest.raises(GGUFUnsupported) as excinfo:
        adapters.load("gguf:" + fixture["path"], device="cpu")
    message = str(excinfo.value)
    assert message.startswith("needs_backend:")
    assert excinfo.value.missing
    facts = " ".join(str(item.get("fact")) for item in excinfo.value.missing)
    assert "qwen35" in facts
    # 拒绝理由点名两条互斥的 num_v_heads 与两条非整数的头数
    for token in ("num_v_heads", "num_k_heads", "head_v_dim", "ssm.time_step_rank=48"):
        assert token in message, token


def test_qwen35_layout_record_carries_the_six_recurrence_facts():
    """布局表把六条递推语义与维度关系登记成数据（不是散文）：逐键核对。"""
    from atlas_runtime import data_tables

    entry = data_tables.table(gguf_module.LAYOUT_TABLE)["unsupported_families"]["qwen35"]
    assert set(entry["gdn_semantics"]) == {
        "qkv_split", "gates", "conv", "norm", "out_proj", "attn_gate", "cache"}, entry["gdn_semantics"]
    relations = entry["dimension_relations"]
    # 六条事实逐条落到一条可计算的维度关系上
    assert relations["num_v_heads"] == "ssm.time_step_rank"
    assert relations["head_v_dim"] == "ssm.inner_size / num_v_heads"
    assert relations["num_k_heads"] == "ssm.group_count"
    assert relations["head_k_dim"] == "ssm.state_size"
    assert relations["ssm_norm"] == "(head_v_dim)"
    assert relations["ssm_out"] == "(value_dim, n_embd)"
    assert relations["attn_qkv_out"] == "conv_dim"
    assert len(entry["artifact_violations"]) >= 4
    assert all(isinstance(item, str) and item for item in entry["artifact_violations"])


def test_qwen35_fixture_shapes_contradict_the_registered_dimension_relations():
    """用夹具自己的形状复算：它不构成已发布 GDN 维度关系的实例（可机械核对）。"""
    fixture = build_fixture("mixed_qwen35")
    metadata, tensors, _ = gguf_module.read_container(fixture["path"])
    state = int(metadata["qwen35.ssm.state_size"])          # head_k_dim
    inner = int(metadata["qwen35.ssm.inner_size"])          # value_dim
    rank = int(metadata["qwen35.ssm.time_step_rank"])       # num_v_heads
    hidden = int(metadata["qwen35.embedding_length"])
    heads = int(metadata["qwen35.attention.head_count"])
    head_dim = hidden // heads
    # ① num_v_heads 与 head_v_dim 互斥：ram 与 norm 宽无法同时成立
    assert inner % rank != 0, (inner, rank)
    assert inner // rank != int(tensors["blk.0.ssm_norm.weight"][1][0])
    # ② num_k_heads 必须是整数：conv_channels 与 attn_qkv 输出都要求 0.5
    conv_channels = int(tensors["blk.0.ssm_conv1d.weight"][1][1])
    assert int(tensors["blk.0.attn_qkv.weight"][1][1]) == conv_channels
    assert (conv_channels - inner) % (2 * state) != 0
    # ③ 与关系相符的那几条也一并核对（说明矛盾不是读错轴序）
    assert int(tensors["blk.0.ssm_out.weight"][1][0]) == inner
    assert int(tensors["blk.0.ssm_alpha.weight"][1][1]) == rank
    assert int(tensors["blk.0.ssm_a"][1][0]) == rank
    # ④ 全注意力层缺 fused query+gate 段，也缺 q/k 归一化与 attn_post_norm
    attn_q = int(tensors["blk.1.attn_q.weight"][1][1])
    assert attn_q == head_dim * heads
    assert attn_q != 2 * head_dim * heads
    assert "blk.1.attn_q_norm.weight" not in tensors
    assert "blk.1.attn_k_norm.weight" not in tensors
    assert "blk.0.attn_post_norm.weight" not in tensors
    assert "qwen35.ssm.group_count" not in metadata
    assert "qwen35.rope.dimension_sections" not in metadata
    assert "tokenizer.ggml.tokens" not in metadata
