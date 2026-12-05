use atlas_foundry::Architecture;

use super::contract::ArchReadout;
use super::params::{
    dsa_indexer_params, evaluate_params, gated_deltanet_params, gated_gqa_params,
    kda_params, mamba_layer_params, mla_attention_params, sparse_gqa_indexer_params,
    ParamBlock,
};
use super::topology_meta::{unmodeled_gaps, TopologyMeta};

pub(super) fn readout(quantity: &str, value: f64, formula: &str) -> ArchReadout {
    ArchReadout {
        quantity: quantity.into(),
        value,
        formula: formula.into(),
    }
}

/// 架构结构闭式读数：全部从拓扑整数精确算出，零加载、独立真值。
/// 支持 dense/MoE 异构层（first_k_dense_replace）、独立专家宽（moe_intermediate_size）、
/// 共享专家（n_shared_experts）、路由偏置、MLA 潜压缩（kv_lora_rank）。
pub fn structural_readouts(architecture: &Architecture, meta: &TopologyMeta) -> Vec<ArchReadout> {
    let first = &architecture.blocks[0];
    let hidden = first.d_model;
    let heads = first.heads;
    let kv_heads = first.kv_heads.unwrap_or(heads);
    let head_dim = meta.head_dim;
    let intermediate = meta.intermediate_size;
    let layers = architecture.blocks.len() as u64;
    let bytes = meta.bytes_per_element;
    // 门控 MLP（SwiGLU/GeGLU：gate+up+down 三矩阵）vs 非门控（up+down 两矩阵）。
    // 现代 silu/gelu/gelu_pytorch_tanh/quick_gelu 多为门控（Spark GeGLU、Gemma GeGLU、
    // Step quick_gelu 权威形状 gate/up/down 三矩阵证实）；relu/relu2/gelu_new（GPT-2 式）非门控。
    let gated_mlp = matches!(first.activation.as_str(), "silu" | "swiglu" | "gelu" | "gelu_pytorch_tanh" | "geglu" | "quick_gelu");
    let ffn_matrices = if gated_mlp { 3u64 } else { 2u64 };
    let is_mla = meta.kv_lora_rank.is_some();

    // 标准 GQA 注意力（头数参数化）：q/k/v/o + QK-norm + 头级/标量门（heads*hidden）。
    let gqa_attn = |h: u64| -> u64 {
        let q = h * head_dim * hidden;
        let k = kv_heads * head_dim * hidden;
        let v = kv_heads * head_dim * hidden;
        let o = hidden * h * head_dim;
        let qk_norm = if meta.use_qk_norm { 2 * head_dim } else { 0 };
        let gate = if meta.has_attn_gate_scalar || meta.has_head_wise_gate { h * hidden } else { 0 };
        q + k + v + o + qk_norm + gate
    };
    let attn_for = |h: u64| -> u64 {
        if is_mla {
            mla_attention_params(hidden, h, meta)
        } else if meta.attn_output_gate {
            gated_gqa_params(hidden, h, kv_heads, head_dim)
        } else {
            gqa_attn(h)
        }
    };
    let attn = attn_for(heads);
    // 滑窗层异构头数（Step full=64 / sliding=96，权威形状证实）；缺省同 full。
    let sliding_heads = meta.sliding_num_heads.unwrap_or(heads);
    let sliding_attn = attn_for(sliding_heads);
    // 线性注意力层参数：KDA 低秩门（Kimi-Linear）与 Gated DeltaNet（Qwen3.5/3.8）分别建模；
    // 未建模变体（KDA 全秩门等）→ 0 且 total 标 undetermined。
    let linear_attn = if !meta.linear_attention_modeled {
        0
    } else if meta.kda_num_heads.is_some() && meta.kda_head_dim.is_some() {
        kda_params(hidden, meta)
    } else {
        gated_deltanet_params(hidden, meta)
    };
    let norms = 2 * hidden;
    let dense_ffn = ffn_matrices * intermediate * hidden;

    // MoE 代表块（异构层里第一个 MoE 块）；无 MoE 则全 dense。
    let moe_spec = architecture.blocks.iter().find_map(|b| b.moe.as_ref());
    let expert_width = meta.moe_intermediate_size.unwrap_or(intermediate);
    let ffn_per_expert = ffn_matrices * expert_width * hidden;
    // MoE 层数：显式索引集（Step moe_layers_enum）优先，否则 first_k_dense_replace。
    let moe_layers = match moe_spec {
        Some(_) => match &meta.moe_layer_indices {
            Some(idx) => idx.len() as u64,
            None => layers - meta.first_k_dense_replace.min(layers),
        },
        None => 0,
    };
    let dense_layers = layers - moe_layers;
    let shared_width = meta.shared_expert_width.unwrap_or(expert_width * meta.n_shared_experts);
    let (routed_total, routed_active, shared_total, router, experts, top_k) = match moe_spec {
        Some(moe) => {
            let bias = if meta.router_bias { moe.experts } else { 0 };
            (
                moe.experts * ffn_per_expert,
                moe.top_k * ffn_per_expert,
                ffn_matrices * shared_width * hidden,
                hidden * moe.experts + bias,
                moe.experts,
                moe.top_k,
            )
        }
        None => (dense_ffn, dense_ffn, 0, 0, 0, 0),
    };
    // 注意力轴与 FFN 轴解耦：混合架构里「线性/全注意力」与「dense/MoE」是独立两轴。
    let n_full = if meta.n_full_attention_layers == 0 && meta.n_linear_attention_layers == 0 {
        layers
    } else {
        meta.n_full_attention_layers
    };
    let n_linear = meta.n_linear_attention_layers;
    let n_sliding = meta.n_sliding_attention_layers;
    // 索引器（DSA / sparse_gqa 已建模时）作用于全注意力层，每 token 恒激活 → 计入 total 与 active。
    let indexer_per_block = if meta.dsa_indexer_modeled {
        dsa_indexer_params(hidden, meta)
    } else if meta.sparse_gqa_indexer_modeled {
        sparse_gqa_indexer_params(hidden, meta)
    } else {
        0
    };
    // 通用参数代数：把全部机制表达成参数块，一个循环求 total/active（不再散落成按名字的算术）。
    let ones = |role: &'static str, per_block: u64, multiplicity: u64| ParamBlock {
        role, per_block: per_block as i128, multiplicity: multiplicity as i128, active_num: 1, active_den: 1,
    };
    let mut blocks: Vec<ParamBlock> = Vec::new();
    if meta.hybrid_mixer_modeled {
        // Nemotron-H mixer 块：Mamba / attention / MLP-only 三型之一，每层 1 个 norm。
        blocks.push(ones("mamba", mamba_layer_params(hidden, meta), meta.hybrid_mamba_layers));
        blocks.push(ones("attn", attn, meta.hybrid_attn_layers));
        blocks.push(ones("mlp", dense_ffn, meta.hybrid_mlp_layers));
        blocks.push(ones("norm", hidden, layers));
    } else {
        // 三轴注意力（full / sliding 异构头 / linear）+ 索引器 + dense/MoE FFN（路由块按 top_k/experts 激活）。
        blocks.push(ones("attn_full", attn, n_full));
        if n_sliding > 0 { blocks.push(ones("attn_sliding", sliding_attn, n_sliding)); }
        if n_linear > 0 { blocks.push(ones("linear", linear_attn, n_linear)); }
        if indexer_per_block > 0 { blocks.push(ones("indexer", indexer_per_block, n_full)); }
        blocks.push(ones("ffn_dense", dense_ffn, dense_layers));
        if moe_spec.is_some() {
            blocks.push(ParamBlock {
                role: "ffn_routed", per_block: ffn_per_expert as i128,
                multiplicity: (moe_layers * experts) as i128,
                active_num: top_k as i128, active_den: experts.max(1) as i128,
            });
            if shared_total > 0 { blocks.push(ones("ffn_shared", shared_total, moe_layers)); }
            if router > 0 { blocks.push(ones("router", router, moe_layers)); }
        }
        blocks.push(ones("norm", norms, layers));
    }
    blocks.push(ones("final_norm", hidden, 1));
    let transp = evaluate_params(&blocks);
    let (computable_transformer, active_transformer) = (transp.total as u64, transp.active as u64);
    let embedding = architecture.vocab_size * hidden;
    let lm_head = if architecture.tie_embeddings { 0 } else { embedding };
    let computable_total = computable_transformer + embedding + lm_head;
    let computable_active = active_transformer + embedding + lm_head;
    let fully_modeled = unmodeled_gaps(meta).is_empty();

    // KV cache：MLA 走潜向量（kv_lora_rank + 解耦 RoPE 键）；GQA 走 2*kv_heads*head_dim。
    let (kv_cache, mha_cache, kv_formula) = if is_mla {
        // 显式结构默认（discipline 裁定）：特征未在 config 声明 ⇒ 维度记 0（无此特征）。
        let kv_lora = match meta.kv_lora_rank { Some(v) => v, None => 0 };
        let qk_rope = match meta.qk_rope_head_dim { Some(v) => v, None => 0 };
        let qk_nope = match meta.qk_nope_head_dim { Some(v) => v, None => 0 };
        let v_head = match meta.v_head_dim { Some(v) => v, None => 0 };
        (
            (kv_lora + qk_rope) * bytes,
            heads * (qk_nope + qk_rope + v_head) * bytes,
            "(kv_lora_rank+qk_rope_head_dim)*bytes（MLA 潜压缩 KV）",
        )
    } else {
        (
            2 * kv_heads * head_dim * bytes,
            2 * heads * head_dim * bytes,
            "2*kv_heads*head_dim*bytes_per_element",
        )
    };

    let mut out = vec![
        readout("embedding_params", embedding as f64, "vocab_size*hidden"),
        readout("lm_head_params", lm_head as f64, "tie_embeddings ? 0 : vocab_size*hidden"),
        readout("dense_layers", dense_layers as f64, "layers - moe_layers"),
        readout("moe_layers", moe_layers as f64, "moe_layers_enum 索引数 或 layers-first_k_dense_replace"),
        readout("full_attention_layers", n_full as f64, "layer_types full_attention 数（无 layer_types 则 layers-linear）"),
        readout("sliding_attention_layers", n_sliding as f64, "layer_types sliding_attention 数（头数可异构，见 sliding_attention_params_per_block）"),
        readout("linear_attention_layers", n_linear as f64, "layer_types linear_attention / linear_attn_config.kda_layers"),
        readout("attention_params_per_block", attn as f64, if is_mla { "MLA 全注意力层：q_a/q_b+kv_a/kv_b+o+潜向量norm" } else { "全注意力层：(heads+2*kv_heads)*head_dim*hidden + hidden*heads*head_dim + QK-norm + 头级门" }),
        readout("dense_ffn_params_per_block", dense_ffn as f64, "ffn_matrices*intermediate_size*hidden"),
        readout("ffn_params_per_block_total", routed_total as f64, "experts*ffn_matrices*moe_intermediate_size*hidden（无 MoE 则 dense FFN）"),
        readout("ffn_params_per_block_active", (routed_active + shared_total) as f64, "top_k*ffn_per_expert + 共享专家（恒激活）"),
        readout("shared_expert_params_per_block", shared_total as f64, "ffn_matrices*shared_expert_width*hidden"),
        readout("ffn_intermediate_size", intermediate as f64, "intermediate_size（dense / 共享）"),
        readout("expert_intermediate_size", expert_width as f64, "moe_intermediate_size（路由专家宽，缺省=intermediate_size）"),
        readout("gqa_group_size", (heads / kv_heads) as f64, "heads / kv_heads"),
        readout("kv_heads", kv_heads as f64, "num_key_value_heads / num_attention_groups"),
        readout("kv_cache_bytes_per_token_layer", kv_cache as f64, kv_formula),
        readout("mha_cache_bytes_per_token_layer", mha_cache as f64, if is_mla { "heads*(qk_nope+qk_rope+v_head)*bytes（MLA 未压缩参照）" } else { "2*heads*head_dim*bytes_per_element" }),
        readout("kv_compression_ratio", kv_cache as f64 / mha_cache as f64, "kv_cache / mha_cache（相对未压缩 KV）"),
    ];
    if fully_modeled {
        out.push(readout("total_params", computable_total as f64, "total_attn + total_ffn + layers*2*hidden + hidden + embedding + lm_head"));
        out.push(readout("active_params", computable_active as f64, "激活参数（top_k 路由专家 + 共享 + dense 层 + 嵌入）"));
        out.push(readout("transformer_params", computable_transformer as f64, "total_attn + total_ffn + norms + final_norm"));
        out.push(readout("active_transformer_params", active_transformer as f64, "激活 transformer（不含嵌入，块代数求值）"));
    } else {
        // 含未建模模块（KDA 线性 / 稀疏索引器 / engram 等）：total 标 undetermined，只给可算子集（下界）。
        out.push(readout("computable_params_subset", computable_total as f64, "可算子集（基础注意力+FFN+嵌入，排除未建模模块参数）；total_params=undetermined"));
        out.push(readout("computable_active_subset", computable_active as f64, "可算激活子集（排除未建模模块）"));
    }
    if let Some(w) = meta.sliding_window {
        out.push(readout("sliding_window", w as f64, "sliding_window（滑窗宽度，仅改 KV cache 行为不改参数）"));
    }
    if n_sliding > 0 {
        out.push(readout("sliding_attention_params_per_block", sliding_attn as f64, "滑窗层注意力参数（头数=sliding_num_heads，Step 异构 full≠sliding；缺省同 full）"));
        if let Some(sh) = meta.sliding_num_heads {
            out.push(readout("sliding_attention_heads", sh as f64, "attention_other_setting.num_attention_heads（滑窗层异构头数）"));
        }
    }
    if n_linear > 0 && meta.linear_attention_modeled {
        let linear_formula = if meta.kda_num_heads.is_some() && meta.kda_head_dim.is_some() {
            "KDA：3*qkvd*hidden+conv1d+低秩门(f_a/f_b/g_a/g_b)+out_proj+norm+A_log/dt_bias/beta"
        } else {
            "Gated DeltaNet：in_proj_qkv/z/a/b+conv1d+out_proj+norm+A_log/dt_bias"
        };
        out.push(readout("linear_attention_params_per_block", linear_attn as f64, linear_formula));
    }
    if meta.hybrid_mixer_modeled {
        out.push(readout("mamba_layers", meta.hybrid_mamba_layers as f64, "hybrid_override_pattern 'M'"));
        out.push(readout("hybrid_attention_layers", meta.hybrid_attn_layers as f64, "hybrid_override_pattern '*'"));
        out.push(readout("hybrid_mlp_layers", meta.hybrid_mlp_layers as f64, "hybrid_override_pattern '-'"));
        out.push(readout("mamba_params_per_block", mamba_layer_params(hidden, meta) as f64, "Mamba-2：in_proj+conv1d+A_log/D/dt_bias+norm+out_proj"));
    }
    if let Some(h) = meta.index_n_heads {
        out.push(readout("sparse_indexer_n_heads", h as f64, "DSA/QSA 稀疏注意力索引器头数（index_n_heads/indexer_n_heads）"));
        // 特征未声明 ⇒ 不出该行读数（缺事实不补 0）。
        if let Some(v) = meta.index_head_dim {
            out.push(readout("sparse_indexer_head_dim", v as f64, "索引器头维"));
        }
        if let Some(v) = meta.index_topk {
            out.push(readout("sparse_indexer_topk", v as f64, "索引器 top-k 选择块数"));
        }
        if meta.indexer_modeled {
            let f = if meta.dsa_indexer_modeled {
                "DSA：wq_b(nh*hd×q_lora)+wk(hd×hidden)+weights_proj(nh×hidden)+k_norm(2*hd)；FP8 scale 不计"
            } else {
                "sparse_gqa：q(nh*proxy×hidden)+k/z(proxy×hidden)+w(nh×hidden)+q_norm(proxy)+k_norm(2*proxy)+ssmax_s(nh*groups)"
            };
            out.push(readout("sparse_indexer_params_per_block", indexer_per_block as f64, f));
        }
    }
    if meta.mtp_layers > 0 {
        out.push(readout("mtp_layers", meta.mtp_layers as f64, "MTP 多 token 预测层（独立模块，不计入语言模型 total_params）"));
    }
    if let Some(moe) = moe_spec {
        out.push(readout("moe_experts", moe.experts as f64, "n_routed_experts / num_experts / num_local_experts"));
        out.push(readout("moe_top_k", moe.top_k as f64, "num_experts_per_tok"));
        out.push(readout("moe_active_fraction", top_k as f64 / experts as f64, "top_k / experts（路由专家激活占比）"));
        out.push(readout("moe_router_params_per_block", router as f64, "hidden*experts + (router_bias ? experts : 0)"));
        out.push(readout("n_shared_experts", meta.n_shared_experts as f64, "n_shared_experts（恒激活共享专家）"));
    }
    if is_mla {
        if let Some(v) = meta.kv_lora_rank {
            out.push(readout("kv_lora_rank", v as f64, "kv_lora_rank（MLA 潜压缩 KV 秩）"));
        }
        let q_lora_rank = match meta.q_lora_rank {
            Some(v) => v as f64,
            None => 0.0,
        };
        out.push(readout("q_lora_rank", q_lora_rank, "q_lora_rank（0 = q_proj 直投）"));
    }
    if let Some(theta) = meta.rope_theta {
        out.push(readout("rope_theta", theta, "rope_theta（RoPE 基）"));
        let rope_dim = if is_mla { meta.qk_rope_head_dim.unwrap_or(head_dim) } else { head_dim };
        out.push(readout(
            "rope_lowest_frequency",
            theta.powf(-((rope_dim - 2) as f64) / rope_dim as f64),
            "theta^(-(d-2)/d)（最低旋转频率；MLA 用解耦 RoPE 维）",
        ));
    }
    out
}
