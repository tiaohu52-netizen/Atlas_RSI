use atlas_foundry::{Architecture, BlockSpec, MoeSpec};
use serde_json::{Map, Value};

use crate::rsi::env::RsiError;

use super::topology_meta::TopologyMeta;

/// 从 config 取第一个非空字段（不猜）。
fn get<'a>(config: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|key| config.get(*key).filter(|v| !v.is_null()))
}

fn get_u64(config: &Map<String, Value>, keys: &[&str]) -> Option<u64> {
    get(config, keys).and_then(Value::as_u64)
}

fn get_f64(config: &Map<String, Value>, keys: &[&str]) -> Option<f64> {
    get(config, keys).and_then(Value::as_f64)
}

fn get_str(config: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    get(config, keys).and_then(Value::as_str).map(String::from)
}

fn get_bool(config: &Map<String, Value>, keys: &[&str]) -> Option<bool> {
    get(config, keys).and_then(Value::as_bool)
}

/// HF config → model_spec 架构拓扑。核心轴必填，缺即报错（不猜、不填默认值冒充真实）。
pub fn import_topology(
    config: &Map<String, Value>,
    bytes_per_element: u64,
) -> Result<(Architecture, TopologyMeta), RsiError> {
    // 多模态壳（Qwen3.5/3.8、Step-VL、Kimi-K3）：语言拓扑在嵌套 text_config 里，解包它。
    let config = match config.get("text_config") {
        Some(Value::Object(tc)) => tc,
        _ => config,
    };
    let hidden = get_u64(config, &["hidden_size", "d_model", "n_embd"])
        .ok_or_else(|| RsiError::Invalid("config 缺 hidden_size".into()))?;
    let heads = get_u64(config, &["num_attention_heads", "n_head", "num_heads"])
        .ok_or_else(|| RsiError::Invalid("config 缺 num_attention_heads".into()))?;
    let layers = get_u64(config, &["num_hidden_layers", "n_layer", "num_layers"])
        .or_else(|| config.get("hybrid_override_pattern").and_then(Value::as_str).map(|s| s.len() as u64))
        .or_else(|| config.get("hybrid_override_pattern").and_then(Value::as_array).map(|a| a.len() as u64))
        .or_else(|| config.get("layers_block_type").and_then(Value::as_array).map(|a| a.len() as u64))
        .or_else(|| config.get("layer_types").and_then(Value::as_array).map(|a| a.len() as u64))
        .ok_or_else(|| RsiError::Invalid("config 缺 num_hidden_layers".into()))?;
    // moe_intermediate_size 可能是逐层数组（Hunyuan）：取首元素（均匀宽）。
    let moe_intermediate_size = get_u64(config, &["moe_intermediate_size"]).or_else(|| {
        config.get("moe_intermediate_size").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_u64)
    });
    // 纯 MoE（Qwen3.6）无 intermediate_size：回退到专家宽（dense 层数为 0 时不影响计数）。
    let intermediate = get_u64(config, &["intermediate_size"])
        .or(moe_intermediate_size)
        .ok_or_else(|| RsiError::Invalid("config 缺 intermediate_size / moe_intermediate_size".into()))?;
    // 激活：显式 hidden_act/activation/hidden_activation（gemma）/mlp_hidden_act（Nemotron）；
    // Step 系无声明但 swiglu_limits 是 SwiGLU 证据。
    let activation = get_str(config, &["hidden_act", "activation", "hidden_activation", "mlp_hidden_act"])
        .or_else(|| {
            if config.get("swiglu_limits").is_some() || config.get("swiglu_limits_shared").is_some() {
                Some("silu".into())
            } else {
                None
            }
        })
        .ok_or_else(|| RsiError::Invalid("config 缺 hidden_act（且无 swiglu_limits 证据）".into()))?;
    let vocab = get_u64(config, &["vocab_size"])
        .ok_or_else(|| RsiError::Invalid("config 缺 vocab_size".into()))?;
    if heads == 0 || hidden == 0 || layers == 0 {
        return Err(RsiError::Invalid("hidden_size / heads / layers 必须为正".into()));
    }
    // MLA 检测提前：MLA 头维由 qk_nope/qk_rope/v_head 定义，≠ hidden/heads，不适用整除校验。
    let kv_lora_rank = get_u64(config, &["kv_lora_rank"]);
    let qk_nope_head_dim = get_u64(config, &["qk_nope_head_dim"]);
    let qk_rope_head_dim = get_u64(config, &["qk_rope_head_dim"]);
    let is_mla = kv_lora_rank.is_some();
    let explicit_head_dim = get_u64(config, &["head_dim", "attention_head_dim"]);
    let head_dim = explicit_head_dim.unwrap_or_else(|| {
        if is_mla {
            (match qk_nope_head_dim { Some(v) => v, None => 0 }) + (match qk_rope_head_dim { Some(v) => v, None => 0 })
        } else {
            hidden / heads
        }
    });
    // 仅非 MLA 且头维由 hidden/heads 派生时才要求整除；显式 head_dim（Qwen3 / GLM / GPT-OSS）
    // 允许 hidden 不被 heads 整除（q_proj 输出 = heads*head_dim ≠ hidden）。
    if !is_mla && explicit_head_dim.is_none() && hidden % heads != 0 {
        return Err(RsiError::Invalid(format!(
            "hidden_size={hidden} 不能被 heads={heads} 整除（head_dim 非整数）"
        )));
    }
    // kv_heads：显式 num_key_value_heads，或 Step 的 num_attention_groups（直接=KV 头数，
    // 权威形状证实 Step-3.5 k_proj[1024,4096]=8*128 → kv=8=num_attention_groups，非 heads/groups）。
    let kv_heads = get_u64(config, &["num_key_value_heads", "n_kv_heads", "num_kv_heads"])
        .or_else(|| {
            get_u64(config, &["num_attention_groups"]).map(|g| if g == 0 { heads } else { g })
        })
        .unwrap_or(heads);
    if kv_heads == 0 || heads % kv_heads != 0 {
        return Err(RsiError::Invalid(format!(
            "heads={heads} 不能被 kv_heads={kv_heads} 整除（GQA 组大小非整数）"
        )));
    }
    // MLA（多头潜注意力，DeepSeek / Kimi）：kv_lora_rank / qk_nope / qk_rope / is_mla 已在上方检测。
    let q_lora_rank = get_u64(config, &["q_lora_rank"]);
    let v_head_dim = get_u64(config, &["v_head_dim"]);
    if is_mla && (qk_nope_head_dim.is_none() || qk_rope_head_dim.is_none() || v_head_dim.is_none()) {
        return Err(RsiError::Invalid(
            "MLA（kv_lora_rank）须同时声明 qk_nope_head_dim / qk_rope_head_dim / v_head_dim".into(),
        ));
    }
    let attention_kind = if is_mla {
        "mla"
    } else if kv_heads == 1 {
        "mqa"
    } else if kv_heads < heads {
        "gqa"
    } else {
        "mha"
    };
    let norm_kind = if get(config, &["rms_norm_eps"]).is_some() {
        "rmsnorm"
    } else if get(config, &["layer_norm_eps", "layer_norm_epsilon"]).is_some() {
        "layernorm"
    } else {
        "rmsnorm"
    };
    let norm_placement = get_str(config, &["norm_placement"]).unwrap_or_else(|| "pre".into());
    // 显式结构默认（discipline 裁定）：config 未声明上下文长度 ⇒ 记 0（无此声明），非静默兜底。
    let ctx_len = match get_u64(config, &["max_position_embeddings", "n_positions", "max_seq_len"]) {
        Some(v) => v,
        None => 0,
    };
    let tie_embeddings = get_bool(config, &["tie_word_embeddings", "tie_embeddings"]).unwrap_or(false);
    let rope_theta = get_f64(config, &["rope_theta", "rotary_emb_base"]);

    let experts = get_u64(config, &["n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts"]);
        // 显式结构默认（discipline 裁定）：config 未声明该特征 ⇒ 记 0（无此特征），是架构事实，非静默兜底。
    let first_k_dense_replace = match get_u64(config, &["first_k_dense_replace", "moe_layer_start_index"]) { Some(v) => v, None => 0 };
    let n_shared_experts = match get_u64(config, &["n_shared_experts", "num_shared_experts", "moe_num_shared_experts"]) { Some(v) => v, None => 0 };
    let shared_expert_width = get_u64(config, &["share_expert_dim", "shared_expert_intermediate_size", "shared_intermediate_size"]);
    // sigmoid / noaux_tc 路由带 e_score_correction_bias（每专家一个标量）。
    let router_bias = get_str(config, &["scoring_func"]).as_deref() == Some("sigmoid")
        || get_str(config, &["topk_method"]).as_deref() == Some("noaux_tc")
        || get_str(config, &["moe_router_activation"]).as_deref() == Some("sigmoid")
        || get_str(config, &["moe_router_activation_func"]).as_deref() == Some("sigmoid")
        || get_bool(config, &["use_moe_router_bias"]).unwrap_or(false)
        || get_bool(config, &["moe_use_aux_free"]).unwrap_or(false);
    let moe = match experts {
        Some(experts) if experts > 0 => {
            // 优先专用键；通用 top_k 最后（Kimi 同时有 num_experts_per_token=16 与无关 top_k=50）。
            // moe_topk 可能是逐层数组（Hunyuan）：取首元素。
            let top_k = get_u64(config, &["num_experts_per_tok", "num_experts_per_token", "moe_top_k", "moe_topk", "moe_k", "top_k"])
                .or_else(|| config.get("moe_topk").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_u64))
                .ok_or_else(|| RsiError::Invalid("有专家数但缺 num_experts_per_tok".into()))?;
            if top_k == 0 || top_k > experts {
                return Err(RsiError::Invalid(format!(
                    "top_k={top_k} 必须在 1..=experts={experts}"
                )));
            }
            Some(MoeSpec { experts, top_k, route_bias: router_bias })
        }
        _ => None,
    };
    if first_k_dense_replace > layers {
        return Err(RsiError::Invalid(format!(
            "first_k_dense_replace={first_k_dense_replace} 超过层数 {layers}"
        )));
    }
    // 显式 MoE 层索引集（Step 的 moe_layers_enum / moe_layer_list）。
    let moe_layer_indices: Option<Vec<u64>> = match config.get("moe_layer_list") {
        Some(Value::Array(a)) => Some(a.iter().filter_map(Value::as_u64).collect()),
        _ => match config.get("moe_layers_enum") {
            Some(Value::String(s)) => Some(s.split(',').filter_map(|x| x.trim().parse::<u64>().ok()).collect()),
            Some(Value::Array(a)) => Some(a.iter().filter_map(Value::as_u64).collect()),
            _ => None,
        },
    };
    let is_moe_layer = |i: u64| -> bool {
        if moe.is_none() { return false; }
        match &moe_layer_indices {
            Some(idx) => idx.contains(&i),
            None => i >= first_k_dense_replace,
        }
    };

    // 混合注意力层分类（2026）：layer_types（Qwen3.5/Step）或 linear_attn_config（Kimi KDA）。
    let mut n_linear = 0u64;
    let mut n_sliding = 0u64;
    let mut has_layer_types = false;
    let mut linear_layers: Vec<u64> = Vec::new();
    if let Some(Value::Array(lt)) = config.get("layer_types") {
        has_layer_types = true;
        for (i, v) in lt.iter().enumerate() {
            // layer_types 可能追加 MTP 层（Step-3.5 共 48 项=45 LM+3 MTP）；只计 LM 层（i<layers）。
            if i as u64 >= layers { break; }
            match v.as_str() {
                Some("linear_attention") => { n_linear += 1; linear_layers.push(i as u64); }
                Some("sliding_attention") => n_sliding += 1,
                _ => {}
            }
        }
    }
    if let Some(Value::Object(lac)) = config.get("linear_attn_config") {
        if let Some(Value::Array(kda)) = lac.get("kda_layers") {
            n_linear = kda.len() as u64;
            linear_layers = kda.iter().filter_map(Value::as_u64).collect();
        }
    }
    if n_linear > layers {
        return Err(RsiError::Invalid(format!("线性层数 {n_linear} 超过总层数 {layers}")));
    }
    let n_sliding = n_sliding.min(layers);
    // 全注意力层数：有 layer_types 时 = 总层 - 线性 - 滑窗（Step full=12/sliding=33 异构）；
    // 无 layer_types 时 = 总层 - 线性（Kimi/KDA 或纯全注意力）。
    let n_full = if has_layer_types { layers - n_linear - n_sliding } else { layers - n_linear };
    // 滑窗层异构头数（Step attention_other_setting.num_attention_heads，权威形状 full=64/sliding=96）。
    let sliding_num_heads = config.get("attention_other_setting")
        .and_then(|v| v.get("num_attention_heads")).and_then(Value::as_u64);
    let linear_num_key_heads = get_u64(config, &["linear_num_key_heads"]);
    let linear_num_value_heads = get_u64(config, &["linear_num_value_heads"]);
    let linear_key_head_dim = get_u64(config, &["linear_key_head_dim"]);
    let linear_value_head_dim = get_u64(config, &["linear_value_head_dim"]);
    let linear_conv_kernel_dim = get_u64(config, &["linear_conv_kernel_dim"])
        .or_else(|| config.get("linear_attn_config").and_then(|v| v.get("short_conv_kernel_size")).and_then(Value::as_u64));
    let kda_num_heads = config.get("linear_attn_config").and_then(|v| v.get("num_heads")).and_then(Value::as_u64);
    let kda_head_dim = config.get("linear_attn_config").and_then(|v| v.get("head_dim")).and_then(Value::as_u64);
    let kda_full_rank_gate = config.get("linear_attn_config").and_then(|v| v.get("use_full_rank_gate")).and_then(Value::as_bool).unwrap_or(false);
    let sliding_window = get_u64(config, &["sliding_window"]);
    let attn_output_gate = get_bool(config, &["attn_output_gate"]).unwrap_or(false);
    let use_qk_norm = get_bool(config, &["use_qk_norm"]).unwrap_or(false);
    let has_head_wise_gate = get_bool(config, &["use_head_wise_attn_gate"]).unwrap_or(false);
    let has_attn_gate_scalar = get(config, &["gate_attn_act_mode"]).is_some();
    let has_mamba = config.get("hybrid_override_pattern").is_some()
        || config.get("mamba_d_conv").is_some()
        || config.get("mamba_num_heads").is_some()
        || config.get("mamba_config").is_some()
        || config.get("layers_block_type").and_then(Value::as_array)
            .map(|a| a.iter().any(|v| v.as_str() == Some("mamba"))).unwrap_or(false);
    // Nemotron-H mixer 块：hybrid_override_pattern 逐字符标层型（M=Mamba-2 / *=attention / -=MLP-only），
    // 权威 shard 形状验证（层0=72,749,392 Mamba / 层7=31,457,280 attention / 层5=75,497,472 MLP，
    // 每层 1 个 norm）。Mamba-2：d_inner=nh*hd、conv_dim=d_inner+2*ngroups*d_state、
    // in_proj=2*d_inner+2*ngroups*d_state+nh。建模需 nh/hd/d_state/n_groups 全声明（否则保持缺口）。
    let (hybrid_mamba_layers, hybrid_attn_layers, hybrid_mlp_layers) =
        if let Some(Value::String(pat)) = config.get("hybrid_override_pattern") {
            (pat.matches('M').count() as u64, pat.matches('*').count() as u64, pat.matches('-').count() as u64)
        } else { (0, 0, 0) };
    let mamba_num_heads = get_u64(config, &["mamba_num_heads", "mamba_n_heads"]);
    let mamba_head_dim = get_u64(config, &["mamba_head_dim"]);
    let mamba_d_state = get_u64(config, &["ssm_state_size", "mamba_d_state"]);
    let mamba_n_groups = get_u64(config, &["n_groups", "mamba_n_groups"]);
    let mamba_d_conv = get_u64(config, &["mamba_d_conv"]);
    // 仅纯 Nemotron-H mixer（层型全为 M/*/-）可建模；含 'E'（Nemotron-3 MoE 层）或其它层型 → 结构不同不建模。
    let pure_hybrid = config.get("hybrid_override_pattern").and_then(Value::as_str)
        .map(|p| !p.is_empty() && p.chars().all(|c| c == 'M' || c == '*' || c == '-')).unwrap_or(false);
    let hybrid_mixer_modeled = pure_hybrid && hybrid_mamba_layers > 0
        && mamba_num_heads.is_some() && mamba_head_dim.is_some()
        && mamba_d_state.is_some() && mamba_n_groups.is_some();
    let cla_share_factor = get_u64(config, &["cla_share_factor"]).unwrap_or(1);
    let mut index_n_heads = get_u64(config, &["index_n_heads", "indexer_n_heads"]);
    let mut index_head_dim = get_u64(config, &["index_head_dim", "indexer_head_dim"]);
    let mut index_topk = get_u64(config, &["index_topk", "indexer_budget"]);
    // Step-5 sparse_gqa 索引器（sparse_config）：proxy_dim=索引器头维，sparse_indexer_num_heads=头数，
    // num_provider_groups=ssmax_s 分组。权威形状证实 q[nh*proxy,hidden]/k[proxy,hidden]/z[proxy,hidden]
    // /w[nh,hidden]/q_norm[proxy]/k_norm[proxy]*2/ssmax_s[nh*groups]。
    let sparse_cfg = config.get("sparse_config");
    let indexer_provider_groups = sparse_cfg.and_then(|v| v.get("num_provider_groups")).and_then(Value::as_u64);
    let sparse_gqa_indexer_modeled = sparse_cfg
        .and_then(|v| v.get("attention_impl")).and_then(Value::as_str) == Some("sparse_gqa")
        && sparse_cfg.and_then(|v| v.get("enabled")).and_then(Value::as_bool).unwrap_or(false)
        && sparse_cfg.and_then(|v| v.get("proxy_dim")).and_then(Value::as_u64).is_some()
        && sparse_cfg.and_then(|v| v.get("sparse_indexer_num_heads")).and_then(Value::as_u64).is_some();
    if sparse_gqa_indexer_modeled {
        let sc = sparse_cfg.unwrap();
        index_n_heads = sc.get("sparse_indexer_num_heads").and_then(Value::as_u64);
        index_head_dim = sc.get("proxy_dim").and_then(Value::as_u64);
        index_topk = sc.get("topk").and_then(Value::as_u64);
    }
    // DSA 索引器可建模判别（**结构签名，不用 model_type 名**）：wq_b 从 q_lora 潜向量、wk/weights_proj
    // 从 hidden、k_norm 的索引器，作用全注意力层（权威 shard 头部验证：V3.2/GLM-5 层0 逐位）。
    // 排除项全按结构事实：indexer_types（共享/融合实现）、expert_dtype=fp4（V4 家族结构不同）。
    let fp4_expert = config.get("expert_dtype").and_then(Value::as_str) == Some("fp4");
    let dsa_indexer_modeled = index_n_heads.is_some() && index_head_dim.is_some()
        && q_lora_rank.is_some() && config.get("indexer_types").is_none() && !fp4_expert;
    let indexer_modeled = dsa_indexer_modeled || sparse_gqa_indexer_modeled;
    let has_engram = get(config, &["engram_vocab_size"]).is_some();
    let has_dspark = get(config, &["dspark_n_routed_experts"]).is_some();
    let has_ngram = get(config, &["ngram_vocab_size_base"]).is_some();
    let has_ple = get(config, &["ple_conv_kernel_size"]).is_some();
    // Hyper-Connections（DeepSeek-V4 `hc_eps` 等）：跨子层混合/注入权重是真参数贡献，未建模 → 缺口。
    let has_hyper_connections = get(config, &["hc_eps"]).is_some()
        || get(config, &["hyper_connection_mixer"]).is_some()
        || get(config, &["use_hyper_connections"]).is_some();
        // 显式结构默认（discipline 裁定）：config 未声明该特征 ⇒ 记 0（无此特征），是架构事实，非静默兜底。
    let mtp_layers = match get_u64(config, &["mtp_num_hidden_layers", "num_nextn_predict_layers", "num_mtp_modules", "mtp_transformer_layers"]) { Some(v) => v, None => 0 };
    // Gated DeltaNet（Qwen3.5/3.6/3.8）线性层参数已由权威 safetensors 形状验证可建模；
    // KDA（Kimi，linear_attn_config 无 linear_num_*_heads）结构不同 → 仍未建模（undetermined）。
    let gated_deltanet = linear_num_key_heads.is_some()
        && linear_num_value_heads.is_some()
        && linear_key_head_dim.is_some()
        && linear_value_head_dim.is_some();
    // KDA 低秩门变体（Kimi-Linear，权威形状验证）；全秩门（Kimi-K3 use_full_rank_gate）结构不同仍未建模。
    let kda_lowrank = kda_num_heads.is_some() && kda_head_dim.is_some() && !kda_full_rank_gate;
    let linear_attention_modeled = n_linear == 0 || gated_deltanet || kda_lowrank;

    let mlp_ratio = intermediate as f64 / hidden as f64;
    let expert_width = moe_intermediate_size.unwrap_or(intermediate);
    let expert_ratio = expert_width as f64 / hidden as f64;

    // 异构层：注意力种类（linear / full）× FFN 种类（dense / MoE）两轴独立。
    let base_block = BlockSpec {
        kind: "dense".into(),
        d_model: hidden,
        heads,
        kv_heads: Some(kv_heads),
        norm_kind: norm_kind.into(),
        norm_placement: norm_placement.clone(),
        attention_kind: attention_kind.into(),
        activation: activation.clone(),
        mlp_ratio,
        moe: None,
        ssm: None,
    };
    let blocks = (0..layers)
        .map(|i| {
            let mut b = base_block.clone();
            if linear_layers.contains(&i) {
                b.attention_kind = "linear".into();
            }
            if is_moe_layer(i) {
                b.kind = "moe".into();
                b.mlp_ratio = expert_ratio;
                b.moe = moe.clone();
            }
            b
        })
        .collect();
    let architecture = Architecture {
        blocks,
        vocab_size: vocab,
        ctx_len,
        tie_embeddings,
        lm_head_bias: get_bool(config, &["lm_head_bias"]).unwrap_or(false),
    };
    let meta = TopologyMeta {
        head_dim,
        intermediate_size: intermediate,
        rope_theta,
        bytes_per_element,
        moe_intermediate_size,
        first_k_dense_replace,
        n_shared_experts,
        router_bias,
        kv_lora_rank,
        q_lora_rank,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        n_full_attention_layers: n_full,
        n_sliding_attention_layers: n_sliding,
        sliding_num_heads,
        n_linear_attention_layers: n_linear,
        sliding_window,
        full_attention_kind: attention_kind.into(),
        linear_num_key_heads,
        linear_num_value_heads,
        linear_key_head_dim,
        linear_value_head_dim,
        linear_conv_kernel_dim,
        kda_num_heads,
        kda_head_dim,
        kda_full_rank_gate,
        moe_layer_indices,
        shared_expert_width,
        linear_attention_modeled,
        attn_output_gate,
        use_qk_norm,
        has_head_wise_gate,
        has_attn_gate_scalar,
        has_mamba,
        hybrid_mixer_modeled,
        mamba_num_heads,
        mamba_head_dim,
        mamba_d_state,
        mamba_n_groups,
        mamba_d_conv,
        hybrid_mamba_layers,
        hybrid_attn_layers,
        hybrid_mlp_layers,
        cla_share_factor,
        index_n_heads,
        index_head_dim,
        index_topk,
        dsa_indexer_modeled,
        sparse_gqa_indexer_modeled,
        indexer_provider_groups,
        indexer_modeled,
        has_engram,
        has_dspark,
        has_ngram,
        has_ple,
        has_hyper_connections,
        mtp_layers,
    };
    Ok((architecture, meta))
}
