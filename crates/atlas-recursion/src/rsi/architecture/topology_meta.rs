use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 拓扑派生元数据（不在 model_spec 里、但结构读数需要的轴）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TopologyMeta {
    /// 头维（显式 head_dim 或 hidden / heads）。
    pub head_dim: u64,
    /// dense / 共享 FFN 中间维（`intermediate_size`）。
    pub intermediate_size: u64,
    /// RoPE 基（缺省 None）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f64>,
    /// 每元素字节。
    pub bytes_per_element: u64,
    /// MoE 路由专家 FFN 中间维（`moe_intermediate_size`；None → 用 intermediate_size）。
    /// 新模型（Qwen3-MoE / GLM / DeepSeek / Kimi）专家宽度 ≠ dense intermediate_size。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_intermediate_size: Option<u64>,
    /// 前 K 层为 dense FFN，其余为 MoE（`first_k_dense_replace`；缺省 0）。
    #[serde(default)]
    pub first_k_dense_replace: u64,
    /// 共享专家数（`n_shared_experts`，恒激活；缺省 0）。共享 FFN 宽 = 专家宽 × 共享数。
    #[serde(default)]
    pub n_shared_experts: u64,
    /// 路由器偏置（`e_score_correction_bias`，sigmoid / noaux_tc 路由有；缺省 false）。
    #[serde(default)]
    pub router_bias: bool,
    /// MLA 潜压缩 KV 秩（`kv_lora_rank`；Some → 多头潜注意力，KV cache 走潜向量）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_lora_rank: Option<u64>,
    /// MLA 潜压缩 Q 秩（`q_lora_rank`；None → q_proj 直投，无 q_a/q_b 分解）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_lora_rank: Option<u64>,
    /// MLA 每头非旋转 QK 维（`qk_nope_head_dim`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qk_nope_head_dim: Option<u64>,
    /// MLA 每头旋转 QK 维（`qk_rope_head_dim`，解耦 RoPE 键）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qk_rope_head_dim: Option<u64>,
    /// MLA 每头 V 维（`v_head_dim`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v_head_dim: Option<u64>,
    /// 全注意力层数（softmax full / MLA；混合模型里非线性、非滑窗的那些层）。
    #[serde(default)]
    pub n_full_attention_layers: u64,
    /// 滑窗 softmax 层数（独立计数；头数可与 full 不同，见 sliding_num_heads）。
    #[serde(default)]
    pub n_sliding_attention_layers: u64,
    /// 滑窗层注意力头数（Step `attention_other_setting.num_attention_heads`；异构头数，
    /// 权威形状证实 Step-3.5 full=64 / sliding=96）。缺省 None → 滑窗头数同 full。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_num_heads: Option<u64>,
    /// 线性注意力层数（Gated DeltaNet / KDA；2026 混合架构新轴）。
    #[serde(default)]
    pub n_linear_attention_layers: u64,
    /// 滑窗宽度（`sliding_window`；缺省 None）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_window: Option<u64>,
    /// 全注意力层的注意力种类（"mla" / "gqa" / "mha" / "mqa"）。
    #[serde(default = "default_full_attn_kind")]
    pub full_attention_kind: String,
    /// 线性注意力 key 头数（`linear_num_key_heads`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_num_key_heads: Option<u64>,
    /// 线性注意力 value 头数（`linear_num_value_heads`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_num_value_heads: Option<u64>,
    /// 线性注意力 key 头维（`linear_key_head_dim`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_key_head_dim: Option<u64>,
    /// 线性注意力 value 头维（`linear_value_head_dim`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_value_head_dim: Option<u64>,
    /// 线性注意力短卷积核宽（`linear_conv_kernel_dim` / `short_conv_kernel_size`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_conv_kernel_dim: Option<u64>,
    /// KDA 头数（`linear_attn_config.num_heads`；Kimi Delta Attention）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kda_num_heads: Option<u64>,
    /// KDA 头维（`linear_attn_config.head_dim`，亦低秩门秩）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kda_head_dim: Option<u64>,
    /// KDA 全秩门（`linear_attn_config.use_full_rank_gate`，Kimi-K3；改变门投影结构）。
    #[serde(default)]
    pub kda_full_rank_gate: bool,
    /// 显式 MoE 层索引集（`moe_layers_enum` / `moe_layer_list`；None → 用 first_k_dense_replace）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_layer_indices: Option<Vec<u64>>,
    /// 共享专家 FFN 宽（`share_expert_dim` / `shared_expert_intermediate_size`；None → 专家宽×共享数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_expert_width: Option<u64>,
    /// 线性注意力层参数是否已建模（false → total_params 标 undetermined，不编造）。
    #[serde(default)]
    pub linear_attention_modeled: bool,
    /// 全注意力输出门（`attn_output_gate`，Qwen3.5 门控注意力：q_proj 含 q+gate 双份 + QK-norm）。
    #[serde(default)]
    pub attn_output_gate: bool,
    /// QK-norm（`use_qk_norm`，每头 q/k RMSNorm，加 2*head_dim/层）。
    #[serde(default)]
    pub use_qk_norm: bool,
    /// 头级注意力门（Step `use_head_wise_attn_gate`，g_proj=heads×hidden，已建模）。
    #[serde(default)]
    pub has_head_wise_gate: bool,
    /// 每头标量注意力门（Spark `gate_attn_act_mode`，g_proj=heads×hidden，已建模）。
    #[serde(default)]
    pub has_attn_gate_scalar: bool,
    /// Mamba/SSM 混合层（Nemotron-H `hybrid_override_pattern` / Jamba `mamba_d_conv`）。
    #[serde(default)]
    pub has_mamba: bool,
    /// Mamba-2 已建模（Nemotron-H mixer 块：24 Mamba / 4 attention / 24 MLP，权威 shard 形状验证）。
    #[serde(default)]
    pub hybrid_mixer_modeled: bool,
    /// Mamba-2 头数（`mamba_num_heads`；d_inner = mamba_num_heads * mamba_head_dim）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mamba_num_heads: Option<u64>,
    /// Mamba-2 头维（`mamba_head_dim`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mamba_head_dim: Option<u64>,
    /// Mamba-2 状态维（`ssm_state_size`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mamba_d_state: Option<u64>,
    /// Mamba-2 B/C 分组数（`n_groups`；conv_dim=d_inner+2*ngroups*d_state）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mamba_n_groups: Option<u64>,
    /// Mamba-2 卷积核宽（`mamba_d_conv`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mamba_d_conv: Option<u64>,
    /// hybrid_override_pattern 中 Mamba 层数（'M'）。
    #[serde(default)]
    pub hybrid_mamba_layers: u64,
    /// hybrid_override_pattern 中 attention 层数（'*'）。
    #[serde(default)]
    pub hybrid_attn_layers: u64,
    /// hybrid_override_pattern 中 MLP-only 层数（'-'）。
    #[serde(default)]
    pub hybrid_mlp_layers: u64,
    /// 跨层注意力共享因子（Hunyuan `cla_share_factor`>1 → KV 跨层共享；未建模）。
    #[serde(default)]
    pub cla_share_factor: u64,
    /// 稀疏注意力索引器（DSA `index_n_heads` / QSA `indexer_n_heads`；未建模 → total undetermined）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_n_heads: Option<u64>,
    /// 索引器头维（`index_head_dim` / `indexer_head_dim`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_head_dim: Option<u64>,
    /// 索引器 top-k（`index_topk` / `indexer_budget`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_topk: Option<u64>,
    /// DSA 索引器已建模（DeepSeek-V3.2 权威 safetensors 形状验证：wq_b 从 q_lora 潜向量、
    /// wk/weights_proj 从 hidden、k_norm；仅 deepseek_v32 签名，GLM/QSA 异构实现仍未建模）。
    #[serde(default)]
    pub dsa_indexer_modeled: bool,
    /// Step-5 sparse_gqa 索引器已建模（sparse_config 权威形状验证：q/k/z/w+q_norm/k_norm+ssmax_s）。
    #[serde(default)]
    pub sparse_gqa_indexer_modeled: bool,
    /// 索引器 ssmax_s 分组数（Step-5 `sparse_config.num_provider_groups`，ssmax_s=nh*groups）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indexer_provider_groups: Option<u64>,
    /// 索引器已建模（DSA 或 sparse_gqa）；未建模的异构索引器 total 标 undetermined。
    #[serde(default)]
    pub indexer_modeled: bool,
    /// Engram n-gram 记忆模块（DeepSeek-V4 `engram_vocab_size`；未建模）。
    #[serde(default)]
    pub has_engram: bool,
    /// DSpark 副专家集（DeepSeek-V4 `dspark_n_routed_experts`；未建模）。
    #[serde(default)]
    pub has_dspark: bool,
    /// N-gram 模块（Qwen3.8-Flash `ngram_vocab_size_base`；未建模）。
    #[serde(default)]
    pub has_ngram: bool,
    /// PLE 逐层嵌入（Qwen3.8-Flash `ple_conv_kernel_size`；未建模）。
    #[serde(default)]
    pub has_ple: bool,
    /// Hyper-Connections（DeepSeek-V4 `hc_eps` 等；跨子层混合/注入权重，未建模 → 缺口）。
    #[serde(default)]
    pub has_hyper_connections: bool,
    /// MTP 多 token 预测层数（独立模块，不计入语言模型 total，单列读数）。
    #[serde(default)]
    pub mtp_layers: u64,
}

fn default_full_attn_kind() -> String {
    "gqa".into()
}

/// 未建模的参数贡献模块清单：这些模块存在时 total_params 标 undetermined（三态纪律，不补 0 冒充）。
/// MTP 是独立追加模块（像视觉编码器），不计入语言模型 total，单列读数，不算缺口。
pub(super) fn unmodeled_gaps(meta: &TopologyMeta) -> Vec<String> {
    let mut gaps = Vec::new();
    if meta.n_linear_attention_layers > 0 && !meta.linear_attention_modeled {
        gaps.push("kda_linear_attention_params".into());
    }
    if meta.index_n_heads.is_some() && !meta.indexer_modeled {
        gaps.push("sparse_attention_indexer_params".into());
    }
    if meta.has_mamba && !meta.hybrid_mixer_modeled {
        gaps.push("mamba_ssm_layer_params".into());
    }
    if meta.cla_share_factor > 1 {
        gaps.push("cross_layer_attention_sharing".into());
    }
    if meta.has_engram {
        gaps.push("engram_module_params".into());
    }
    if meta.has_dspark {
        gaps.push("dspark_expert_params".into());
    }
    if meta.has_ngram {
        gaps.push("ngram_module_params".into());
    }
    if meta.has_ple {
        gaps.push("ple_module_params".into());
    }
    if meta.has_hyper_connections {
        gaps.push("hyper_connection_params".into());
    }
    gaps
}
