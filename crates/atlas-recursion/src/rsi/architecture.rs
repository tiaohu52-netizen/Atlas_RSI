//! 真实架构 + 虚构参数：取拓扑、填种植权重、构造真值、研究架构结构。
//!
//! 宗旨（2026-11-16 用户裁定）：在 Atlas 工程意义上虚构模型优于真实模型——真值由构造
//! 独立给出，跟被测仪器无关。所以从真实模型只取**架构拓扑**（KB 级 config，不取权重、
//! 不取 embedding），在真实拓扑里填**虚构种植参数**：
//!
//! - 架构结构读数（参数计数、GQA 压缩比、MoE 激活比、SwiGLU FFN 维、RoPE 基）由拓扑
//!   整数闭式精确算出——这是「研究真实架构」的能力，零加载、有独立真值；
//! - 权重按行幅度结构种植，`mean_abs` 真值由构造给出（独立参照，非循环）；
//! - **loss 大小无关**：Atlas 测结构非性能，loss 10000 与 loss 1 的测量价值相同。
//!
//! 拓扑真实证书界定有效声明：拓扑来自真实 config（`real_axes`），权重值是虚构的
//! （`fictional_axes`）；有效声明 = 架构结构 + 权重级构造真值；排除行为 / 性能 /
//! 全模型前向激活声明。证书模式是「拓扑真实」，区别于「权重真实」「行为真实」。
//!
//! 报告内嵌请求，[`topology_real_violations`] 重跑并逐字段比对。本模块不加载模型、
//! 不执行前向；激活级独立 oracle 仍属外部 Python 生产者（`model_foundry.py`）。

use atlas_foundry::{Architecture, BlockSpec, MoeSpec, TruthRow};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::RsiError;
use crate::rsi::tasks::Rng;

// 把通用结构引擎的真实文件读取能力再导出，CLI/上层经 atlas_recursion 即可直接用。
pub use atlas_weights::{
    active_params, params_by_role, read_gguf_index, read_safetensors_index,
    read_sharded_safetensors, resolve_weight_structure, WeightIndex, WeightStructure,
};

/// 纯结构：直接用**读到的完整 `WeightIndex`**（保留 kind 与元数据 arch/width/heads/vocab）解析结构，
/// 不再抹掉 metadata。CLI 纯结构模式用它，GGUF/safetensors 的元数据派生的结构字段才正确。
pub fn structure_from_index(index: &WeightIndex) -> WeightStructure {
    resolve_weight_structure(index)
}

/// 纯结构解析：从张量形状直接得到结构（**不需 config**，形状即权威）。
/// CLI 的 `rsi architecture --weights`（无 config）用它直接输出 `atlas.weight_structure/1`。
pub fn structure_from_tensors(
    origin: &str,
    kind: &str,
    tensors: &std::collections::BTreeMap<String, Vec<i64>>,
) -> WeightStructure {
    let index = atlas_weights::WeightIndex {
        schema: atlas_weights::schema::SCHEMA_WEIGHT_INDEX.to_string(),
        origin: origin.to_string(),
        kind: kind.to_string(),
        metadata: Default::default(),
        tensors: tensors.clone(),
    };
    resolve_weight_structure(&index)
}


/// 拓扑真实报告契约 id。
pub const SCHEMA_TOPOLOGY_REAL: &str = "atlas.topology_real/1";
/// Typed port for the existing TopologyRealRequest payload.
pub const SCHEMA_TOPOLOGY_REAL_REQUEST: &str = "atlas.topology_real_request/1";

/// 参数模式：虚构种植（永远不是真实权重）。
pub const PARAMS_FICTIONAL: &str = "fictional_planted";

/// 参数模式：结构来自**真实容器张量形状的观测**（`--weights` 路径）——总量/专家数是真实读数，
/// 但种植权重值仍虚构。如实区分来源，不把真实观测冒充成虚构种植（§4.4 不折叠来源）。
pub const PARAMS_REAL_OBSERVED: &str = "real_structure_observed";

/// loss 相关性：无（Atlas 测结构非性能）。
pub const LOSS_RELEVANCE_NONE: &str = "none";

/// 种植内存界：单张量元素数超过此值则跳过种植（结构读数不受影响）。
/// 真实大模型 layer-0 权重可达上亿元素，全量种植本地不可行；结构读数才是架构研究的主值。
pub const MAX_PLANT_ENTRIES: usize = 1_000_000;

/// 拓扑真实导入请求：HF 风格 config（只读架构元数据，不读权重 payload）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TopologyRealRequest {
    /// 拓扑来源标识（模型名 / config 路径 / 摘要）。
    pub source: String,
    /// HF config 字段（hidden_size / num_attention_heads / …）。
    pub config: Map<String, Value>,
    /// 虚构参数种植种子。
    pub seed: u64,
    /// 每元素存储字节（缺省 2 = BF16）。
    #[serde(default = "default_bytes")]
    pub bytes_per_element: u64,
}

fn default_bytes() -> u64 {
    2
}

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
fn unmodeled_gaps(meta: &TopologyMeta) -> Vec<String> {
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

/// 一条架构结构读数：闭式精确值 + 公式来源。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArchReadout {
    /// 量名。
    pub quantity: String,
    /// 闭式值（从拓扑整数精确算出）。
    pub value: f64,
    /// 闭式公式（人话）。
    pub formula: String,
}

/// 一个种植权重张量：形状 + 构造真值 + 数据摘要（不存全量数据）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlantedWeight {
    /// HF 张量名。
    pub name: String,
    /// 行数。
    pub rows: usize,
    /// 列数。
    pub cols: usize,
    /// `mean_abs` 构造真值（行幅度均值）。
    pub mean_abs_truth: f64,
    /// 种植数据摘要。
    pub data_digest: String,
}

/// 拓扑真实证书：界定哪些轴真实、哪些虚构、哪些声明有效。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TopologyRealCertificate {
    /// 契约 id。
    pub schema: String,
    /// 拓扑来源。
    pub topology_source: String,
    /// 拓扑摘要（架构 + 元数据）。
    pub topology_digest: String,
    /// 参数模式：[`PARAMS_FICTIONAL`]（config 拓扑 + 虚构种植）或
    /// [`PARAMS_REAL_OBSERVED`]（`--weights`：结构总量来自真实容器形状观测，权重值仍虚构）。
    pub params_mode: String,
    /// 取自真实的架构轴。
    pub real_axes: Vec<String>,
    /// 虚构的轴。
    pub fictional_axes: Vec<String>,
    /// 有效声明范围。
    pub valid_claims: Vec<String>,
    /// 排除的声明（越界即缺陷）。
    pub excluded_claims: Vec<String>,
    /// loss 相关性（恒 [`LOSS_RELEVANCE_NONE`]）。
    pub loss_relevance: String,
}

/// 一份可复算的拓扑真实报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TopologyReal {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: TopologyRealRequest,
    /// 导入的架构拓扑（model_spec）。
    pub architecture: Architecture,
    /// 拓扑派生元数据。
    pub meta: TopologyMeta,
    /// 架构结构读数（闭式）。
    pub readouts: Vec<ArchReadout>,
    /// 种植权重（layer-0 注意力 / MLP；embedding 不取）。
    pub planted_weights: Vec<PlantedWeight>,
    /// 构造真值行。
    pub truth_rows: Vec<TruthRow>,
    /// 种植披露：layer-0 张量总数 / 实际种植数 / 内存界（大张量跳过，结构读数不受影响）。
    pub planting_note: String,
    /// 拓扑真实证书。
    pub certificate: TopologyRealCertificate,
    /// 未确定量（缺事实/缺后端/数学不可识别）：混合线性架构的 total_params 等在此列出，
    /// 不补 0、不猜测（Atlas 三态纪律）。空 = 全部结构读数已闭式确定。
    #[serde(default)]
    pub undetermined: Vec<String>,
    /// 报告摘要。
    pub topology_real_digest: String,
}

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

fn readout(quantity: &str, value: f64, formula: &str) -> ArchReadout {
    ArchReadout {
        quantity: quantity.into(),
        value,
        formula: formula.into(),
    }
}

/// MLA（多头潜注意力）每层注意力参数：q_a/q_b（或直投 q）+ kv_a/kv_b + o + 两个潜向量 norm。
fn mla_attention_params(hidden: u64, heads: u64, meta: &TopologyMeta) -> u64 {
    // 显式结构默认（discipline 裁定）：特征未在 config 声明 ⇒ 维度记 0（无此特征），参数量按无此特征计。
    let qk_nope = match meta.qk_nope_head_dim { Some(v) => v, None => 0 };
    let qk_rope = match meta.qk_rope_head_dim { Some(v) => v, None => 0 };
    let v_head = match meta.v_head_dim { Some(v) => v, None => 0 };
    let kv_lora = match meta.kv_lora_rank { Some(v) => v, None => 0 };
    let q_dim = heads * (qk_nope + qk_rope);
    let (q_params, q_norm) = match meta.q_lora_rank {
        Some(q_lora) => (hidden * q_lora + q_lora * q_dim, q_lora),
        None => (hidden * q_dim, 0),
    };
    let kv_a = hidden * (kv_lora + qk_rope);
    let kv_b = kv_lora * heads * (qk_nope + v_head);
    let o = heads * v_head * hidden;
    q_params + kv_a + kv_b + o + q_norm + kv_lora
}

/// Gated DeltaNet 线性注意力层参数（Qwen3.5/3.6/3.8，权威 safetensors 形状验证）：
/// in_proj_qkv(2*key_dim+value_dim) + in_proj_z(value_dim) + in_proj_a/b(nv) + conv1d(qkv_dim*kernel)
/// + out_proj(value_dim) + norm(value_head_dim) + A_log/dt_bias(nv)。
fn gated_deltanet_params(hidden: u64, meta: &TopologyMeta) -> u64 {
    let key_dim = (match meta.linear_num_key_heads { Some(v) => v, None => 0 }) * (match meta.linear_key_head_dim { Some(v) => v, None => 0 });
    let value_dim = (match meta.linear_num_value_heads { Some(v) => v, None => 0 }) * (match meta.linear_value_head_dim { Some(v) => v, None => 0 });
    let nv = match meta.linear_num_value_heads { Some(v) => v, None => 0 };
    let kernel = match meta.linear_conv_kernel_dim { Some(v) => v, None => 0 };
    let qkv_dim = 2 * key_dim + value_dim;
    qkv_dim * hidden
        + value_dim * hidden
        + nv * hidden
        + nv * hidden
        + qkv_dim * kernel
        + value_dim * hidden
        + match meta.linear_value_head_dim { Some(v) => v, None => 0 }
        + nv
        + nv
}

/// 门控 GQA 全注意力层参数（Qwen3.5 attn_output_gate：q_proj 含 q+gate 双份 + QK-norm）。
fn gated_gqa_params(hidden: u64, heads: u64, kv_heads: u64, head_dim: u64) -> u64 {
    let q = 2 * heads * head_dim * hidden;
    let k = kv_heads * head_dim * hidden;
    let v = kv_heads * head_dim * hidden;
    let o = heads * head_dim * hidden;
    q + k + v + o + 2 * head_dim
}

/// KDA 低秩门线性注意力层参数（Kimi-Linear，权威 safetensors 形状逐位验证：层0=39,514,272）。
/// q/k/v 各 nh*hd 投影 + conv1d(3*qkvd*kernel) + 低秩门(r=hd)：f_a/f_b 各 qkvd*r、
/// g_a/g_b 各 r*hidden + out_proj(hidden*qkvd) + norm(hd) + A_log/dt_bias(nh) + beta(qkvd)。
/// 全秩门变体（Kimi-K3 use_full_rank_gate）结构不同 → 不在此建模（undetermined）。
fn kda_params(hidden: u64, meta: &TopologyMeta) -> u64 {
    // 显式结构默认（discipline 裁定）：特征未在 config 声明 ⇒ 维度记 0（无此特征），参数量按无此特征计。
    let nh = match meta.kda_num_heads { Some(v) => v, None => 0 };
    let hd = match meta.kda_head_dim { Some(v) => v, None => 0 };
    let kernel = match meta.linear_conv_kernel_dim { Some(v) => v, None => 0 };
    let qkvd = nh * hd;
    let r = hd;
    3 * qkvd * hidden
        + 3 * qkvd * kernel
        + nh * hidden
        + r * hidden
        + qkvd * r
        + r * hidden
        + qkvd * r
        + hidden * qkvd
        + hd
        + nh
        + qkvd
}

/// DSA 稀疏注意力索引器每层参数（DeepSeek-V3.2，权威 shard 头部形状逐位验证：层0=13,959,424）：
/// wq_b(index_n_heads*index_head_dim × q_lora_rank，从 MLA q 潜向量) + wk(index_head_dim × hidden)
/// + weights_proj(index_n_heads × hidden) + k_norm(weight+bias，2*index_head_dim)。
/// FP8 weight_scale_inv 是量化标度非模型参数，不计入（与 V3 骨架计数口径一致）。
fn dsa_indexer_params(hidden: u64, meta: &TopologyMeta) -> u64 {
    // 显式结构默认（discipline 裁定）：特征未在 config 声明 ⇒ 维度记 0（无此特征），参数量按无此特征计。
    let nh = match meta.index_n_heads { Some(v) => v, None => 0 };
    let hd = match meta.index_head_dim { Some(v) => v, None => 0 };
    let q_lora = match meta.q_lora_rank { Some(v) => v, None => 0 };
    nh * hd * q_lora + hd * hidden + nh * hidden + 2 * hd
}

/// Step-5 sparse_gqa 索引器每层参数（权威 shard 头部形状逐位验证：层3=18,940,736）：
/// q(nh*proxy×hidden) + k(proxy×hidden) + z(proxy×hidden) + w(nh×hidden)
/// + q_norm(proxy) + k_norm(weight+bias，2*proxy) + ssmax_s(nh*provider_groups)。
fn sparse_gqa_indexer_params(hidden: u64, meta: &TopologyMeta) -> u64 {
    let nh = match meta.index_n_heads { Some(v) => v, None => 0 };
    let proxy = match meta.index_head_dim { Some(v) => v, None => 0 };
    let groups = match meta.indexer_provider_groups { Some(v) => v, None => 0 };
    nh * proxy * hidden + 2 * proxy * hidden + nh * hidden + 3 * proxy + nh * groups
}

/// Nemotron-H Mamba-2 mixer 层参数（权威 shard 形状逐位验证：层0=72,749,392）：
/// in_proj(in_proj_dim×hidden) + conv1d(conv_dim×d_conv + conv_dim bias)
/// + A_log/D/dt_bias(各 nheads) + norm(d_inner) + out_proj(hidden×d_inner)。
/// d_inner=nheads*head_dim；conv_dim=d_inner+2*ngroups*d_state；in_proj_dim=2*d_inner+2*ngroups*d_state+nheads。
fn mamba_layer_params(hidden: u64, meta: &TopologyMeta) -> u64 {
    let nh = match meta.mamba_num_heads { Some(v) => v, None => 0 };
    let hd = match meta.mamba_head_dim { Some(v) => v, None => 0 };
    let d_state = match meta.mamba_d_state { Some(v) => v, None => 0 };
    let ngroups = match meta.mamba_n_groups { Some(v) => v, None => 0 };
    let d_conv = match meta.mamba_d_conv { Some(v) => v, None => 4 };
    let d_inner = nh * hd;
    let conv_dim = d_inner + 2 * ngroups * d_state;
    let in_proj_dim = 2 * d_inner + 2 * ngroups * d_state + nh;
    in_proj_dim * hidden + conv_dim * d_conv + conv_dim + nh + nh + nh + d_inner + hidden * d_inner
}

/// 通用参数代数（Atlas 通用演算核心，不按模型名分支）：模型的参数结构 = 一组「参数块」。
/// 每块是 `per_block（= ∏维度）× multiplicity（块数）× 激活比例（active_num/active_den）`。
/// dense / MoE 路由 / attention / SSM / linear / indexer 在计数层完全同构，仅块的维度与选择不同；
/// role 只是分桶标签，不参与算术。加新机制 = 加不同的块数据，不改本循环。
#[derive(Debug, Clone)]
pub struct ParamBlock {
    pub role: &'static str,
    pub per_block: i128,
    pub multiplicity: i128,
    pub active_num: i128,
    pub active_den: i128,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamAggregate {
    pub total: i128,
    pub active: i128,
}

/// 一个求值循环处理全部机制：total = Σ per_block·mult；active = Σ per_block·mult·active_num/active_den。
pub fn evaluate_params(blocks: &[ParamBlock]) -> ParamAggregate {
    let mut total = 0i128;
    let mut active = 0i128;
    for b in blocks {
        let t = b.per_block * b.multiplicity;
        total += t;
        active += t * b.active_num / b.active_den;
    }
    ParamAggregate { total, active }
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

/// 行幅度种植：每行一个幅度，行内交替 ±幅度；`mean_abs` = 行幅度均值（构造真值）。
pub(crate) fn plant_row_magnitude(rows: usize, cols: usize, rng: &mut Rng) -> (Vec<f64>, f64) {
    let mut data = Vec::with_capacity(rows * cols);
    let mut total = 0.0;
    for row in 0..rows {
        let magnitude = 0.5 + 0.5 * rng.below(5) as f64;
        total += magnitude;
        for column in 0..cols {
            let sign = if (row + column) % 2 == 0 { 1.0 } else { -1.0 };
            data.push(sign * magnitude);
        }
    }
    (data, total / rows as f64)
}

/// 在真实拓扑上种植 layer-0 注意力 / FFN 的虚构权重（embedding 不取），给构造真值。
/// MLA 用潜投影张量名（q_a/q_b/kv_a/kv_b/o）；layer-0 为 dense 层时用 intermediate宽，
/// 为 MoE 层时用专家宽（experts.0）。单张量超 [`MAX_PLANT_ENTRIES`] 跳过（内存界）。
fn plant_layer0(
    architecture: &Architecture,
    meta: &TopologyMeta,
    seed: u64,
) -> (Vec<PlantedWeight>, Vec<TruthRow>, usize) {
    let first = &architecture.blocks[0];
    let hidden = first.d_model as usize;
    let heads = first.heads as usize;
    let kv_heads = first.kv_heads.unwrap_or(first.heads) as usize;
    let head_dim = meta.head_dim as usize;
    let mut rng = Rng::new(seed);
    let mut shapes: Vec<(String, usize, usize)> = Vec::new();
    let attn = "model.layers.0.self_attn";
    if first.attention_kind == "linear" {
        // 线性注意力层（DeltaNet/KDA）参数结构未建模：不种虚构 q/k/v/o 冒充，仅种 FFN。
    } else if let Some(kv_lora) = meta.kv_lora_rank {
        let kv_lora = kv_lora as usize;
        let qk_nope = match meta.qk_nope_head_dim { Some(v) => v as usize, None => 0 };
        let qk_rope = match meta.qk_rope_head_dim { Some(v) => v as usize, None => 0 };
        let v_head = match meta.v_head_dim { Some(v) => v as usize, None => 0 };
        let q_dim = heads * (qk_nope + qk_rope);
        if let Some(q_lora) = meta.q_lora_rank {
            let q_lora = q_lora as usize;
            shapes.push((format!("{attn}.q_a_proj.weight"), q_lora, hidden));
            shapes.push((format!("{attn}.q_b_proj.weight"), q_dim, q_lora));
        } else {
            shapes.push((format!("{attn}.q_proj.weight"), q_dim, hidden));
        }
        shapes.push((format!("{attn}.kv_a_proj_with_mqa.weight"), kv_lora + qk_rope, hidden));
        shapes.push((format!("{attn}.kv_b_proj.weight"), heads * (qk_nope + v_head), kv_lora));
        shapes.push((format!("{attn}.o_proj.weight"), hidden, heads * v_head));
    } else {
        shapes.push((format!("{attn}.q_proj.weight"), heads * head_dim, hidden));
        shapes.push((format!("{attn}.k_proj.weight"), kv_heads * head_dim, hidden));
        shapes.push((format!("{attn}.v_proj.weight"), kv_heads * head_dim, hidden));
        shapes.push((format!("{attn}.o_proj.weight"), hidden, heads * head_dim));
    }
    // layer-0 FFN：dense 层（first_k_dense_replace>0 或无 MoE）用 intermediate；MoE 层用专家宽。
    let layer0_is_moe = first.moe.is_some();
    let ffn_width = if layer0_is_moe {
        meta.moe_intermediate_size.unwrap_or(meta.intermediate_size) as usize
    } else {
        meta.intermediate_size as usize
    };
    let mlp = if layer0_is_moe {
        "model.layers.0.mlp.experts.0"
    } else {
        "model.layers.0.mlp"
    };
    shapes.push((format!("{mlp}.gate_proj.weight"), ffn_width, hidden));
    shapes.push((format!("{mlp}.up_proj.weight"), ffn_width, hidden));
    shapes.push((format!("{mlp}.down_proj.weight"), hidden, ffn_width));
    let total_shapes = shapes.len();
    let mut weights = Vec::new();
    let mut truth_rows = Vec::new();
    for (name, rows, cols) in shapes {
        if rows * cols > MAX_PLANT_ENTRIES {
            continue;
        }
        let (data, mean_abs) = plant_row_magnitude(rows, cols, &mut rng);
        let digest = sha256_text(&canonical(&data));
        weights.push(PlantedWeight {
            name: name.clone(),
            rows,
            cols,
            mean_abs_truth: mean_abs,
            data_digest: digest,
        });
        truth_rows.push(TruthRow {
            quantity: "mean_abs".into(),
            location: name,
            expected_value: mean_abs,
            tolerance: 1e-9 * (1.0 + mean_abs.abs()),
            tolerance_source: "f64_mean_accumulation".into(),
            derivation: Some("行幅度种植：mean_abs = 行幅度均值（构造即真值）".into()),
        });
    }
    (weights, truth_rows, total_shapes)
}

fn certificate(
    request: &TopologyRealRequest,
    architecture: &Architecture,
    meta: &TopologyMeta,
) -> TopologyRealCertificate {
    let topology_digest = sha256_text(&canonical(&(architecture, meta)));
    TopologyRealCertificate {
        schema: "atlas.topology_real_certificate/1".into(),
        topology_source: request.source.clone(),
        topology_digest,
        params_mode: PARAMS_FICTIONAL.into(),
        real_axes: vec![
            "hidden_size".into(),
            "num_attention_heads".into(),
            "num_key_value_heads".into(),
            "num_hidden_layers".into(),
            "intermediate_size".into(),
            "moe_intermediate_size".into(),
            "first_k_dense_replace".into(),
            "n_shared_experts".into(),
            "n_routed_experts".into(),
            "kv_lora_rank".into(),
            "layer_types".into(),
            "linear_attn_config".into(),
            "sliding_window".into(),
            "activation".into(),
            "norm_kind".into(),
            "norm_placement".into(),
            "vocab_size".into(),
            "tie_embeddings".into(),
            "moe".into(),
            "rope_theta".into(),
        ],
        fictional_axes: vec!["weight_values".into()],
        valid_claims: vec![
            "architecture_structural_readouts".into(),
            "weight_level_constructed_truth".into(),
        ],
        excluded_claims: {
            let mut excluded = vec![
                "behavioral_performance".into(),
                "activation_through_full_model".into(),
                "learned_functional_specialization".into(),
            ];
            for gap in unmodeled_gaps(meta) {
                excluded.push(gap);
            }
            if !unmodeled_gaps(meta).is_empty() {
                excluded.push("total_params_with_unmodeled_modules".into());
            }
            excluded
        },
        loss_relevance: LOSS_RELEVANCE_NONE.into(),
    }
}

/// 跑一次拓扑真实构造：导入拓扑 → 结构读数 → 虚构种植 → 证书。
pub fn run_topology_real(request: &TopologyRealRequest) -> Result<TopologyReal, RsiError> {
    if request.source.trim().is_empty() {
        return Err(RsiError::Invalid("source 不能为空（拓扑须有来源）".into()));
    }
    let (architecture, meta) = import_topology(&request.config, request.bytes_per_element)?;
    let readouts = structural_readouts(&architecture, &meta);
    let (planted_weights, truth_rows, total_shapes) = plant_layer0(&architecture, &meta, request.seed);
    let planting_note = format!(
        "layer-0 共 {total_shapes} 个代表张量，种植 {} 个（单张量 ≤ {MAX_PLANT_ENTRIES} 元素内存界，超限跳过）；架构结构读数按全拓扑精确计，不受种植界影响",
        planted_weights.len(),
    );
    let certificate = certificate(request, &architecture, &meta);
    // 未建模模块（KDA 线性 / 稀疏索引器 / engram / dspark / ngram / PLE）→ total/active 标 undetermined。
    let gaps = unmodeled_gaps(&meta);
    let undetermined = if gaps.is_empty() {
        Vec::new()
    } else {
        let mut u = vec!["total_params".to_string(), "active_params".to_string()];
        u.extend(gaps);
        u
    };
    let mut report = TopologyReal {
        schema: SCHEMA_TOPOLOGY_REAL.into(),
        request: request.clone(),
        architecture,
        meta,
        readouts,
        planted_weights,
        truth_rows,
        planting_note,
        certificate,
        undetermined,
        topology_real_digest: String::new(),
    };
    report.topology_real_digest = sha256_text(&canonical(&report));
    Ok(report)
}

/// 形状驱动的精确拓扑：给定模型**实际张量形状**（safetensors 头部级，无 payload），
/// 用通用引擎 `atlas-weights` 直接算出精确 total / active / 按角色分解，覆盖 config 公式估计，
/// 并把「某机制未建模」这类**参数假墙**清空——形状已给出精确值，不再 undetermined（不是补 0，
/// 是有了权威源）。config 仍负责架构拓扑 / 虚构种植 / 证书；只有参数读数改由形状权威。
pub fn run_topology_real_with_weights(
    request: &TopologyRealRequest,
    tensors: &std::collections::BTreeMap<String, Vec<i64>>,
    top_k: i64,
) -> Result<TopologyReal, RsiError> {
    let mut report = run_topology_real(request)?;
    let index = atlas_weights::WeightIndex {
        schema: atlas_weights::schema::SCHEMA_WEIGHT_INDEX.to_string(),
        origin: request.source.clone(),
        kind: "safetensors".to_string(),
        metadata: Default::default(),
        tensors: tensors.clone(),
    };
    let structure = atlas_weights::resolve_weight_structure(&index);
    let total = structure.n_params;
    let active = atlas_weights::active_params(&structure, top_k);
    report.readouts.retain(|r| !matches!(
        r.quantity.as_str(),
        "total_params" | "active_params" | "computable_params_subset" | "computable_active_subset"
    ));
    report.readouts.push(readout("total_params", total as f64, "精确：atlas-weights 解析结构（Σ张量形状）"));
    report.readouts.push(readout("active_params", active as f64, "精确：active_params(structure, top_k) 路由折算"));
    for (role, p) in atlas_weights::params_by_role(&structure) {
        report.readouts.push(readout(&format!("params_role.{role}"), p as f64, "按角色分解（atlas-weights params_by_role）"));
    }
    report.undetermined.clear();
    // 形状已给精确参数：证书不再把「未建模模块」列为排除项（它们已由真实张量计入），否则自相矛盾。
    let resolved_gaps = unmodeled_gaps(&report.meta);
    report.certificate.excluded_claims.retain(|c| !resolved_gaps.contains(c));
    // 来源诚实：总量/专家数来自真实容器形状（观测），不是虚构种植；种植权重「值」仍虚构。
    report.certificate.params_mode = PARAMS_REAL_OBSERVED.to_string();
    report.certificate.real_axes.push("container_tensor_shapes".into());
    report.certificate.valid_claims = vec![
        "observed_container_structure".into(),
        "weight_level_constructed_truth".into(),
    ];
    report.topology_real_digest.clear();
    report.topology_real_digest = sha256_text(&canonical(&report));
    Ok(report)
}

/// `run_topology_real_with_weights` 的自洽复算：同输入重算并逐项比对（含三态一致性与摘要）。
pub fn topology_real_weight_violations(
    report: &TopologyReal,
    tensors: &std::collections::BTreeMap<String, Vec<i64>>,
    top_k: i64,
) -> Vec<String> {
    let mut violations = Vec::new();
    if report.certificate.params_mode != PARAMS_REAL_OBSERVED {
        violations.push(format!(
            "形状路径证书 params_mode 必须是 {PARAMS_REAL_OBSERVED}（真实容器观测），得到 {}",
            report.certificate.params_mode
        ));
    }
    let recomputed = match run_topology_real_with_weights(&report.request, tensors, top_k) {
        Ok(recomputed) => recomputed,
        Err(error) => {
            violations.push(format!("形状重算失败：{}", error.reason()));
            return violations;
        }
    };
    if report.readouts != recomputed.readouts {
        violations.push("形状参数读数与复算结果不一致".into());
    }
    if report.undetermined != recomputed.undetermined {
        violations.push("形状路径 undetermined 与复算结果不一致".into());
    }
    if report.undetermined.is_empty() && !report.readouts.iter().any(|r| r.quantity == "total_params") {
        violations.push("无 undetermined 却缺 total_params".into());
    }
    let mut claimed = report.clone();
    let digest = std::mem::take(&mut claimed.topology_real_digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("形状报告摘要与内容不一致".into());
    }
    violations
}

/// 复算拓扑真实报告并逐字段比对；返回所有违规项。
pub fn topology_real_violations(report: &TopologyReal) -> Vec<String> {
    let mut violations = Vec::new();
    if report.schema != SCHEMA_TOPOLOGY_REAL {
        violations.push(format!("契约 id 不是 {SCHEMA_TOPOLOGY_REAL}：{}", report.schema));
    }
    if report.certificate.params_mode != PARAMS_FICTIONAL {
        violations.push(format!(
            "证书 params_mode 必须是 {PARAMS_FICTIONAL}（虚构种植），得到 {}",
            report.certificate.params_mode
        ));
    }
    if report.certificate.loss_relevance != LOSS_RELEVANCE_NONE {
        violations.push(format!(
            "证书 loss_relevance 必须是 {LOSS_RELEVANCE_NONE}（测结构非性能），得到 {}",
            report.certificate.loss_relevance
        ));
    }
    if report.planted_weights.len() != report.truth_rows.len() {
        violations.push("种植权重数与真值行数不一致".into());
    }
    for (weight, truth) in report.planted_weights.iter().zip(&report.truth_rows) {
        if weight.name != truth.location {
            violations.push(format!("权重 {} 与真值位置 {} 不对应", weight.name, truth.location));
        }
        if (weight.mean_abs_truth - truth.expected_value).abs() > 1e-12 {
            violations.push(format!("权重 {} 构造真值与真值行不一致", weight.name));
        }
        if truth.tolerance <= 0.0 {
            violations.push(format!("权重 {} 真值容差必须 > 0", weight.name));
        }
    }
    let recomputed = match run_topology_real(&report.request) {
        Ok(recomputed) => recomputed,
        Err(error) => {
            violations.push(format!("重算失败：{}", error.reason()));
            return violations;
        }
    };
    if report.architecture != recomputed.architecture {
        violations.push("架构拓扑与复算结果不一致".into());
    }
    if report.meta != recomputed.meta {
        violations.push("拓扑元数据与复算结果不一致".into());
    }
    if report.readouts != recomputed.readouts {
        violations.push("架构结构读数与复算结果不一致".into());
    }
    if report.planted_weights != recomputed.planted_weights {
        violations.push("种植权重与复算结果不一致".into());
    }
    if report.truth_rows != recomputed.truth_rows {
        violations.push("构造真值与复算结果不一致".into());
    }
    if report.planting_note != recomputed.planting_note {
        violations.push("种植披露与复算结果不一致".into());
    }
    if report.certificate != recomputed.certificate {
        violations.push("拓扑真实证书与复算结果不一致".into());
    }
    if report.undetermined != recomputed.undetermined {
        violations.push("未确定量清单与复算结果不一致".into());
    }
    // 三态一致性：标了 undetermined 就不能同时给 total_params 定值（不补 0 冒充）；反之亦然。
    let has_total = report.readouts.iter().any(|r| r.quantity == "total_params");
    if report.undetermined.iter().any(|q| q == "total_params") && has_total {
        violations.push("total_params 标 undetermined 却仍给定值（违反三态纪律）".into());
    }
    if report.undetermined.is_empty() && !has_total {
        violations.push("无未确定量却缺 total_params 读数".into());
    }
    let mut claimed = report.clone();
    let digest = std::mem::take(&mut claimed.topology_real_digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("报告摘要与内容不一致".into());
    }
    violations
}

#[cfg(test)]
mod tests;
