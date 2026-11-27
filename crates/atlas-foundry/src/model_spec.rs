//! `atlas.model_spec/1`：要铸造的模型规格。
//!
//! 规格是数据：架构轴、权重生成规则、种植结构与可选 LoRA / 量化形态全部来自
//! 声明字段，生成器按字段执行，不按模型家族写分支。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// schema id。
pub const SCHEMA_MODEL_SPEC: &str = "atlas.model_spec/1";

/// 一个模块的类型字符串（自由串，规范名由生产者声明表解释）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpecMeta {
    /// 规格 id（稳定、可被真值与报告引用）。
    pub id: String,
    /// 规格版本（同一 id 的结构变化只允许升版本）。
    pub version: String,
    /// 生成种子。
    pub seed: u64,
    /// 生产者版本（生成器代码版本，不是 Atlas 版本）。
    pub generator_version: String,
    /// 声明容差（名字 → 值）；真值的 `tolerance_source` 指到这里的键。
    #[serde(default)]
    pub tolerances: BTreeMap<String, f64>,
    /// 人话说明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// 单个 block 的架构声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BlockSpec {
    /// 模块种类（dense / moe / ssm / recurrent …）。
    pub kind: String,
    /// 隐藏维。
    pub d_model: u64,
    /// 查询头数。
    pub heads: u64,
    /// KV 头数（GQA / MQA；缺省 = heads）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_heads: Option<u64>,
    /// 归一化种类。
    pub norm_kind: String,
    /// 归一化位置（pre / post / sandwich）。
    pub norm_placement: String,
    /// 注意力种类（mha / gqa / mqa / linear / none）。
    pub attention_kind: String,
    /// 激活函数。
    pub activation: String,
    /// MLP 扩张比。
    pub mlp_ratio: f64,
    /// MoE 声明（kind = moe 时必需）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe: Option<MoeSpec>,
    /// 状态空间声明（kind = ssm 时必需）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssm: Option<SsmSpec>,
}

/// MoE 轴。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MoeSpec {
    /// 专家数。
    pub experts: u64,
    /// 每 token 路由数。
    pub top_k: u64,
    /// 是否带路由偏置。
    pub route_bias: bool,
}

/// 状态空间轴。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SsmSpec {
    /// 状态维。
    pub d_state: u64,
    /// 步长秩。
    pub dt_rank: u64,
    /// 卷积核宽。
    pub conv: u64,
}

/// 模型级架构声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Architecture {
    /// 逐 block 声明（顺序即深度）。
    pub blocks: Vec<BlockSpec>,
    /// 词表大小。
    pub vocab_size: u64,
    /// 上下文长度。
    pub ctx_len: u64,
    /// 是否共享词嵌入与输出头权重。
    pub tie_embeddings: bool,
    /// 输出头是否带偏置。
    pub lm_head_bias: bool,
}

/// 一条权重生成规则（目标张量、分布与参数）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WeightRule {
    /// 目标张量名（HF 命名，如 `model.layers.0.self_attn.q_proj.weight`）。
    pub target: String,
    /// 分布名（normal / uniform / zeros / identity / eye · scale / rank_one …）。
    pub dist: String,
    /// 分布参数（scale、std、factor …；自由 JSON，解释权在生产者声明表）。
    #[serde(default)]
    pub params: Map<String, Value>,
    /// 该规则专用种子（缺省 = 规格种子）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

/// 权重生成规则集合。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WeightsSpec {
    /// 规则按顺序应用（后面的规则覆盖前面的目标）。
    pub rules: Vec<WeightRule>,
    /// 未被规则覆盖的张量的默认分布。
    pub default_dist: String,
    /// 默认分布参数。
    #[serde(default)]
    pub default_params: Map<String, Value>,
}

/// 一条种植结构。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlantedStructure {
    /// 结构种类（dead_head / live_head / rank_one_delta / spike / lora_pair …）。
    pub kind: String,
    /// 作用位置（张量名或 `layer{index}.{role}` 形式）。
    pub location: String,
    /// 结构参数（自由 JSON，解释权在生产者声明表）。
    #[serde(default)]
    pub params: Map<String, Value>,
}

/// 种植声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlantedSpec {
    /// 种植结构列表；空 = null 对照（不种植任何结构）。
    #[serde(default)]
    pub structures: Vec<PlantedStructure>,
}

/// LoRA 声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LoraSpec {
    /// 施加 LoRA 的目标张量名。
    pub targets: Vec<String>,
    /// 秩。
    pub rank: u64,
    /// 缩放 α。
    pub alpha: f64,
    /// 是否同时产出合并权重（合并 = 基座 + B·A）。
    pub merge: bool,
}

/// 量化形态声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QuantizationSpec {
    /// 存储格式（如 int8 / fp16 / fp8）。
    pub format: String,
    /// 位宽。
    pub bits: u64,
    /// 分组大小。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_size: Option<u64>,
}

/// `atlas.model_spec/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelSpec {
    /// 格式版本。
    pub schema: String,
    /// 规格元信息。
    pub meta: SpecMeta,
    /// 架构声明。
    pub architecture: Architecture,
    /// 权重生成规则。
    pub weights: WeightsSpec,
    /// 种植声明。
    pub planted: PlantedSpec,
    /// LoRA 声明（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<LoraSpec>,
    /// 量化声明（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<QuantizationSpec>,
}
