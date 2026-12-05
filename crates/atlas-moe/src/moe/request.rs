//! 请求与读数产物对象。
//!
//! 请求只带**显式**输入（router logits / 负载向量 / 声明算术）；
//! 读数产物带 `status`、`reason` 与 `provenance`（含逐量公式绑定）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::SCHEMA_MOE_LOAD_REQUEST;
/// 证书请求（输入端口 `atlas.moe_load_request/1`）。
///
/// 每个字段都是显式输入；`None` 表示缺失并被如实报告，绝不用默认值顶替。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MoeRequest {
    /// 显式 router logits 矩阵 `R ∈ R^{T×E}`（行 = token，列 = 专家）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logits: Option<Vec<Vec<f64>>>,
    /// 显式负载直方图 `L ∈ N^E`；与 `logits` 同时给出时须一致。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loads: Option<Vec<f64>>,
    /// 显式 token→专家下标集合（token 级丢弃率用；只有负载向量时该率不可识别）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selections: Option<Vec<Vec<u32>>>,
    /// 专家数 `E`；缺 `logits` 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_experts: Option<u32>,
    /// token 数 `T`；缺 `logits` 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_tokens: Option<u32>,
    /// top-k；`> E` ⇒ `undetermined`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// 容量因子 `c`；`≤ 0` ⇒ `undetermined`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity_factor: Option<f64>,
    /// 容量约定（`per_expert_real` / `per_expert_floor` / `global_floor`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity_convention: Option<String>,
    /// 负载加权方式（`count` / `gate_weight`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_weighting: Option<String>,
    /// aux-loss 系数 `α`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// 层号（供 routestat 投影）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<u32>,
    /// 模型 / 实验对象（供 routestat 投影）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// run 名（供 routestat 投影）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<String>,
    /// 实例化目标：`declared`（默认）或 `real_weights`（真实权重矩阵，需 L2 logits）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
}

/// MoE 负载读数（产物 `atlas.moe_load/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MoeLoad {
    /// 产物 schema 标识。
    pub schema: String,
    /// 层号。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<u32>,
    /// 专家数。
    pub n_experts: u32,
    /// token 数。
    pub n_tokens: u32,
    /// top-k。
    pub top_k: u32,
    /// 负载向量 `L_e`。
    pub loads: Vec<f64>,
    /// 负载占比 `q_e`。
    pub shares: Vec<f64>,
    /// 使用熵（nat）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy_nats: Option<f64>,
    /// 归一化熵。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy_norm: Option<f64>,
    /// 有效专家数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_experts: Option<f64>,
    /// 死专家数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dead_experts: Option<u32>,
    /// 死专家占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dead_fraction: Option<f64>,
    /// 负载 CV。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_cv: Option<f64>,
    /// 最大占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_share: Option<f64>,
    /// 最小占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_share: Option<f64>,
    /// 最大负载相对均衡负载的比值 `max L / (T·k/E)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_load_ratio: Option<f64>,
    /// 最小零丢弃容量因子 `E·max L/(T·k)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_zero_drop_capacity: Option<f64>,
    /// 每专家容量 `C(c)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity: Option<f64>,
    /// 丢弃的分配数 `D(c)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dropped_assignments: Option<f64>,
    /// 分配级丢弃率 `D(c)/(T·k)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drop_rate: Option<f64>,
    /// iid-null 参照 `CV_null = sqrt((E−k)/(T·k))`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_cv: Option<f64>,
    /// iid-null 参照 `E[dead] = E·(1−k/E)^T`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_dead_expectation: Option<f64>,
    /// iid-null 参照 `E[δ(c)]`（精确二项有限和）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_drop_expectation: Option<f64>,
    /// Switch 型 aux-loss 精确值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aux_loss: Option<f64>,
    /// 均匀路由参照 `α·k`（**不是下界**）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aux_loss_uniform_reference: Option<f64>,
    /// token 级丢弃率（需 `selections`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_level_drop_rate: Option<f64>,
    /// token 级丢弃率的不可识别原因（负结果，不影响整体 `status`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_level_drop_reason: Option<String>,
    /// routestat 投影（可直接喂进 `routestat.report`）。
    pub routestat_projection: Value,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源（恒不写「来自模型测量」）。
    pub provenance: Value,
}

/// 证书请求端口的载荷标识。
pub fn moe_load_request_schema() -> &'static str {
    SCHEMA_MOE_LOAD_REQUEST
}
