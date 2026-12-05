//! 注意力输出门控（G2）：读数类型与门粒度词表。
//!
//! 门关闭的头等价于死头，所以门控改变**有效头数**与输出熵的容量上界。
//! 只算结构容量（声明的头数 + 门投影存在性），不执行前向、不读门权重。

use serde::{Deserialize, Serialize};
#[cfg(feature = "schema")]
use schemars::JsonSchema;
/// 注意力输出门控读数（`atlas.attention_output_gate/1`，G2）。
///
/// Spark2_5 的 head-wise attention output gating：`sigmoid(g_proj(h))` 在每个头
/// 输出合并前施加逐头门控。它改变的是**有效头数**与**输出熵的容量上界**——
/// 门关闭的头等价于死头。本读数只算**结构性容量**（从声明的头数与门投影存在性），
/// 不执行前向、不读门权重。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct AttentionOutputGate {
    /// 固定为 [`crate::SCHEMA_ATTENTION_OUTPUT_GATE`]。
    pub schema: String,
    /// 是否声明了 head-wise 门控。
    pub gate_declared: bool,
    /// 头数 `n_q`（若声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_heads: Option<u32>,
    /// 头维 `d_h`（若声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim: Option<u32>,
    /// 门投影参数量（`n_q × d_h`；SwiGLU 前的门是逐头标量时 = `n_q`）。
    ///
    /// 门粒度由调用方声明（`gate_granularity`：`per_head_scalar` = n_q，
    /// `per_head_vector` = n_q × d_h）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_parameters: Option<u64>,
    /// 相对每层注意力输出的参数占比（`gate_parameters / (4·d_hidden·n_q)`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_parameter_share: Option<f64>,
    /// 有效头数上界（= n_q；门关闭的头等价死头，实测需前向）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_head_upper_bound: Option<u32>,
    /// 状态。
    pub status: String,
    /// 非 ready 的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 出处。
    pub provenance: serde_json::Value,
}

/// 门粒度词表（调用方声明；不猜）。
pub const GATE_GRANULARITIES: [&str; 2] = ["per_head_scalar", "per_head_vector"];
