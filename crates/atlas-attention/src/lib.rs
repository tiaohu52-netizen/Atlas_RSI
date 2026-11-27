//! atlas-attention —— 注意力与位置编码闭式机理（K 系列 K3 裁决的接入）。
//!
//! K3 的裁决是 `schema`：全部内容 = 架构声明 → 闭式解析量的公式数据 + 一份尚不存在的
//! 架构声明 kind。本 crate 把裁决落成：
//!
//! - 六份 kind：[`schema::SCHEMA_ARCH_DECLARATION`]（架构声明，L0 对象）、
//!   [`schema::SCHEMA_ROPE_SPECTRUM`]、[`schema::SCHEMA_POSITION_RESOLUTION`]、
//!   [`schema::SCHEMA_ATTENTION_SATURATION`]、[`schema::SCHEMA_LINEAR_ATTENTION_STATE`]、
//!   [`schema::SCHEMA_GQA_QUOTIENT`]；
//! - 闭式量登记在 `crates/atlas-formula/formulas/attention.atlas`。
//!
//! # 零模型、零 payload
//!
//! 输入是 `config.json` 式的**静态声明**（`rope_theta` / `rope_dim` / `head_dim` /
//! `num_attention_heads` / `num_key_value_heads` / YaRN / linear attention 参数）。
//! 本 crate 不读 safetensors/GGUF payload，不加载任何模型，不执行前向。
//! **实测**：现有 `model_declaration.json` 的 `heads/kv_heads/context_length=0` 且无
//! `head_dim/rope_theta` ⇒ 从该产物消费时一律 `missing`（E-K3a 生产侧缺失）。
//!
//! # 诚实边界
//!
//! `b=1`（谱退化）、`d_r` 奇（配对未定义）、`n_kv ∤ n_q`（分组不一致）、
//! YaRN `L=0`/`s≤0`、`ε` 未声明时问 `T_res`、`R` 下溢时问熵界 ⇒ `undetermined`（已算出的保留）；
//! 真实模型某层的实际注意力熵 / 波长响应 ⇒ `needs_backend`（需 L1 权重或 L2 激活）。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod archmech;
pub mod schema;

pub use archmech::{
    effective_rope_dim, evaluate_attention_output_gate, evaluate_attention_saturation,
    evaluate_gqa_quotient, evaluate_hybrid_rope_spectrum, evaluate_linear_attention_state,
    evaluate_position_resolution, evaluate_rope_spectrum, ArchDeclaration, AttentionOutputGate,
    AttentionSaturation, GqaQuotient, HybridRopeSpectrum, LinearAttentionState, LinearParams,
    PositionResolution, RopeSpectrum, RopeVariant, RopeVariantSpectrum, YarnScaling,
};

/// 架构声明的 schema 标识。
pub const SCHEMA_ARCH_DECLARATION: &str = "atlas.arch_declaration/1";
/// RoPE 谱产物的 schema 标识。
pub const SCHEMA_ROPE_SPECTRUM: &str = "atlas.rope_spectrum/1";
/// 位置分辨率产物的 schema 标识。
pub const SCHEMA_POSITION_RESOLUTION: &str = "atlas.position_resolution/1";
/// 混合 RoPE 谱产物（G1；每种 layer_type 一份谱 + 类型级汇总）。
pub const SCHEMA_HYBRID_ROPE_SPECTRUM: &str = "atlas.hybrid_rope_spectrum/1";
/// 注意力饱和产物的 schema 标识。
pub const SCHEMA_ATTENTION_SATURATION: &str = "atlas.attention_saturation/1";
/// 线性注意力状态产物的 schema 标识。
pub const SCHEMA_LINEAR_ATTENTION_STATE: &str = "atlas.linear_attention_state/1";
/// GQA 商产物的 schema 标识。
pub const SCHEMA_GQA_QUOTIENT: &str = "atlas.gqa_quotient/1";
/// 注意力输出门控读数产物（G2；head-wise attention output gating）。
pub const SCHEMA_ATTENTION_OUTPUT_GATE: &str = "atlas.attention_output_gate/1";

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum AttentionError {
    /// 必需声明缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用或条件违反（哪个条件不成立，已算出的部分保留）。
    Undetermined(String),
    /// 需要 L1 权重或 L2 激活实测。
    NeedsBackend(String),
}

impl AttentionError {
    /// 缺声明。
    pub fn missing(reason: impl Into<String>) -> Self {
        AttentionError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        AttentionError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        AttentionError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match &self {
            AttentionError::Missing(reason)
            | AttentionError::Undetermined(reason)
            | AttentionError::NeedsBackend(reason) => reason,
        }
    }
}

#[cfg(test)]
mod tests;
