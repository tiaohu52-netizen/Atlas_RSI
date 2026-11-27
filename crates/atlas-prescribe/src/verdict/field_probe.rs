//! `atlas.field.probe/1` 的字段级契约。
//!
//! [`super::field::FieldArtifact`] 是判定用的**只读视图**：它只取结构覆盖 /
//! 容量 / 路径所需的字段，并要求 `summary` 已汇总。那份视图不能当契约用，
//! 因为合法测量允许省略 `summary`（例如 smoke 场）。
//!
//! 这里定义的是**接受任意模型测量**的开放契约：只要求 schema、model.id、
//! corpus.id、field 口径与 modules 非空；其余测量量（联合塔、层聚合、路径、
//! 几何、耗时等）既可以缺省，也可以自由扩展。未知字段一律保留，不因某个
//! 测量脚本没写某个量就拒绝整份场。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::field::SCHEMA_FIELD_PROBE;

/// 投影场产物（契约层）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FieldProbeArtifact {
    /// schema 标识，必须等于 [`SCHEMA_FIELD_PROBE`]。
    pub schema: String,
    /// 生成时间；旧场可能缺省。
    #[serde(default)]
    pub created_at: Option<String>,
    /// 生成命令；用于 provenance。
    #[serde(default)]
    pub argv: Vec<String>,
    /// 模型摘要。
    pub model: FieldProbeModel,
    /// 语料摘要。
    pub corpus: FieldProbeCorpus,
    /// 测量口径的自由文本（`response` / `target` / `path` / `null` ...）。
    #[serde(default)]
    pub field: BTreeMap<String, String>,
    /// 汇总读数；不同测量可给不同的键，这里不预置字段。
    #[serde(default)]
    pub summary: Option<serde_json::Value>,
    /// 逐模块读数。
    pub modules: Vec<FieldProbeModule>,
}

/// 模型摘要：只要求 id，其余架构量自由。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FieldProbeModel {
    /// 模型 spec。
    pub id: String,
    /// 参数数；未测时缺省。
    #[serde(default)]
    pub params: Option<u64>,
    /// 层数；未测时缺省。
    #[serde(default)]
    pub n_layers: Option<u32>,
}

/// 语料摘要：只要求 id，其余语料量自由。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FieldProbeCorpus {
    /// 语料 id。
    pub id: String,
    /// 使用章数；未记录时缺省。
    #[serde(default)]
    pub chapters_used: Option<u32>,
    /// token 数；未记录时缺省。
    #[serde(default)]
    pub tokens: Option<u64>,
}

/// 逐模块读数。
///
/// `role` 是开放词表：任意架构可以提供任意角色名，判定层按代数角色映射，
/// 映射不到的角色会自然落进覆盖缺口，而不是被契约拒绝。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FieldProbeModule {
    /// 模块全名；旧场可能缺省。
    #[serde(default)]
    pub module: String,
    /// 角色短名（开放词表）。
    pub role: String,
    /// 所在层；embed 为 -1，norm/head 可能为 null。
    #[serde(default)]
    pub layer: Option<i32>,
    /// 该模块的权重参数数。
    #[serde(default)]
    pub weight_numel: f64,
    /// 目标梯度（soft-label CE）的 per-parameter RMS。
    #[serde(default)]
    pub target_rms_weight: Option<f64>,
    /// 响应梯度（hard-label CE）的 per-parameter RMS。
    #[serde(default)]
    pub response_rms_weight: Option<f64>,
    /// 结构掩码是否覆盖。
    #[serde(default)]
    pub reach_lora: u8,
    /// 秩-r 目标子空间能量占比。
    #[serde(default)]
    pub best_capture_r: Option<f64>,
    /// 同秩随机子空间能量占比。
    #[serde(default)]
    pub random_capture_r: Option<f64>,
    /// 响应方向与 A/B 路径方向的余弦。
    #[serde(default)]
    pub cos_response_path: Option<f64>,
}

impl FieldProbeArtifact {
    /// 契约层校验：schema 正确、模块非空、模块角色非空。
    ///
    /// 能量自洽等测量语义由 [`super::field::FieldArtifact::validate`] 在判定时检查；
    /// 这里不要求 `summary`，避免把「没汇总」误判成「不是投影场」。
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SCHEMA_FIELD_PROBE {
            return Err(format!(
                "schema 应为 {SCHEMA_FIELD_PROBE}，实际 {}",
                self.schema
            ));
        }
        if self.modules.is_empty() {
            return Err("modules 为空：没有可判定的投影场".to_string());
        }
        if let Some(idx) = self.modules.iter().position(|m| m.role.trim().is_empty()) {
            return Err(format!(
                "modules[{idx}].role 为空：角色是开放词表但不能为空"
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
