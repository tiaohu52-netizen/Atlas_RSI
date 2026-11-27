//! atlas-role —— 把**配对干预效应**聚合成组件角色分数。
//!
//! 角色不是人给的标签，而是反事实量：对切片 o 执行 do(o←o′) 后，
//! 任务 loss 与 Atlas 指标的变化。Python 侧只负责跑前向并落原始记录；
//! 聚合、显著性校正（Benjamini–Hochberg）与排序在这里做，便于独立测试与复现。
//!
//! 依赖纪律：serde / serde_json / schemars / thiserror，不碰 torch。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 本 crate 输入文档的 schema 标识。
pub const SCHEMA_IMPACT_INPUT: &str = "atlas.role.impacts.input/1";
/// 本 crate 输出文档的 schema 标识。
pub const SCHEMA_IMPACT: &str = "atlas.role.impacts/1";

/// 单条干预记录（Python 侧落盘口径）。
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
pub struct Record {
    /// 干预 id（候选唯一名）。
    pub id: String,
    /// 配对平均 ΔL（干预 − 基线）。
    pub delta_loss: f64,
    /// 逐 batch 的配对 ΔL。
    pub delta_loss_per_batch: Vec<f64>,
    /// 该干预消耗的前向次数。
    pub cost_forward: f64,
    /// 配对 t 检验的 p 值。
    pub p: f64,
}

/// 输入文档。
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
pub struct ImpactInput {
    /// 输入 schema（可选，仅记录）。
    #[serde(default)]
    pub schema: Option<String>,
    /// 全部干预记录。
    pub records: Vec<Record>,
}

/// 单条聚合结果。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
pub struct Priority {
    /// 干预 id。
    pub id: String,
    /// 配对平均 ΔL。
    pub delta_loss: f64,
    /// 符号一致性：与均值同号的 batch 比例（均值 0 ⇒ 0）。
    pub consistency: f64,
    /// 前向成本。
    pub cost_forward: f64,
    /// priority = consistency × |ΔL| / cost。
    pub priority: f64,
    /// 原始 p 值。
    pub p: f64,
    /// BH 校正后的 q 值。
    pub q: f64,
}

/// 输出文档。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ImpactOutput {
    /// 固定为 [`SCHEMA_IMPACT`]。
    pub schema: String,
    /// 记录数。
    pub n: usize,
    /// 按 priority 降序（同分按 id 升序）的聚合结果。
    pub priorities: Vec<Priority>,
}

/// 聚合过程中的显式错误（不补 0、不静默跳过）。
#[derive(Debug, thiserror::Error)]
pub enum RoleError {
    /// 数值非法。
    #[error("非有限数值：{0}")]
    NonFinite(String),
    /// 成本非法。
    #[error("cost_forward 必须 > 0，得到 {0}")]
    BadCost(f64),
    /// p 值越界。
    #[error("p 值必须在 [0,1]，得到 {0}")]
    BadP(f64),
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// 符号一致性：与均值同号的 batch 比例；均值恰为 0 ⇒ 0。
pub fn consistency(deltas: &[f64]) -> f64 {
    if deltas.is_empty() {
        return 0.0;
    }
    let m = mean(deltas);
    if !m.is_finite() || m == 0.0 {
        return 0.0;
    }
    let same = deltas.iter().filter(|d| (**d) * m > 0.0).count();
    same as f64 / deltas.len() as f64
}

/// 单条 priority；成本必须为正。
pub fn priority_of(r: &Record) -> Result<Priority, RoleError> {
    if !r.delta_loss.is_finite() {
        return Err(RoleError::NonFinite(format!("delta_loss({})", r.id)));
    }
    if !r.cost_forward.is_finite() || r.cost_forward <= 0.0 {
        return Err(RoleError::BadCost(r.cost_forward));
    }
    if !r.p.is_finite() || r.p < 0.0 || r.p > 1.0 {
        return Err(RoleError::BadP(r.p));
    }
    for d in &r.delta_loss_per_batch {
        if !d.is_finite() {
            return Err(RoleError::NonFinite(format!(
                "delta_loss_per_batch({})",
                r.id
            )));
        }
    }
    let c = consistency(&r.delta_loss_per_batch);
    Ok(Priority {
        id: r.id.clone(),
        delta_loss: r.delta_loss,
        consistency: c,
        cost_forward: r.cost_forward,
        priority: c * r.delta_loss.abs() / r.cost_forward,
        p: r.p,
        q: 0.0,
    })
}

/// Benjamini–Hochberg；返回与输入同序的 q 值。
pub fn benjamini_hochberg(p: &[f64]) -> Result<Vec<f64>, RoleError> {
    for v in p {
        if !v.is_finite() || *v < 0.0 || *v > 1.0 {
            return Err(RoleError::BadP(*v));
        }
    }
    let m = p.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p[a].partial_cmp(&p[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut q = vec![0.0f64; m];
    let mut running = 1.0f64;
    for rank in (0..m).rev() {
        let i = order[rank];
        let raw = p[i] * m as f64 / (rank + 1) as f64;
        running = running.min(raw);
        q[i] = running.min(1.0);
    }
    Ok(q)
}

/// 计算全部 priority 与 BH q，并按 priority 降序输出。
pub fn compute(input: &ImpactInput) -> Result<ImpactOutput, RoleError> {
    let p: Vec<f64> = input.records.iter().map(|r| r.p).collect();
    let q = benjamini_hochberg(&p)?;
    let mut out = Vec::with_capacity(input.records.len());
    for (i, r) in input.records.iter().enumerate() {
        let mut pr = priority_of(r)?;
        pr.q = q[i];
        out.push(pr);
    }
    out.sort_by(|a, b| {
        b.priority
            .partial_cmp(&a.priority)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    Ok(ImpactOutput {
        schema: SCHEMA_IMPACT.to_string(),
        n: out.len(),
        priorities: out,
    })
}

#[cfg(test)]
mod tests;
