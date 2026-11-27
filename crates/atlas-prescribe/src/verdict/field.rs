//! `atlas.field.probe/1` 的只读消费视图。
//!
//! 投影场由 Python 侧测量（前向 / 梯度 / 路径 / 随机子空间），这里只解析
//! verdict 需要的字段，并把「结构覆盖 / 容量 / 路径冲突」算成可判定的读数。
//! **没有测量就不补数**：缺字段返回 None，由判定层落成 `needs_probe`。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::operator::{field_role, OperatorKind};

/// 投影场产物的 schema 标识。
pub const SCHEMA_FIELD_PROBE: &str = "atlas.field.probe/1";

/// 投影场产物（只取判定所需字段）。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FieldArtifact {
    /// schema 标识，必须等于 [`SCHEMA_FIELD_PROBE`]。
    pub schema: String,
    /// 模型摘要。
    pub model: FieldModel,
    /// 语料摘要。
    pub corpus: FieldCorpus,
    /// 汇总读数。
    pub summary: FieldSummary,
    /// 测量口径的自由文本（`null` 里带秩）。
    #[serde(default)]
    pub field: BTreeMap<String, String>,
    /// 逐模块读数。
    pub modules: Vec<FieldModule>,
}

/// 模型摘要。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FieldModel {
    /// 模型 spec。
    pub id: String,
}

/// 语料摘要。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FieldCorpus {
    /// 语料 id。
    pub id: String,
}

/// 汇总读数；用来校验逐模块重算没有读错字段。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FieldSummary {
    /// 全部目标能量（weight 参数，排除 norm）。
    pub target_energy_total: f64,
    /// LoRA 结构掩码覆盖的能量占比。
    pub reachable_energy_frac: f64,
}

/// 逐模块读数。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FieldModule {
    /// 模块全名；coverage 矩阵按它落盘。
    #[serde(default)]
    pub module: String,
    /// 角色短名（`attn` / `mlp` / `ssm` / `embed` / `head` / `norm` / `other`）。
    pub role: String,
    /// 该模块的权重参数数；norm 等非 weight 模块为 0。
    #[serde(default)]
    pub weight_numel: f64,
    /// 所在层；embed 为 -1，norm/head 可能为 null。
    #[serde(default)]
    pub layer: Option<i32>,
    /// 目标梯度（soft-label CE）的 per-parameter RMS。
    pub target_rms_weight: f64,
    /// 响应梯度（hard-label CE）的 per-parameter RMS；旧场没有时为 None。
    #[serde(default)]
    pub response_rms_weight: Option<f64>,
    /// LoRA 结构掩码是否覆盖（`train_lora.py` 的选择）。
    #[serde(default)]
    pub reach_lora: u8,
    /// 秩-r 目标子空间能量占比（实测秩由 `field.null` 声明）。
    #[serde(default)]
    pub best_capture_r: Option<f64>,
    /// 同秩随机子空间能量占比（多 seed 均值）。
    #[serde(default)]
    pub random_capture_r: Option<f64>,
    /// 响应方向与 A/B 路径方向的余弦。
    #[serde(default)]
    pub cos_response_path: Option<f64>,
}

impl FieldArtifact {
    /// 校验 schema、模块非空、能量总量自洽。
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
        let total = module_energy_total(&self.modules);
        if total <= 0.0 || !total.is_finite() {
            return Err("目标能量总量必须为有限正数".to_string());
        }
        let declared = self.summary.target_energy_total;
        if (total - declared).abs() > 1e-6 * declared.max(1.0) {
            return Err(format!(
                "逐模块重算能量 {total:.6} 与 summary {declared:.6} 不一致"
            ));
        }
        Ok(())
    }

    /// 实测秩：从 `field.null` 的 `rank-8` 描述解析；解析不到返回 None。
    pub fn measured_rank(&self) -> Option<usize> {
        self.field.get("null").and_then(|s| parse_rank(s))
    }
}

/// 从 `random rank-8 subspace capture` 这类描述里取秩。
fn parse_rank(text: &str) -> Option<usize> {
    let idx = text.find("rank-")?;
    let digits: String = text[idx + 5..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// 单模块目标能量：`rms² × weight_numel`；与投影场脚本同一口径。
pub fn module_energy(m: &FieldModule) -> f64 {
    m.target_rms_weight * m.target_rms_weight * m.weight_numel
}

fn module_energy_total(modules: &[FieldModule]) -> f64 {
    modules.iter().map(module_energy).sum()
}

/// 单个算子的结构覆盖、容量与路径读数。
#[derive(Debug, Clone, PartialEq)]
pub struct ReachStats {
    /// 逐角色能量。
    pub role_energy: BTreeMap<String, f64>,
    /// 目标角色能量 / 分母。
    pub struct_reach: f64,
    /// 未覆盖角色 → 能量占比。
    pub gaps: BTreeMap<String, f64>,
    /// 容量读数；缺测或秩不一致时为 None。
    pub capacity: Option<CapacityStats>,
    /// 目标模块的路径冲突（能量加权 cos(response, path)）。
    pub path_conflict: Option<f64>,
}

/// 秩-r 容量读数。
#[derive(Debug, Clone, PartialEq)]
pub struct CapacityStats {
    /// 实测秩。
    pub r: usize,
    /// 能量加权的 best rank-r capture。
    pub value: f64,
    /// 同秩随机子空间 capture 的加权均值。
    pub null_mean: f64,
}

impl ReachStats {
    /// 计算一个算子的结构读数。
    ///
    /// `target_roles` 是代数角色；映射不到投影场桶的角色会让 `total` 不变、
    /// `covered` 不增，因此会自然落进 gaps 并被判定层拒绝。
    pub fn compute<S: AsRef<str>>(
        field: &FieldArtifact,
        kind: OperatorKind,
        target_roles: &[S],
        operator_rank: Option<usize>,
    ) -> Self {
        let mut role_energy: BTreeMap<String, f64> = BTreeMap::new();
        for m in &field.modules {
            *role_energy.entry(m.role.clone()).or_insert(0.0) += module_energy(m);
        }
        let total_energy: f64 = role_energy
            .iter()
            .filter(|(role, _)| role.as_str() != "head" && role.as_str() != "norm")
            .map(|(_, e)| *e)
            .sum();
        let target_field_roles: Vec<&str> = target_roles
            .iter()
            .map(|r| field_role(r.as_ref()))
            .collect();
        let covered: f64 = target_field_roles
            .iter()
            .filter_map(|role| role_energy.get(*role))
            .sum();
        let struct_reach = if total_energy > 0.0 {
            covered / total_energy
        } else {
            0.0
        };
        let mut gaps = BTreeMap::new();
        if total_energy > 0.0 {
            for (role, energy) in &role_energy {
                if role == "head" || role == "norm" {
                    continue;
                }
                if target_field_roles.iter().any(|r| r == role) {
                    continue;
                }
                gaps.insert(role.clone(), energy / total_energy);
            }
        }
        let measured_rank = field.measured_rank();
        let capacity = capacity_for(
            field,
            kind,
            &target_field_roles,
            operator_rank,
            measured_rank,
        );
        let path_conflict = path_conflict_for(field, &target_field_roles);
        Self {
            role_energy,
            struct_reach,
            gaps,
            capacity,
            path_conflict,
        }
    }
}

fn capacity_for(
    field: &FieldArtifact,
    kind: OperatorKind,
    target_roles: &[&str],
    operator_rank: Option<usize>,
    measured_rank: Option<usize>,
) -> Option<CapacityStats> {
    let field_rank = measured_rank?;
    // 秩由测量自身给出时（切空间算子省略秩），容量就是「该测量秩下的
    // best capture vs 同秩随机」；不把某次实验的秩写进算子常量。
    // 函数类与支撑算子没有低秩容量口径。
    let op_rank = match (operator_rank, kind) {
        (Some(rank), _) => rank,
        (None, OperatorKind::Tangent) => field_rank,
        (None, _) => return None,
    };
    if op_rank != field_rank {
        return None;
    }
    let mut num = 0.0;
    let mut den = 0.0;
    let mut null_num = 0.0;
    let mut null_den = 0.0;
    for m in &field.modules {
        if !target_roles.contains(&m.role.as_str()) {
            continue;
        }
        let energy = module_energy(m);
        if energy <= 0.0 {
            continue;
        }
        if let Some(best) = m.best_capture_r {
            num += energy * best;
            den += energy;
        }
        if let Some(null) = m.random_capture_r {
            null_num += energy * null;
            null_den += energy;
        }
    }
    if den <= 0.0 {
        return None;
    }
    Some(CapacityStats {
        r: op_rank,
        value: num / den,
        null_mean: if null_den > 0.0 {
            null_num / null_den
        } else {
            0.0
        },
    })
}

fn path_conflict_for(field: &FieldArtifact, target_roles: &[&str]) -> Option<f64> {
    let mut num = 0.0;
    let mut den = 0.0;
    for m in &field.modules {
        if !target_roles.contains(&m.role.as_str()) {
            continue;
        }
        let energy = module_energy(m);
        if energy <= 0.0 {
            continue;
        }
        let Some(cos) = m.cos_response_path else {
            continue;
        };
        num += energy * cos;
        den += energy;
    }
    if den > 0.0 {
        Some(num / den)
    } else {
        None
    }
}

#[cfg(test)]
mod tests;
