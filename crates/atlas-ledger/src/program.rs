//! 可读数学：函数账本 + 程序账本。
//!
//! 函数层：`Δh = J Δθ + O(Δθ²)`，`I_f(z) = -g_f^T G^{-1} g_z`。
//! 程序层：模块卡 `(J_m, R_m, g_m, c_m, path_m, null_m, r_m)`。
//!
//! 规则：**函数层效应必须落到程序层路径**；落不上就是 `unknown`，
//! 落到多个模块就是 `distributed`，不强行解释。程序层高 reach 若没有
//! 函数层效应，单独列进 `uncovered_high_reach`，提示“可测但未解释”。

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cost::Cost;
use crate::error::LedgerError;

/// 程序账本的 schema 标识。
pub const SCHEMA_PROGRAM_LEDGER: &str = "atlas.program_ledger/1";

/// 模块卡。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModuleCard {
    /// 模块 id。
    pub id: String,
    /// 模块名。
    pub name: String,
    /// `J_m`：输出维 × 参数维。
    pub jacobian: Vec<Vec<f64>>,
    /// `R_m`：输出响应。
    pub response: Vec<f64>,
    /// `g_m`：参数梯度。
    pub gradient: Vec<f64>,
    /// `c_m`：成本。
    pub cost: Cost,
    /// `path_m`：程序层路径。
    pub path: Vec<String>,
    /// `null_m`：匹配 null。
    #[serde(default)]
    pub null: Option<Value>,
    /// `r_m`：一阶有效半径。
    #[serde(default)]
    pub radius: Option<f64>,
    /// 程序层 reach。
    #[serde(default)]
    pub reach: f64,
}

/// 函数层效应。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FunctionEffect {
    /// 效应 id。
    pub id: String,
    /// 函数名。
    pub function: String,
    /// 效应值。
    pub value: f64,
    /// 单位。
    pub unit: String,
    /// 指定模块 id（可选）。
    #[serde(default)]
    pub module: Option<String>,
    /// 指定程序路径（可选）。
    #[serde(default)]
    pub path: Vec<String>,
    /// 备注。
    #[serde(default)]
    pub note: Option<String>,
}

/// 落层状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MappingStatus {
    /// 落到唯一模块。
    Mapped,
    /// 落到多个模块（分布式）。
    Distributed,
    /// 落不上。
    Unknown,
}

/// 已落层的效应。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MappedEffect {
    /// 效应 id。
    pub id: String,
    /// 函数名。
    pub function: String,
    /// 效应值。
    pub value: f64,
    /// 单位。
    pub unit: String,
    /// 落层状态。
    pub status: MappingStatus,
    /// 命中的模块 id 列表。
    pub modules: Vec<String>,
    /// 命中的程序路径。
    pub path: Vec<String>,
    /// 说明。
    #[serde(default)]
    pub note: Option<String>,
}

/// 覆盖率。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct Coverage {
    /// 唯一落层数。
    pub mapped: usize,
    /// 分布式数。
    pub distributed: usize,
    /// 落不上数。
    pub unknown: usize,
}

/// 程序账本。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProgramLedger {
    /// schema 标识。
    #[serde(default = "ledger_schema")]
    pub schema: String,
    /// 模型。
    pub model: String,
    /// 程序名。
    pub program: String,
    /// 高 reach 的判定阈值。
    #[serde(default = "default_reach_floor")]
    pub reach_floor: f64,
    /// 模块卡。
    pub modules: Vec<ModuleCard>,
    /// 函数层效应（输入）。
    #[serde(default)]
    pub function_effects: Vec<FunctionEffect>,
    /// 落层结果（输出）。
    #[serde(default)]
    pub effects: Vec<MappedEffect>,
    /// 覆盖率（输出）。
    #[serde(default)]
    pub coverage: Coverage,
    /// 高 reach 但无函数层效应的模块。
    #[serde(default)]
    pub uncovered_high_reach: Vec<String>,
}

fn ledger_schema() -> String {
    SCHEMA_PROGRAM_LEDGER.to_string()
}

fn default_reach_floor() -> f64 {
    0.05
}

/// 构建程序账本：校验模块卡、落层函数效应、找未解释的高 reach。
pub fn build(mut ledger: ProgramLedger) -> Result<ProgramLedger, LedgerError> {
    ledger.schema = SCHEMA_PROGRAM_LEDGER.to_string();
    if !ledger.reach_floor.is_finite() || ledger.reach_floor < 0.0 {
        return Err(LedgerError::invalid(
            "reach_floor",
            format!("必须为非负有限数，得到 {}", ledger.reach_floor),
        ));
    }
    let mut ids = BTreeSet::new();
    for module in &ledger.modules {
        if module.id.trim().is_empty() {
            return Err(LedgerError::invalid("modules.id", "不能为空"));
        }
        if !ids.insert(module.id.clone()) {
            return Err(LedgerError::invalid(
                "modules.id",
                format!("{} 重复", module.id),
            ));
        }
        validate_module(module)?;
    }

    let mut effects = Vec::with_capacity(ledger.function_effects.len());
    for effect in &ledger.function_effects {
        if effect.id.trim().is_empty() {
            return Err(LedgerError::invalid("function_effects.id", "不能为空"));
        }
        if !effect.value.is_finite() {
            return Err(LedgerError::NonFinite(format!(
                "function_effects.{}.value",
                effect.id
            )));
        }
        if effect.unit.trim().is_empty() {
            return Err(LedgerError::invalid(
                "function_effects.unit",
                format!("{} 的单位为空", effect.id),
            ));
        }
        effects.push(map_effect(effect, &ledger.modules));
    }

    let mut coverage = Coverage::default();
    for effect in &effects {
        match effect.status {
            MappingStatus::Mapped => coverage.mapped += 1,
            MappingStatus::Distributed => coverage.distributed += 1,
            MappingStatus::Unknown => coverage.unknown += 1,
        }
    }

    let explained: BTreeSet<&str> = effects
        .iter()
        .filter(|effect| effect.status == MappingStatus::Mapped)
        .flat_map(|effect| effect.modules.iter().map(|id| id.as_str()))
        .collect();
    let uncovered_high_reach = ledger
        .modules
        .iter()
        .filter(|module| {
            module.reach >= ledger.reach_floor && !explained.contains(module.id.as_str())
        })
        .map(|module| module.id.clone())
        .collect();

    ledger.effects = effects;
    ledger.coverage = coverage;
    ledger.uncovered_high_reach = uncovered_high_reach;
    ledger.validate()?;
    Ok(ledger)
}

fn validate_module(module: &ModuleCard) -> Result<(), LedgerError> {
    if module.path.is_empty() {
        return Err(LedgerError::invalid(
            "modules.path",
            format!("模块 {} 的 path 为空", module.id),
        ));
    }
    if module.jacobian.is_empty() {
        return Err(LedgerError::Dimension(format!(
            "模块 {} 的 J_m 为空",
            module.id
        )));
    }
    let cols = module.jacobian[0].len();
    if cols == 0 {
        return Err(LedgerError::Dimension(format!(
            "模块 {} 的 J_m 没有列",
            module.id
        )));
    }
    for (row_idx, row) in module.jacobian.iter().enumerate() {
        if row.len() != cols {
            return Err(LedgerError::Dimension(format!(
                "模块 {} 的 J_m 第 {row_idx} 行长度 {}，应为 {cols}",
                module.id,
                row.len()
            )));
        }
        for (col_idx, value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(LedgerError::NonFinite(format!(
                    "modules.{}.J_m[{row_idx}][{col_idx}]",
                    module.id
                )));
            }
        }
    }
    if module.response.len() != module.jacobian.len() {
        return Err(LedgerError::Dimension(format!(
            "模块 {} 的 R_m 长度 {}，J_m 行数 {}",
            module.id,
            module.response.len(),
            module.jacobian.len()
        )));
    }
    if module.gradient.len() != cols {
        return Err(LedgerError::Dimension(format!(
            "模块 {} 的 g_m 长度 {}，J_m 列数 {cols}",
            module.id,
            module.gradient.len()
        )));
    }
    for (i, value) in module.response.iter().enumerate() {
        if !value.is_finite() {
            return Err(LedgerError::NonFinite(format!(
                "modules.{}.R_m[{i}]",
                module.id
            )));
        }
    }
    for (i, value) in module.gradient.iter().enumerate() {
        if !value.is_finite() {
            return Err(LedgerError::NonFinite(format!(
                "modules.{}.g_m[{i}]",
                module.id
            )));
        }
    }
    module.cost.validate()?;
    if !module.reach.is_finite() || module.reach < 0.0 {
        return Err(LedgerError::invalid(
            "modules.reach",
            format!("模块 {} 的 reach 非法：{}", module.id, module.reach),
        ));
    }
    if let Some(radius) = module.radius {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(LedgerError::invalid(
                "modules.radius",
                format!("模块 {} 的 radius 非法：{radius}", module.id),
            ));
        }
    }
    Ok(())
}

fn map_effect(effect: &FunctionEffect, modules: &[ModuleCard]) -> MappedEffect {
    if let Some(module_id) = &effect.module {
        if let Some(module) = modules.iter().find(|module| &module.id == module_id) {
            return mapped(effect, vec![module.id.clone()], module.path.clone(), None);
        }
        return unknown(effect, format!("指定的模块 {module_id} 不存在"));
    }
    if effect.path.is_empty() {
        return unknown(effect, "既没有 module 也没有 path".to_string());
    }
    let hits: Vec<&ModuleCard> = modules
        .iter()
        .filter(|module| module.path == effect.path)
        .collect();
    match hits.len() {
        0 => unknown(effect, "path 没有对应模块".to_string()),
        1 => mapped(effect, vec![hits[0].id.clone()], hits[0].path.clone(), None),
        _ => MappedEffect {
            id: effect.id.clone(),
            function: effect.function.clone(),
            value: effect.value,
            unit: effect.unit.clone(),
            status: MappingStatus::Distributed,
            modules: hits.iter().map(|module| module.id.clone()).collect(),
            path: effect.path.clone(),
            note: Some(format!("同一路径命中 {} 个模块", hits.len())),
        },
    }
}

fn mapped(
    effect: &FunctionEffect,
    modules: Vec<String>,
    path: Vec<String>,
    note: Option<String>,
) -> MappedEffect {
    MappedEffect {
        id: effect.id.clone(),
        function: effect.function.clone(),
        value: effect.value,
        unit: effect.unit.clone(),
        status: MappingStatus::Mapped,
        modules,
        path,
        note: note.or_else(|| effect.note.clone()),
    }
}

fn unknown(effect: &FunctionEffect, reason: String) -> MappedEffect {
    MappedEffect {
        id: effect.id.clone(),
        function: effect.function.clone(),
        value: effect.value,
        unit: effect.unit.clone(),
        status: MappingStatus::Unknown,
        modules: Vec::new(),
        path: effect.path.clone(),
        note: Some(reason),
    }
}

impl ProgramLedger {
    /// 校验输出一致性。
    pub fn validate(&self) -> Result<(), LedgerError> {
        if self.schema != SCHEMA_PROGRAM_LEDGER {
            return Err(LedgerError::invalid(
                "schema",
                format!("应为 {SCHEMA_PROGRAM_LEDGER}，得到 {}", self.schema),
            ));
        }
        if self.effects.len() != self.function_effects.len() {
            return Err(LedgerError::Invariant(format!(
                "effects {} 条，function_effects {} 条",
                self.effects.len(),
                self.function_effects.len()
            )));
        }
        let counted = self
            .effects
            .iter()
            .map(|effect| match effect.status {
                MappingStatus::Mapped => 1usize,
                MappingStatus::Distributed => 1,
                MappingStatus::Unknown => 1,
            })
            .sum::<usize>();
        let reported = self.coverage.mapped + self.coverage.distributed + self.coverage.unknown;
        if counted != reported {
            return Err(LedgerError::Invariant(format!(
                "coverage 合计 {reported}，effects 实际 {counted}"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
