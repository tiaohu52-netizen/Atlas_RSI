//! 声明巡检：把「声明里有什么、引用了什么、提供了多少真实值」变成
//! 可消费的报告。
//!
//! 为什么需要它：v4 引入了变量 `A`、条件 `D`、理想 / 轨迹 / 投影与直接
//! 提供的测量；如果这些字段只能被 `plan` 间接吃掉，模型就无法在生成计划
//! **之前**看到自己的声明是否 grounded。巡检只读，不生成计划、不判定好坏。
//!
//! 报告里的每个计数都直接来自声明本身；缺值就是 `missing`，不补 0。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::v4::{group_measurements, DeclarationV4, MeasurementIdentity};

/// 巡检报告的 schema 标识。
pub const SCHEMA_DECLARATION_INSPECTION: &str = "atlas.declaration_inspection/1";

fn default_inspection_schema() -> String {
    SCHEMA_DECLARATION_INSPECTION.to_string()
}

/// 一组同身份测量：下游可据此判断「能不能放在一起比」。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementGroup {
    /// 测量身份。
    pub identity: MeasurementIdentity,
    /// 该身份下的测量条数。
    pub n: usize,
    /// 其中有真实值（`value` 或 `digest`）的条数。
    pub n_provided: usize,
}

/// 声明巡检报告。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DeclarationInspection {
    /// schema 标识（`atlas.declaration_inspection/1`）。
    #[serde(default = "default_inspection_schema")]
    pub schema: String,
    /// 模型 spec。
    pub model: String,
    /// 声明自身的 schema 标识（`/3` 或 `/4`）。
    pub declaration_schema: String,
    /// 模型自报的通路条数。
    pub n_pathways_declared: usize,
    /// 由空间节点派生出的通路条数。
    pub n_pathways_derived: usize,
    /// 可观测量条数。
    pub n_observables: usize,
    /// 空间节点条数；没有 space 时为 0。
    pub n_space_nodes: usize,
    /// 变量 `A` 引用条数。
    pub n_variables: usize,
    /// 条件 `D` 引用条数。
    pub n_conditions: usize,
    /// 理想模型引用条数。
    pub n_ideals: usize,
    /// 理想轨迹引用条数。
    pub n_trajectories: usize,
    /// 投影引用条数。
    pub n_projections: usize,
    /// 提案条数。
    pub n_proposals: usize,
    /// 消费方条数。
    pub n_consumers: usize,
    /// 测量条数。
    pub n_measurements: usize,
    /// 有真实值的测量条数。
    pub n_measurements_provided: usize,
    /// 引用不成立 / 无真实值的全部问题（不是首条）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reference_violations: Vec<String>,
    /// 按测量身份分组。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measurement_groups: Vec<MeasurementGroup>,
}

impl DeclarationInspection {
    /// 由声明生成巡检报告；只读，不修改声明。
    pub fn of(declaration: &DeclarationV4) -> Self {
        Self::of_with_source(declaration, &declaration.schema)
    }

    /// 同 [`Self::of`]，但显式记录**来源** schema。
    ///
    /// v3 输入会被升级成 v4 内存对象；不记录来源就会让 `/3` 产物看起来
    /// 像 `/4` 产物，丢掉「这份声明原本报了什么版本」这一事实。
    pub fn of_with_source(declaration: &DeclarationV4, source_schema: &str) -> Self {
        let groups = group_measurements(declaration)
            .into_iter()
            .map(|(identity, measurements)| MeasurementGroup {
                identity,
                n: measurements.len(),
                n_provided: measurements
                    .iter()
                    .filter(|measurement| {
                        measurement.value.is_some() || measurement.digest.is_some()
                    })
                    .count(),
            })
            .collect();
        Self {
            schema: SCHEMA_DECLARATION_INSPECTION.to_string(),
            model: declaration.model.clone(),
            declaration_schema: source_schema.to_string(),
            n_pathways_declared: declaration.pathways.len(),
            n_pathways_derived: declaration.derived_pathways().len(),
            n_observables: declaration.observables.len(),
            n_space_nodes: declaration
                .space
                .as_ref()
                .map(|space| space.nodes.len())
                .unwrap_or(0),
            n_variables: declaration.variables.len(),
            n_conditions: declaration.conditions.len(),
            n_ideals: declaration.ideals.len(),
            n_trajectories: declaration.trajectories.len(),
            n_projections: declaration.projections.len(),
            n_proposals: declaration.proposals.len(),
            n_consumers: declaration.consumers.len(),
            n_measurements: declaration.measurements.len(),
            n_measurements_provided: declaration.provided_measurements().len(),
            reference_violations: declaration.reference_violations(),
            measurement_groups: groups,
        }
    }

    /// 人读摘要（一行一项，不隐藏问题）。
    pub fn summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("model: {}\n", self.model));
        out.push_str(&format!("declaration: {}\n", self.declaration_schema));
        out.push_str(&format!(
            "pathways: {} declared / {} derived\n",
            self.n_pathways_declared, self.n_pathways_derived
        ));
        out.push_str(&format!("observables: {}\n", self.n_observables));
        out.push_str(&format!("space nodes: {}\n", self.n_space_nodes));
        out.push_str(&format!(
            "variables/conditions: {}/{}\n",
            self.n_variables, self.n_conditions
        ));
        out.push_str(&format!(
            "ideals/trajectories/projections: {}/{}/{}\n",
            self.n_ideals, self.n_trajectories, self.n_projections
        ));
        out.push_str(&format!(
            "proposals/consumers: {}/{}\n",
            self.n_proposals, self.n_consumers
        ));
        out.push_str(&format!(
            "measurements: {} ({} with real values)\n",
            self.n_measurements, self.n_measurements_provided
        ));
        if self.reference_violations.is_empty() {
            out.push_str("reference violations: none\n");
        } else {
            out.push_str(&format!(
                "reference violations: {}\n",
                self.reference_violations.len()
            ));
            for violation in &self.reference_violations {
                out.push_str(&format!("  - {violation}\n"));
            }
        }
        for group in &self.measurement_groups {
            let identity = &group.identity;
            out.push_str(&format!(
                "measurement group [{} | {} | {} | {} | {} | {} | {} | {}] n={} provided={}\n",
                identity.quantity,
                identity.pathway,
                identity.condition,
                identity.variable,
                identity.estimator,
                identity.scope,
                identity.unit,
                identity.model,
                group.n,
                group.n_provided
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests;
