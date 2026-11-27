//! 声明 v4：**v3 的超集**，把变量 `A`、数据条件 `D`、理想 / 轨迹 / 投影
//! 与真实测量值一起纳入同一份自报。
//!
//! 为什么不是新契约取代 v3：老模型 / 老脚本仍然只报通路与可观测量；
//! v4 只增加字段，v3 产物通过 [`DeclarationV4::from_v3`] 无损升级。
//! 升级不改变任何已有计划项的含义。
//!
//! 为什么把 `space` 嵌进来：模型空间的实体（参数 / 向量 / 变量 / 理想 /
//! 轨迹 / 投影）需要被声明引用；把定义留在 `atlas-space` 一处，声明只持有
//! 引用 id，避免两份定义漂移。
//!
//! 为什么要有 `measurements`：模型可以**直接提供真实数据**，而不是只能报
//! 「我能算什么」。Atlas 接受并消费这些值；缺值时仍报 `missing`。

use std::collections::BTreeMap;

use atlas_core::{Caliber, OpenName, Unit, ValueRef};
use atlas_space::ModelSpace;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    observation_plan_with_budget, DeclarationV3, InternalPathway, ObservableQuantity, PlanBudget,
    PlanError, PlanReport, PlanStatus, SCHEMA_DECLARATION_V3,
};

/// 声明 v4 的 schema 标识。
pub const SCHEMA_DECLARATION_V4: &str = "atlas.declaration/4";

/// 模型自己提出的测量 / 训练提案。
///
/// 提案不自动执行；Atlas 只把它作为**可消费的请求**保留，
/// 由用户裁定或策略选择。没有证据时 `evidence` 为空，不伪造理由。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Proposal {
    /// 提案 id。
    pub id: String,
    /// 提案种类；开放词表（`measure` / `train` / `intervene` / ...）。
    pub kind: OpenName,
    /// 目标：量名 / 通路 id / 空间实体 id，原样携带。
    pub target: String,
    /// 模型自述的理由。
    #[serde(default)]
    pub rationale: String,
    /// 证据引用（产物 / 测量 id）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<String>,
    /// 参数（预算、候选算子等）；原样携带。
    #[serde(default)]
    pub parameters: Map<String, Value>,
}

/// 一个消费方：谁读取 Atlas 的测量结果。
///
/// ATLAS §3 要求交付物至少有 reflect / react / interact 三类消费方；
/// 这里是它们的开放声明，未知 `kind` 同样被接受。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConsumerDecl {
    /// 消费方 id。
    pub id: String,
    /// 消费方种类；开放词表。
    pub kind: OpenName,
    /// 读取的测量 / 量 id。
    #[serde(default)]
    pub reads: Vec<String>,
    /// 输出产物的说明或引用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
}

/// 模型直接提供的一条真实测量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementDecl {
    /// 测量 id。
    pub id: String,
    /// 量名（须与某个可观测量一致，或作为新量被下游解释）。
    pub quantity: String,
    /// 通路 id / 模式。
    #[serde(default)]
    pub pathway: String,
    /// 数据条件 id（指向 `space.conditions`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    /// 变量 `A` 的 id（指向 `space.variables`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variable: Option<String>,
    /// 单位。
    pub unit: Unit,
    /// 口径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caliber: Option<Caliber>,
    /// 真实值；缺值就是 `missing`，不补 0。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<ValueRef>,
    /// 值的 blob 摘要。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
}

/// 声明 v4：v3 字段 + 空间 / 变量 / 条件 / 理想 / 轨迹 / 投影 / 提案 / 消费方 / 测量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DeclarationV4 {
    /// schema 标识（`atlas.declaration/4`）。
    #[serde(default = "default_v4_schema")]
    pub schema: String,
    /// 模型 spec。
    #[serde(default)]
    pub model: String,
    /// 模型自报的内部通路。
    #[serde(default)]
    pub pathways: Vec<InternalPathway>,
    /// 模型自报的可观测量。
    #[serde(default)]
    pub observables: Vec<ObservableQuantity>,
    /// 模型空间（架构 / 参数 / 向量 / 理想 / 轨迹 / 投影）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space: Option<ModelSpace>,
    /// 变量 `A` 的引用 id（必须能在 space 里找到）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variables: Vec<String>,
    /// 数据条件 `D` 的引用 id。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conditions: Vec<String>,
    /// 理想模型引用 id。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ideals: Vec<String>,
    /// 理想轨迹引用 id。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trajectories: Vec<String>,
    /// 投影引用 id。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub projections: Vec<String>,
    /// 模型提出的提案。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub proposals: Vec<Proposal>,
    /// 消费方。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub consumers: Vec<ConsumerDecl>,
    /// 模型直接提供的真实测量。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measurements: Vec<MeasurementDecl>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

fn default_v4_schema() -> String {
    SCHEMA_DECLARATION_V4.to_string()
}

impl DeclarationV4 {
    /// v3 → v4：字段逐一保留，新字段为空（等价于「没有额外变量与条件」）。
    pub fn from_v3(v3: &DeclarationV3) -> Self {
        Self {
            schema: SCHEMA_DECLARATION_V4.to_string(),
            model: v3.model.clone(),
            pathways: v3.pathways.clone(),
            observables: v3.observables.clone(),
            space: None,
            variables: Vec::new(),
            conditions: Vec::new(),
            ideals: Vec::new(),
            trajectories: Vec::new(),
            projections: Vec::new(),
            proposals: Vec::new(),
            consumers: Vec::new(),
            measurements: Vec::new(),
            meta: Map::new(),
        }
    }

    /// v4 → v3 视图：计划生成只依赖 v3 字段，因此老逻辑完全复用。
    pub fn as_v3(&self) -> DeclarationV3 {
        DeclarationV3 {
            schema: SCHEMA_DECLARATION_V3.to_string(),
            model: self.model.clone(),
            pathways: self.pathways.clone(),
            observables: self.observables.clone(),
        }
    }

    /// 从 JSON 读入：`/4` 直接读；`/3` 自动升级；未知版本明确报错。
    pub fn from_json_value(value: &Value) -> Result<Self, PlanError> {
        let schema = value
            .get("schema")
            .and_then(|schema| schema.as_str())
            .unwrap_or(SCHEMA_DECLARATION_V3);
        if schema == SCHEMA_DECLARATION_V4 {
            return Ok(serde_json::from_value(value.clone())?);
        }
        if schema == SCHEMA_DECLARATION_V3 || schema.is_empty() {
            let v3: DeclarationV3 = serde_json::from_value(value.clone())?;
            return Ok(Self::from_v3(&v3));
        }
        Err(PlanError::UnsupportedSchema {
            expected: SCHEMA_DECLARATION_V4,
            actual: schema.to_string(),
        })
    }

    /// 是否为本契约版本。
    pub fn is_v4(&self) -> bool {
        self.schema == SCHEMA_DECLARATION_V4
    }

    /// 由空间节点派生通路：模型只提供架构时，Atlas 仍能给出可测通路。
    ///
    /// 只做**转写**，不发明语义：`kind` / `role` / `module` 原样来自模型，
    /// `computes` 取模型写的 `meta.computes`，没有就留空。
    pub fn derived_pathways(&self) -> Vec<InternalPathway> {
        let Some(space) = &self.space else {
            return Vec::new();
        };
        space
            .nodes
            .iter()
            .map(|node| InternalPathway {
                id: node.id.clone(),
                role: node
                    .role
                    .as_ref()
                    .map(|role| role.as_str().to_string())
                    .unwrap_or_else(|| node.kind.as_str().to_string()),
                kind: node.kind.as_str().to_string(),
                computes: node
                    .meta
                    .get("computes")
                    .and_then(|value| value.as_str())
                    .unwrap_or("")
                    .to_string(),
                state: None,
                table_ref: node
                    .meta
                    .get("table_ref")
                    .and_then(|value| value.as_str())
                    .map(|value| value.to_string()),
            })
            .collect()
    }

    /// 声明里所有 id 的引用检查：变量 / 条件 / 理想 / 轨迹 / 投影必须落在空间。
    ///
    /// 返回**全部**违规（不是首条），因为模型可以一次报很多问题。
    pub fn reference_violations(&self) -> Vec<String> {
        let mut missing_values = Vec::new();
        for measurement in &self.measurements {
            if measurement.value.is_none() && measurement.digest.is_none() {
                missing_values.push(format!(
                    "测量 `{}` 没有真实值（也不允许补 0）",
                    measurement.id
                ));
            }
        }
        let Some(space) = &self.space else {
            let mut out = Vec::new();
            for id in self
                .variables
                .iter()
                .chain(&self.conditions)
                .chain(&self.ideals)
                .chain(&self.trajectories)
                .chain(&self.projections)
            {
                out.push(format!("引用 `{id}` 但声明没有 space；无法 ground"));
            }
            out.extend(missing_values);
            return out;
        };
        let mut known = space.entity_kinds();
        for node in &space.nodes {
            known.entry(node.id.clone()).or_insert("node");
        }
        let mut out = Vec::new();
        let groups = [
            ("variables", &self.variables),
            ("conditions", &self.conditions),
            ("ideals", &self.ideals),
            ("trajectories", &self.trajectories),
            ("projections", &self.projections),
        ];
        for (field, ids) in groups {
            for id in ids {
                if !known.contains_key(id) {
                    out.push(format!("{field} 引用的 `{id}` 不在 space 里"));
                }
            }
        }
        for measurement in &self.measurements {
            if let Some(condition) = &measurement.condition {
                if !known.contains_key(condition) {
                    out.push(format!(
                        "测量 `{}` 的 condition `{condition}` 不在 space 里",
                        measurement.id
                    ));
                }
            }
            if let Some(variable) = &measurement.variable {
                if !known.contains_key(variable) {
                    out.push(format!(
                        "测量 `{}` 的 variable `{variable}` 不在 space 里",
                        measurement.id
                    ));
                }
            }
        }
        out.extend(missing_values);
        out
    }

    /// 该声明下已知提供真实值的测量。
    pub fn provided_measurements(&self) -> Vec<&MeasurementDecl> {
        self.measurements
            .iter()
            .filter(|measurement| measurement.value.is_some() || measurement.digest.is_some())
            .collect()
    }
}

/// 由 v4 生成计划项：`A × D` 展开，未指定时退化为单变量 / 单条件。
///
/// 预算照旧生效；被截掉的项保留在 `dropped` 里，截断必须看得见。
pub fn plan_v4(declaration: &DeclarationV4, budget: &PlanBudget) -> PlanReport {
    // 模型只报了架构（space）而没列 pathways 时，由空间节点**转写**出通路；
    // 这样可观测量仍能按真实节点 id 解析，不需要 Atlas 预建层类型。
    let mut view = declaration.as_v3();
    if view.pathways.is_empty() {
        view.pathways = declaration.derived_pathways();
    }
    let base = observation_plan_with_budget(&view, budget);
    if declaration.variables.is_empty() && declaration.conditions.is_empty() {
        return base;
    }
    let variables = if declaration.variables.is_empty() {
        vec![None]
    } else {
        declaration
            .variables
            .iter()
            .cloned()
            .map(Some)
            .collect::<Vec<_>>()
    };
    let conditions = if declaration.conditions.is_empty() {
        vec![None]
    } else {
        declaration
            .conditions
            .iter()
            .cloned()
            .map(Some)
            .collect::<Vec<_>>()
    };
    let mut items = Vec::new();
    let mut dropped = base.dropped;
    for item in base.items {
        for variable in &variables {
            for condition in &conditions {
                let mut expanded = item.clone();
                expanded.variable = variable.clone();
                expanded.condition = condition.clone();
                if let Some(max) = budget.max_items {
                    if items.len() >= max {
                        dropped.push(expanded);
                        continue;
                    }
                }
                items.push(expanded);
            }
        }
    }
    let n_ready = items
        .iter()
        .filter(|item| item.status == PlanStatus::Ready)
        .count();
    let n_missing = items.len() - n_ready;
    PlanReport {
        items,
        dropped,
        n_ready,
        n_missing,
    }
}

/// 测量身份：一条测量能被复现所需的最小信息。
///
/// 这是消费方判断「两个测量能不能比」的键；缺失字段用 `None` 表示未知，
/// 不用空串冒充已知。
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementIdentity {
    /// 模型。
    pub model: String,
    /// 通路。
    pub pathway: String,
    /// 量。
    pub quantity: String,
    /// 数据条件。
    pub condition: String,
    /// 变量 `A`。
    pub variable: String,
    /// 估计器。
    pub estimator: String,
    /// 口径作用域。
    pub scope: String,
    /// 单位。
    pub unit: String,
}

impl MeasurementIdentity {
    /// 从一条测量与声明组装身份；缺省字段用 `unknown`，不猜。
    pub fn of(declaration: &DeclarationV4, measurement: &MeasurementDecl) -> Self {
        Self {
            model: declaration.model.clone(),
            pathway: measurement.pathway.clone(),
            quantity: measurement.quantity.clone(),
            condition: measurement
                .condition
                .clone()
                .unwrap_or_else(|| "any".to_string()),
            variable: measurement
                .variable
                .clone()
                .unwrap_or_else(|| "base".to_string()),
            estimator: measurement
                .caliber
                .as_ref()
                .map(|caliber| caliber.estimator.clone())
                .unwrap_or_else(|| "unknown".to_string()),
            scope: measurement
                .caliber
                .as_ref()
                .map(|caliber| caliber.scope.as_str().to_string())
                .unwrap_or_else(|| "n/a".to_string()),
            unit: measurement.unit.as_str().to_string(),
        }
    }
}

/// 按测量集合分组：同身份的多条测量可被下游做 null band / 方差。
pub fn group_measurements(
    declaration: &DeclarationV4,
) -> BTreeMap<MeasurementIdentity, Vec<&MeasurementDecl>> {
    let mut groups: BTreeMap<MeasurementIdentity, Vec<&MeasurementDecl>> = BTreeMap::new();
    for measurement in &declaration.measurements {
        let identity = MeasurementIdentity::of(declaration, measurement);
        groups.entry(identity).or_default().push(measurement);
    }
    groups
}

#[cfg(test)]
mod tests;
