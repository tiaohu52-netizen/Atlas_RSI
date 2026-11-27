//! 空间诊断：把「声明了什么 / 缺什么 / 需要什么后端」摊开。
//!
//! 诊断**不补值、不判好坏**：它只报告三件事——grounded 关系是否成立（`violations`）、
//! 哪些实体**没有任何可取 / 可构造的边**（`missing`）、哪些需要 Atlas 当前没有的能力
//! （`needs_backend`）。计算与判断由下游消费方按真实测量完成。
//!
//! `missing` 只用于「声明里没有任何可取的边」，不用于保护声明 schema 的字段完整性：
//! 构造类实体（理想 / 轨迹 / 投影）的值来自构造器与估计器，不要求内联载荷；
//! 切片类实体（参数 / 向量）的值在模型里，要求声明指出它在哪。

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{CapabilityDecl, ModelSpace, SpaceStatus, SCHEMA_SPACE_DIAGNOSIS};

/// 一条缺口：实体 id、实体种类、状态、原因。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpaceGap {
    /// 实体 id。
    pub id: String,
    /// 实体种类（`node` / `parameter` / `vector` / ...）。
    pub entity: String,
    /// 状态：`missing` 或 `needs_backend`。
    pub status: SpaceStatus,
    /// 原因（缺什么、需要什么）。
    pub reason: String,
}

/// 空间诊断产物（`atlas.space_diagnosis/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpaceDiagnosis {
    /// schema 标识。
    #[serde(default = "default_schema")]
    pub schema: String,
    /// 模型 id。
    pub model: String,
    /// grounded 引用是否全部成立（缺口不影响 ok；违规才影响）。
    pub ok: bool,
    /// 节点数。
    pub n_nodes: usize,
    /// 参数切片数。
    pub n_parameters: usize,
    /// 向量数。
    pub n_vectors: usize,
    /// 变量数。
    pub n_variables: usize,
    /// 条件数。
    pub n_conditions: usize,
    /// 理想 / 轨迹 / 投影数。
    pub n_ideals: usize,
    /// 理想轨迹数。
    pub n_trajectories: usize,
    /// 投影数。
    pub n_projections: usize,
    /// 局部单位数。
    #[serde(default)]
    pub n_units: usize,
    /// 引用违规；每条含实体与修法。
    pub violations: Vec<String>,
    /// 缺口。
    pub gaps: Vec<SpaceGap>,
    /// 实体 id → 种类（供下游寻址）。
    pub entities: BTreeMap<String, String>,
}

fn default_schema() -> String {
    SCHEMA_SPACE_DIAGNOSIS.to_string()
}

/// 诊断一份模型空间。
pub fn diagnose(space: &ModelSpace) -> SpaceDiagnosis {
    let mut violations = Vec::new();
    let mut gaps = Vec::new();
    let mut entities: BTreeMap<String, String> = BTreeMap::new();
    let mut seen = BTreeSet::new();

    let mut register = |id: &str, entity: &str, violations: &mut Vec<String>| {
        if !seen.insert(id.to_string()) {
            violations.push(format!(
 "实体 id `{id}` 重复（{entity}）；实体 id 必须全局唯一，请改名或合并"
            ));
        }
        entities.insert(id.to_string(), entity.to_string());
    };

    for node in &space.nodes {
 register(&node.id, "node", &mut violations);
        if node
            .dtype
            .as_ref()
            .is_some_and(|dtype| dtype.byte_len().is_none())
        {
            gaps.push(SpaceGap {
                id: node.id.clone(),
 entity: "node".to_string(),
                status: SpaceStatus::NeedsBackend,
 reason: "节点 dtype Atlas 不认识；需要能解释该 dtype 的后端".to_string(),
            });
        }
    }
    for parameter in &space.parameters {
 register(&parameter.id, "parameter", &mut violations);
        dtype_gap(
            &parameter.id,
 "parameter",
            parameter.dtype.as_ref(),
            &mut gaps,
        );
        // 载荷地址只有两种完整形态：内联 `value`，或 `store` + `digest` 内容寻址。
        // 后者 Atlas 自己按 `atlas-store` 取（见 atlas-compute 的 `read_from_store`），
        // 所以带了这两段就不是缺口。只有 `digest`（没有落点）或只有 `store`（没有摘要）
        // 都是不完整地址。
        if parameter.value.is_none()
            && !(parameter.digest.is_some() && parameter.store.is_some())
        {
            gaps.push(SpaceGap {
                id: parameter.id.clone(),
 entity: "parameter".to_string(),
                status: SpaceStatus::Missing,
 reason: "参数切片没有任何可取的载荷地址（内联 `value`，或 `store` + `digest` 内容寻址）；值在模型里，但声明没说它在哪——Atlas 不补 0，也不凭 id 去猜"
                    .to_string(),
            });
        }
    }
    for vector in &space.vectors {
 register(&vector.id, "vector", &mut violations);
 dtype_gap(&vector.id, "vector", vector.dtype.as_ref(), &mut gaps);
        if vector.value.is_none() && !(vector.digest.is_some() && vector.store.is_some()) {
            gaps.push(SpaceGap {
                id: vector.id.clone(),
 entity: "vector".to_string(),
                status: SpaceStatus::Missing,
 reason: "向量没有任何可取的载荷地址（内联 `value`，或 `store` + `digest` 内容寻址）；Atlas 不补 0，也不凭 id 去猜"
                    .to_string(),
            });
        }
    }
    for variable in &space.variables {
 register(&variable.id, "variable", &mut violations);
        if variable.targets.is_empty() {
            gaps.push(SpaceGap {
                id: variable.id.clone(),
 entity: "variable".to_string(),
                status: SpaceStatus::Missing,
 reason: "变量没有作用目标；挂载位置未知".to_string(),
            });
        }
    }
    for condition in &space.conditions {
 register(&condition.id, "condition", &mut violations);
        if condition.source.is_none() && condition.fields.is_empty() {
            gaps.push(SpaceGap {
                id: condition.id.clone(),
 entity: "condition".to_string(),
                status: SpaceStatus::Missing,
 reason: "数据条件没有来源也没有字段；无法定位真实数据".to_string(),
            });
        }
    }
    for ideal in &space.ideals {
 register(&ideal.id, "ideal", &mut violations);
        // 理想参照的值是**构造**出来的（`atlas.ideal/1`：n-gram 绝对上限 / 类内上限 /
        // 可达性），不是从模型读的。所以要求内联值是范畴错误；真正的前提是构造有输入：
        // `reference` 指明语料 / 构造器，或已经算好内联进来。
        if ideal.reference.is_none() && ideal.value.is_none() && ideal.digest.is_none() {
            gaps.push(SpaceGap {
                id: ideal.id.clone(),
 entity: "ideal".to_string(),
                status: SpaceStatus::Missing,
                reason: format!(
 "理想参照的构造种类是 `{}`，但既没有 `reference` 指明语料 / 构造器输入，也没有内联值——没有输入就构造不出值（零训练构造，不是从模型读）",
                    ideal.kind.as_str()
                ),
            });
        }
    }
    for trajectory in &space.trajectories {
 register(&trajectory.id, "trajectory", &mut violations);
        if trajectory.rungs.is_empty() {
            gaps.push(SpaceGap {
                id: trajectory.id.clone(),
 entity: "trajectory".to_string(),
                status: SpaceStatus::Missing,
 reason: "理想轨迹没有任何档位（`rungs` 为空）；集合值路径为空，没有可比较的档。档位由 `kind` 声明的构造给出，不是从模型读的"
                    .to_string(),
            });
        }
    }
    for unit in &space.units {
 register(&unit.id, "unit", &mut violations);
    }
    for projection in &space.projections {
 register(&projection.id, "projection", &mut violations);
        // 投影的值由 `estimator` 作用在 `source` 上**导出**，不是读出来的；
        // 所以内联值 / digest 不是它的前提（那是范畴错误）。它的前提是 source / target
        // 都 grounded——那已经作为违规在上面的循环里检查。
    }

    let node_ids: BTreeSet<&str> = space.nodes.iter().map(|n| n.id.as_str()).collect();
    for edge in &space.edges {
        if !node_ids.contains(edge.from.as_str()) {
            violations.push(format!(
 "连线起点 `{}` 不是已声明节点；请在 nodes 里补上该节点或改 from",
                edge.from
            ));
        }
        if !node_ids.contains(edge.to.as_str()) {
            violations.push(format!(
 "连线终点 `{}` 不是已声明节点；请在 nodes 里补上该节点或改 to",
                edge.to
            ));
        }
    }
    for parameter in &space.parameters {
        if let Some(node) = &parameter.node {
            if !node_ids.contains(node.as_str()) {
                violations.push(format!(
 "参数 `{}` 指向未声明节点 `{node}`；请补节点或改 node",
                    parameter.id
                ));
            }
        }
    }
    for vector in &space.vectors {
        if let Some(node) = &vector.node {
            if !node_ids.contains(node.as_str()) {
                violations.push(format!(
 "向量 `{}` 指向未声明节点 `{node}`；请补节点或改 node",
                    vector.id
                ));
            }
        }
    }
    for variable in &space.variables {
        for target in &variable.targets {
            if !node_ids.contains(target.as_str()) {
                violations.push(format!(
 "变量 `{}` 的作用目标 `{target}` 不是已声明节点；请补节点或改 targets",
                    variable.id
                ));
            }
        }
    }
    for trajectory in &space.trajectories {
        if let Some(ideal) = &trajectory.ideal {
            if !space.ideals.iter().any(|candidate| &candidate.id == ideal) {
                violations.push(format!(
 "轨迹 `{}` 依据的理想 `{ideal}` 未声明；请补 ideal 或改引用",
                    trajectory.id
                ));
            }
        }
    }
    for projection in &space.projections {
        if !entities.contains_key(&projection.source) {
            violations.push(format!(
 "投影 `{}` 的 source `{}` 不是已声明实体；请补实体或改 source",
                projection.id, projection.source
            ));
        }
        if !entities.contains_key(&projection.target) {
            violations.push(format!(
 "投影 `{}` 的 target `{}` 不是已声明实体；请补实体或改 target",
                projection.id, projection.target
            ));
        }
    }

    let region_ids: BTreeSet<&str> = space
        .nodes
        .iter()
        .map(|item| item.id.as_str())
        .chain(space.parameters.iter().map(|item| item.id.as_str()))
        .chain(space.vectors.iter().map(|item| item.id.as_str()))
        .collect();
    let unit_ids: BTreeSet<&str> = space.units.iter().map(|item| item.id.as_str()).collect();
    for unit in &space.units {
        if unit.region.is_empty() {
            gaps.push(SpaceGap {
                id: unit.id.clone(),
 entity: "unit".to_string(),
                status: SpaceStatus::Missing,
 reason: "unit 没有 region；局部单位不能是空壳".to_string(),
            });
        }
        for id in &unit.region {
            if !region_ids.contains(id.as_str()) {
                violations.push(format!(
 "unit `{}` 的 region `{id}` 不是已声明节点/参数/向量；请补实体或改 region",
                    unit.id
                ));
            }
        }
        for id in unit
            .boundary
            .upstream_units
            .iter()
            .chain(unit.boundary.downstream_units.iter())
        {
            if !unit_ids.contains(id.as_str()) {
                violations.push(format!(
 "unit `{}` 的边界引用 `{id}` 不是已声明 unit；请补 unit 或改引用",
                    unit.id
                ));
            }
        }
        for id in &unit.boundary.bypasses {
            if !region_ids.contains(id.as_str()) && !unit_ids.contains(id.as_str()) {
                violations.push(format!(
 "unit `{}` 的 bypass `{id}` 既不是实体也不是 unit；请补声明",
                    unit.id
                ));
            }
        }
    }

    for capability in &space.capabilities {
        capability_gap(capability, &mut gaps);
    }

    SpaceDiagnosis {
        schema: SCHEMA_SPACE_DIAGNOSIS.to_string(),
        model: space.model.id.clone(),
        ok: violations.is_empty(),
        n_nodes: space.nodes.len(),
        n_parameters: space.parameters.len(),
        n_vectors: space.vectors.len(),
        n_variables: space.variables.len(),
        n_conditions: space.conditions.len(),
        n_ideals: space.ideals.len(),
        n_trajectories: space.trajectories.len(),
        n_projections: space.projections.len(),
        n_units: space.units.len(),
        violations,
        gaps,
        entities,
    }
}

fn dtype_gap(id: &str, entity: &str, dtype: Option<&atlas_core::DType>, gaps: &mut Vec<SpaceGap>) {
    if let Some(dtype) = dtype {
        if dtype.byte_len().is_none() {
            gaps.push(SpaceGap {
                id: id.to_string(),
                entity: entity.to_string(),
                status: SpaceStatus::NeedsBackend,
                reason: format!(
 "dtype `{}` Atlas 不认识宽度；需要能解释它的后端，不能猜字节",
                    dtype.as_str()
                ),
            });
        }
    }
}

fn capability_gap(capability: &CapabilityDecl, gaps: &mut Vec<SpaceGap>) {
    if capability.status == SpaceStatus::Ready {
        return;
    }
    gaps.push(SpaceGap {
        id: capability.pathway.clone(),
 entity: "capability".to_string(),
        status: capability.status.clone(),
        reason: capability
            .reason
            .clone()
 .unwrap_or_else(|| format!("量 `{}` 不可计算（模型自报）", capability.quantity)),
    });
}

impl SpaceDiagnosis {
    /// 一眼可读的摘要（给 CLI 文本输出）。
    pub fn summary(&self) -> String {
        let mut out = format!(
 "模型 {}：{} 节点 / {} 参数 / {} 向量 / {} 变量 / {} 条件 / {} 理想 / {} 轨迹 / {} 投影；引用{}",
            self.model,
            self.n_nodes,
            self.n_parameters,
            self.n_vectors,
            self.n_variables,
            self.n_conditions,
            self.n_ideals,
            self.n_trajectories,
            self.n_projections,
            if self.ok { "成立" } else { "不成立" }
        );
        for violation in &self.violations {
            out.push_str("\n[违规] ");
            out.push_str(violation);
        }
        for gap in &self.gaps {
            out.push_str(&format!(
 "\n[{}] {} `{}`：{}",
                gap.status.as_str(),
                gap.entity,
                gap.id,
                gap.reason
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod unit_diagnose_tests;
