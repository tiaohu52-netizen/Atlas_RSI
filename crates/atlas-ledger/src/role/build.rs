use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::LedgerError;
use crate::linalg::{check_square, check_vec_pair, condition_number, dot, invert};
use crate::reliability::{Reliability, ReliabilityType};

use super::types::{
    DataPoint, DataScalar, MissingTriple, RoleArtifact, RoleCard, RoleStatus, ScalarProjection,
    TaskGradient, VariableGroup, SCHEMA_ROLE,
};

/// `atlas.role_build_request/1` 的 schema 标识。
pub const SCHEMA_ROLE_BUILD_REQUEST: &str = "atlas.role_build_request/1";

/// 构建 / 聚合角色卡的调用方参数（`atlas.role_build_request/1`）。
///
/// 与 CLI 同口径：单份直接构建，多份聚合；`cond_threshold` 缺省表示用各输入自带的
/// 值；`replicas` 是来源清单，缺省用输入份数。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RoleBuildRequest {
    /// 输入角色卡（`cards` 为空即声明态）。
    pub artifacts: Vec<RoleArtifact>,
    /// 条件阈值；缺省表示沿用输入自带的 `cond_threshold`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cond_threshold: Option<f64>,
    /// 来源清单（CLI 里是输入路径）；缺省由操作按份数生成。
    #[serde(default)]
    pub replicas: Vec<String>,
}

impl RoleBuildRequest {
    /// 校验并构建；空输入直接拒收。
    pub fn build(&self) -> Result<RoleArtifact, LedgerError> {
        if self.artifacts.is_empty() {
            return Err(LedgerError::Invalid(
                "角色卡输入为空：没有任何可构建的声明".to_string(),
            ));
        }
        if let Some(threshold) = self.cond_threshold {
            if !threshold.is_finite() {
                return Err(LedgerError::Invalid(format!(
                    "cond_threshold 必须是有限数，实际 {threshold}"
                )));
            }
        }
        let mut inputs = self.artifacts.clone();
        if let Some(threshold) = self.cond_threshold {
            for artifact in &mut inputs {
                artifact.cond_threshold = threshold;
            }
        }
        let mut artifact = if inputs.len() == 1 {
            super::build(inputs.remove(0))?
        } else {
            super::aggregate(&inputs)?
        };
        artifact.replicas = if self.replicas.is_empty() {
            (0..self.artifacts.len()).map(|index| format!("artifact:{index}")).collect()
        } else {
            self.replicas.clone()
        };
        Ok(artifact)
    }
}

/// 构建全部角色卡。
pub fn build(mut artifact: RoleArtifact) -> Result<RoleArtifact, LedgerError> {
    artifact.schema = SCHEMA_ROLE.to_string();
    if !artifact.cond_threshold.is_finite() || artifact.cond_threshold <= 0.0 {
        return Err(LedgerError::invalid(
            "cond_threshold",
            format!("必须 > 0，得到 {}", artifact.cond_threshold),
        ));
    }
    if let Some(radius) = artifact.linearization_radius {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(LedgerError::invalid(
                "linearization_radius",
                format!("必须 > 0，得到 {radius}"),
            ));
        }
    }
    check_unique(
        artifact.variables.iter().map(|v| v.id.as_str()),
        "variables",
    )?;
    check_unique(artifact.tasks.iter().map(|t| t.id.as_str()), "tasks")?;
    check_unique(artifact.data.iter().map(|d| d.id.as_str()), "data")?;

    let mut variable_ids = BTreeSet::new();
    for variable in &artifact.variables {
        check_square(&variable.g_vv, &format!("G({})", variable.id))?;
        variable_ids.insert(variable.id.clone());
    }
    for point in &artifact.data {
        for id in point.gradients.keys() {
            if !variable_ids.contains(id) {
                return Err(LedgerError::invalid(
                    "data.gradients",
                    format!("datum {} 引用了未知变量 {id}", point.id),
                ));
            }
        }
        if !point.loss.is_finite() {
            return Err(LedgerError::NonFinite(format!("data.{}.loss", point.id)));
        }
        for (i, value) in point.influence_profile.iter().enumerate() {
            if !value.is_finite() {
                return Err(LedgerError::NonFinite(format!(
                    "data.{}.influence_profile[{i}]",
                    point.id
                )));
            }
        }
        point.cost.validate()?;
        if let Some(band) = &point.band {
            band.validate()?;
        }
    }
    for task in &artifact.tasks {
        for id in task.gradients.keys() {
            if !variable_ids.contains(id) {
                return Err(LedgerError::invalid(
                    "tasks.gradients",
                    format!("task {} 引用了未知变量 {id}", task.id),
                ));
            }
        }
        for (id, gradient) in &task.gradients {
            for (i, value) in gradient.iter().enumerate() {
                if !value.is_finite() {
                    return Err(LedgerError::NonFinite(format!(
                        "tasks.{}.{id}[{i}]",
                        task.id
                    )));
                }
            }
        }
    }
    if let Some(projection) = &artifact.projection {
        validate_projection(projection, &artifact.tasks, &variable_ids)?;
    }

    let mut cards = Vec::new();
    let mut missing = Vec::new();
    for point in &artifact.data {
        for task in &artifact.tasks {
            for variable in &artifact.variables {
                match build_card(point, task, variable, &artifact) {
                    Ok(Some(card)) => cards.push(card),
                    Ok(None) => missing.push(MissingTriple {
                        data: point.id.clone(),
                        task: task.id.clone(),
                        variable: variable.id.clone(),
                        missing: missing_factors(point, task, variable),
                    }),
                    Err(err) => return Err(err),
                }
            }
        }
    }

    artifact.data_scalars = compute_data_scalars(&artifact, &cards);
    artifact.cards = cards;
    artifact.missing = missing;
    Ok(artifact)
}

pub(crate) fn compute_data_scalars(artifact: &RoleArtifact, cards: &[RoleCard]) -> Vec<DataScalar> {
    let Some(projection) = &artifact.projection else {
        return Vec::new();
    };
    let mut totals: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    for card in cards {
        if let (Some(scalar), true) = (
            card.scalar,
            card.projection.as_deref() == Some(projection.name.as_str()),
        ) {
            let entry = totals.entry(card.data.clone()).or_insert((0.0, 0));
            entry.0 += scalar;
            entry.1 += 1;
        }
    }
    let mut out = Vec::new();
    for point in &artifact.data {
        if let Some((value, n_cards)) = totals.remove(&point.id) {
            out.push(DataScalar {
                data: point.id.clone(),
                projection: projection.name.clone(),
                value,
                n_cards,
            });
        }
    }
    out
}
fn check_unique<'a>(ids: impl Iterator<Item = &'a str>, what: &str) -> Result<(), LedgerError> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if !seen.insert(id) {
            return Err(LedgerError::invalid(what, format!("id {id} 重复")));
        }
    }
    Ok(())
}

fn validate_projection(
    projection: &ScalarProjection,
    tasks: &[TaskGradient],
    variables: &BTreeSet<String>,
) -> Result<(), LedgerError> {
    if projection.name.trim().is_empty() {
        return Err(LedgerError::invalid("projection.name", "不能为空"));
    }
    if projection.task_weights.is_empty() || projection.variable_weights.is_empty() {
        return Err(LedgerError::invalid(
            "projection",
            "task_weights 与 variable_weights 都必须非空",
        ));
    }
    let task_ids: BTreeSet<&str> = tasks.iter().map(|t| t.id.as_str()).collect();
    for (id, weight) in &projection.task_weights {
        if !task_ids.contains(id.as_str()) {
            return Err(LedgerError::invalid(
                "projection.task_weights",
                format!("未知任务 {id}"),
            ));
        }
        if !weight.is_finite() {
            return Err(LedgerError::NonFinite(format!(
                "projection.task_weights.{id}"
            )));
        }
    }
    for (id, weight) in &projection.variable_weights {
        if !variables.contains(id) {
            return Err(LedgerError::invalid(
                "projection.variable_weights",
                format!("未知变量 {id}"),
            ));
        }
        if !weight.is_finite() {
            return Err(LedgerError::NonFinite(format!(
                "projection.variable_weights.{id}"
            )));
        }
    }
    Ok(())
}

fn missing_factors(
    point: &DataPoint,
    task: &TaskGradient,
    variable: &VariableGroup,
) -> Vec<String> {
    let mut missing = Vec::new();
    if !point.gradients.contains_key(&variable.id) {
        missing.push("g_z".to_string());
    }
    if !task.gradients.contains_key(&variable.id) {
        missing.push("g_f".to_string());
    }
    missing
}

fn build_card(
    point: &DataPoint,
    task: &TaskGradient,
    variable: &VariableGroup,
    artifact: &RoleArtifact,
) -> Result<Option<RoleCard>, LedgerError> {
    let g_z = point.gradients.get(&variable.id);
    let g_f = task.gradients.get(&variable.id);
    let (g_z, g_f) = match (g_z, g_f) {
        (Some(z), Some(f)) => (z, f),
        _ => return Ok(None),
    };
    let id = format!("role:{}:{}:{}", point.id, task.id, variable.id);
    let n = variable.g_vv.len();
    let mut note = None;
    let mut status = RoleStatus::Computed;

    if g_z.len() != n || g_f.len() != n {
        status = RoleStatus::DimensionMismatch;
        note = Some(format!(
            "G_vv 维度 {n}，g_z 长度 {}，g_f 长度 {}",
            g_z.len(),
            g_f.len()
        ));
        return Ok(Some(RoleCard {
            id,
            data: point.id.clone(),
            task: task.id.clone(),
            variable: variable.id.clone(),
            loss: point.loss,
            g_z: g_z.clone(),
            g_f: g_f.clone(),
            g_vv: variable.g_vv.clone(),
            influence_profile: point.influence_profile.clone(),
            novelty: point.novelty,
            redundancy: point.redundancy,
            role: None,
            role_samples: Vec::new(),
            scalar: None,
            projection: None,
            cond_g: None,
            radius: artifact.linearization_radius,
            reliability: Reliability {
                kind: ReliabilityType::U,
                radius: artifact.linearization_radius,
                n: point.n_seeds,
                band: point.band,
                cond_g: None,
            },
            status,
            note,
            null: point.null.clone(),
            cost: point.cost.clone(),
        }));
    }
    check_vec_pair(g_z, g_f, &format!("{id} 的 g_z/g_f"))?;

    let cond = condition_number(&variable.g_vv)?;
    let inverse = match invert(&variable.g_vv) {
        Ok(inv) => inv,
        Err(err) => {
            return Ok(Some(RoleCard {
                id,
                data: point.id.clone(),
                task: task.id.clone(),
                variable: variable.id.clone(),
                loss: point.loss,
                g_z: g_z.clone(),
                g_f: g_f.clone(),
                g_vv: variable.g_vv.clone(),
                influence_profile: point.influence_profile.clone(),
                novelty: point.novelty,
                redundancy: point.redundancy,
                role: None,
                role_samples: Vec::new(),
                scalar: None,
                projection: None,
                cond_g: None,
                radius: artifact.linearization_radius,
                reliability: Reliability {
                    kind: ReliabilityType::U,
                    radius: artifact.linearization_radius,
                    n: point.n_seeds,
                    band: point.band,
                    cond_g: None,
                },
                status: RoleStatus::Singular,
                note: Some(err.to_string()),
                null: point.null.clone(),
                cost: point.cost.clone(),
            }));
        }
    };
    let g_inv_gz = crate::linalg::mat_vec(&inverse, g_z)?;
    let role = -dot(g_f, &g_inv_gz);
    if !role.is_finite() {
        return Err(LedgerError::NonFinite(format!("R({id})")));
    }
    let cond_exceeded = cond > artifact.cond_threshold;
    if cond_exceeded {
        status = RoleStatus::CondExceeded;
        note = Some(format!(
            "cond(G)={cond:.3e} 超过阈值 {:.3e}",
            artifact.cond_threshold
        ));
    }

    let mut reliability = if point.band.is_some() || point.n_seeds.is_some() {
        Reliability {
            kind: ReliabilityType::S,
            radius: artifact.linearization_radius,
            n: point.n_seeds,
            band: point.band,
            cond_g: Some(cond),
        }
    } else {
        Reliability {
            kind: ReliabilityType::E,
            radius: artifact.linearization_radius,
            n: None,
            band: None,
            cond_g: Some(cond),
        }
    };
    if cond_exceeded && reliability.kind.rank() < ReliabilityType::U.rank() {
        reliability.kind = ReliabilityType::U;
    }

    let (scalar, projection) = match &artifact.projection {
        Some(projection) => {
            // 投影只对**显式覆盖**的 (task, variable) 存在标量；
            // 未覆盖的卡不得用 0 冒充“该投影下的零作用”。
            match (
                projection.task_weights.get(&task.id).copied(),
                projection.variable_weights.get(&variable.id).copied(),
            ) {
                (Some(wt), Some(wv)) => (Some(wt * wv * role), Some(projection.name.clone())),
                _ => (None, None),
            }
        }
        None => (None, None),
    };

    Ok(Some(RoleCard {
        id,
        data: point.id.clone(),
        task: task.id.clone(),
        variable: variable.id.clone(),
        loss: point.loss,
        g_z: g_z.clone(),
        g_f: g_f.clone(),
        g_vv: variable.g_vv.clone(),
        influence_profile: point.influence_profile.clone(),
        novelty: point.novelty,
        redundancy: point.redundancy,
        role: Some(role),
        role_samples: Vec::new(),
        scalar,
        projection,
        cond_g: Some(cond),
        radius: artifact.linearization_radius,
        reliability,
        status,
        note,
        null: point.null.clone(),
        cost: point.cost.clone(),
    }))
}
