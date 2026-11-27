//! 耦合产物（problem / solution / route / maps）的语义 lint。
//!
//! # 只复算产物自己能证明的部分
//!
//! `atlas.coupling_problem/1` 已经有 `CouplingProblem::validate()`：schema id、
//! 方向/块/约束引用、协方差矩阵形状、零分布长度、格点唯一性都在那里判过一遍。
//! 本规则**直接复用**它，不在这里重写第二份。
//!
//! `atlas.coupling_solution/1`、`atlas.coupling_route/1`、`atlas.coupling_maps/1`
//! 在 `atlas-prescribe` 里没有 `violations()`，但它们携带了求解器写进去的派生字段：
//! 逐格点状态、证书计数、区域剖面、逐层交换与总增益、算子长度。这些都能只凭
//! **同一份产物**复算。于是这里按求解器的不变量做第二遍核对——不是新增语义，
//! 而是把「生成时算对了」变成「产物字节自洽」。
//!
//! # 仍只有契约层的部分
//!
//! `atlas check` 一次只收一份产物，因此 solution 里的 `model` / `corpus` /
//! `objective` 是否真的指向 problem、route 的格点是否真的来自 solution、
//! maps 的算子顺序是否与 solution 的 `sites` 一一对应，都无法在本规则里证明。
//! 这些跨产物引用仍由契约层（字段形状）与人工复核负责，本规则不猜。

pub(super) use std::collections::{BTreeMap, BTreeSet};

pub(super) use serde::de::DeserializeOwned;
pub(super) use serde_json::Value;

pub(super) use atlas_prescribe::coupling::{
    CertificateKind, CouplingMaps, CouplingProblem, CouplingRoute, CouplingSolution, PathReport,
    RouteCertificateKind, RouteFamily, RoutePlan, SiteSolution, SiteStatus, SCHEMA_COUPLING_MAPS,
    SCHEMA_COUPLING_PROBLEM, SCHEMA_COUPLING_ROUTE, SCHEMA_COUPLING_SOLUTION,
};

pub(super) use crate::report::{violation, Violation};

pub(super) use super::{
    FIX_COUPLING, ID_COUPLING_MAPS, ID_COUPLING_PROBLEM, ID_COUPLING_ROUTE, ID_COUPLING_SOLUTION,
    TH_COUPLING,
};

/// 复数容差：JSON 往返是无损的，但手改后的十进制小数会差最后几位。
const REL_TOL: f64 = 1e-9;
/// 绝对容差，用于接近 0 的读数。
const ABS_TOL: f64 = 1e-12;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= REL_TOL * a.abs().max(b.abs()).max(1.0) + ABS_TOL
}

fn finite(value: f64) -> bool {
    value.is_finite()
}

/// 对四类耦合产物做跨字段校验。
///
/// schema 认不出时返回违规而不是空 Vec：空 Vec 会被上层当成「检查通过」，
/// 等于把没校验伪装成校验过了。
mod maps;
mod route;
mod solution;

use maps::maps_violations;
use route::route_violations;
use solution::solution_violations;

pub(crate) fn check_coupling_semantics(artifact: &Value) -> Vec<Violation> {
    let schema = artifact
        .get("schema")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let (id, messages) = match schema {
        SCHEMA_COUPLING_PROBLEM => (
            ID_COUPLING_PROBLEM,
            match parse::<CouplingProblem>(artifact) {
                // problem 的跨字段规则只有一份实现：atlas-prescribe 的 validate()。
                Ok(problem) => problem.validate().err().into_iter().collect(),
                Err(err) => vec![err],
            },
        ),
        SCHEMA_COUPLING_SOLUTION => (
            ID_COUPLING_SOLUTION,
            match parse::<CouplingSolution>(artifact) {
                Ok(solution) => solution_violations(&solution),
                Err(err) => vec![err],
            },
        ),
        SCHEMA_COUPLING_ROUTE => (
            ID_COUPLING_ROUTE,
            match parse::<CouplingRoute>(artifact) {
                Ok(route) => route_violations(&route),
                Err(err) => vec![err],
            },
        ),
        SCHEMA_COUPLING_MAPS => (
            ID_COUPLING_MAPS,
            match parse::<CouplingMaps>(artifact) {
                Ok(maps) => maps_violations(&maps),
                Err(err) => vec![err],
            },
        ),
        other => (
            ID_COUPLING_SOLUTION,
            vec![format!(
                "schema `{other}` 不是 atlas.coupling_* 四类产物之一；本规则不猜契约"
            )],
        ),
    };
    messages
        .into_iter()
        .map(|message| violation(id, TH_COUPLING, FIX_COUPLING, &message))
        .collect()
}

fn parse<T: DeserializeOwned>(artifact: &Value) -> Result<T, String> {
    serde_json::from_value::<T>(artifact.clone())
        .map_err(|err| format!("耦合产物无法按契约解析：{err}"))
}

// ---------------------------------------------------------------------------
// solution：证书 / 区域剖面 / 逐格点状态都能由字段自身复算
// ---------------------------------------------------------------------------

