//! Consistency rules for local unit results, transports and compositions.

use serde_json::Value;

use crate::report::{violation, Violation};

pub(crate) const ID_UNIT_RESULT: &str = "process.unit_result_consistent";
pub(crate) const TH_UNIT_RESULT: &str =
    "status ∈ {ok,partial,needs_backend,undetermined,error}；identity 必须完整；ok 必须有恰好 1 个 response、missing 项数=0 且 bypass=false；非 ok 必须有 >=1 条 reason";
pub(crate) const FIX_UNIT_RESULT: &str =
    "补 baseline/signal 或把状态降为 partial/undetermined；不能把缺失折叠成 ok";

pub(crate) const ID_UNIT_TRANSPORT: &str = "process.unit_transport_consistent";
pub(crate) const TH_UNIT_TRANSPORT: &str =
    "status ∈ {comparable,incomparable,undetermined}；status 与 outcome 必须一致；comparable 必须有 1 个 difference；不可比/未定 difference 项数=0；validated 必须有 >=1 个 validation_refs 和 1 个非空 domain";
pub(crate) const FIX_UNIT_TRANSPORT: &str =
    "补 transport 验证证据或把状态降为 undetermined；不可比就不相减";

pub(crate) const ID_UNIT_COMPOSITION: &str = "process.unit_composition_consistent";
pub(crate) const TH_UNIT_COMPOSITION: &str =
    "status ∈ {composable,interface_mismatch,frame_mismatch,bypass_unresolved,undetermined,error}；composable 必须有 value、components=2、value=sum+interaction 且 unexplained_residual 字段存在；非 composable 不得携带 value 且必须有 reason";
pub(crate) const FIX_UNIT_COMPOSITION: &str =
    "补两侧 response/交互项/残差，或把状态降为 undetermined；不要把未知相加";

fn parse<T: serde::de::DeserializeOwned>(
    value: &Value,
    id: &str,
    threshold: &str,
    fix: &str,
    label: &str,
) -> Result<T, Vec<Violation>> {
    serde_json::from_value(value.clone()).map_err(|error| {
        vec![violation(
            id,
            threshold,
            fix,
            &format!("无法按 {label} 解析：{error}"),
        )]
    })
}

pub(crate) fn check_unit_result(value: &Value) -> Vec<Violation> {
    let result: atlas_process::UnitResult = match parse(
        value,
        ID_UNIT_RESULT,
        TH_UNIT_RESULT,
        FIX_UNIT_RESULT,
        "atlas.unit_result/1",
    ) {
        Ok(result) => result,
        Err(error) => return error,
    };
    let push = |message: &str| violation(ID_UNIT_RESULT, TH_UNIT_RESULT, FIX_UNIT_RESULT, message);
    let mut violations = Vec::new();
    if !matches!(
        result.status.as_str(),
        "ok" | "partial" | "needs_backend" | "undetermined" | "error"
    ) {
        violations.push(push(&format!("未知 status `{}`", result.status)));
    }
    violations.extend(
        result
            .identity
            .violations("identity")
            .into_iter()
            .map(|message| push(&message)),
    );
    if result.identity.quantity.is_none() {
        violations.push(push("identity.quantity 缺失；unit result 必须声明量"));
    }
    if result.region.is_empty() {
        violations.push(push("region 为空；unit result 必须绑定声明区域"));
    }
    if result.status == "ok" {
        if result.response.is_none() {
            violations.push(push("ok 缺 response"));
        }
        if !result.missing_signals.is_empty() {
            violations.push(push("ok 仍有 missing_signals"));
        }
        if !result.missing_baseline.is_empty() {
            violations.push(push("ok 仍有 missing_baseline"));
        }
        if result.bypass_unresolved {
            violations.push(push("bypass_unresolved=true 不能报 ok"));
        }
    } else if result.reason.as_deref().unwrap_or("").trim().is_empty() {
        violations.push(push("非 ok 必须给 reason"));
    }
    if let Some(response) = &result.response {
        if !response.value.is_finite() || !response.reference.is_finite() {
            violations.push(push("response 的 value/reference 必须是有限数"));
        }
    }
    violations
}

pub(crate) fn check_unit_transport(value: &Value) -> Vec<Violation> {
    let result: atlas_process::UnitTransportResult = match parse(
        value,
        ID_UNIT_TRANSPORT,
        TH_UNIT_TRANSPORT,
        FIX_UNIT_TRANSPORT,
        "atlas.unit_transport/1",
    ) {
        Ok(result) => result,
        Err(error) => return error,
    };
    let push =
        |message: &str| violation(ID_UNIT_TRANSPORT, TH_UNIT_TRANSPORT, FIX_UNIT_TRANSPORT, message);
    let mut violations = Vec::new();
    if result.transport_id.trim().is_empty() {
        violations.push(push("transport_id 为空"));
    }
    if result.from_unit.trim().is_empty() || result.to_unit.trim().is_empty() {
        violations.push(push("from_unit/to_unit 为空"));
    }
    if result.domain.trim().is_empty() {
        violations.push(push("domain 为空；transport 必须声明适用域"));
    }
    if !matches!(
        result.transport_status.as_str(),
        "proposed" | "validated" | "invalidated"
    ) {
        violations.push(push("transport_status 必须是 proposed/validated/invalidated"));
    }
    if result.transport_status == "validated" && result.validation_refs.is_empty() {
        violations.push(push("validated transport 缺 validation_refs"));
    }
    match result.status.as_str() {
        "comparable" => {
            if !matches!(
                result.outcome.as_str(),
                "exact_equivalent"
                    | "empirical_equivalence_supported"
                    | "approximate_within_tolerance"
                    | "equivalence_rejected"
                    | "non_equivalent"
            ) {
                violations.push(push(&format!(
                    "comparable 的 outcome `{}` 不是可复算比较结论",
                    result.outcome
                )));
            }
            if result.difference.is_none() {
                violations.push(push("comparable 缺 difference"));
            }
            if result.transport_status != "validated" {
                violations.push(push("comparable 必须由 validated transport 产生"));
            }
        }
        "incomparable" => {
            if result.outcome != "incomparable" {
                violations.push(push("incomparable 的 outcome 必须是 incomparable"));
            }
            if result.difference.is_some() || result.relative_difference.is_some() {
                violations.push(push("incomparable 不得携带 difference"));
            }
            if result.reason.as_deref().unwrap_or("").trim().is_empty() {
                violations.push(push("incomparable 必须给 reason"));
            }
        }
        "undetermined" => {
            if result.outcome != "undetermined" {
                violations.push(push("undetermined 的 outcome 必须是 undetermined"));
            }
            if result.difference.is_some() || result.relative_difference.is_some() {
                violations.push(push("undetermined 不得携带 difference"));
            }
            if result.reason.as_deref().unwrap_or("").trim().is_empty() {
                violations.push(push("undetermined 必须给 reason"));
            }
        }
        other => violations.push(push(&format!("未知 status `{other}`"))),
    }
    if let Some(difference) = result.difference {
        if !difference.is_finite() {
            violations.push(push("difference 必须是有限数"));
        }
    }
    violations
}

pub(crate) fn check_unit_composition(value: &Value) -> Vec<Violation> {
    let result: atlas_process::UnitCompositionResult = match parse(
        value,
        ID_UNIT_COMPOSITION,
        TH_UNIT_COMPOSITION,
        FIX_UNIT_COMPOSITION,
        "atlas.unit_composition/1",
    ) {
        Ok(result) => result,
        Err(error) => return error,
    };
    let push = |message: &str| {
        violation(
            ID_UNIT_COMPOSITION,
            TH_UNIT_COMPOSITION,
            FIX_UNIT_COMPOSITION,
            message,
        )
    };
    let mut violations = Vec::new();
    if result.composition_id.trim().is_empty() {
        violations.push(push("composition_id 为空"));
    }
    if !value
        .as_object()
        .map(|object| object.contains_key("unexplained_residual"))
        .unwrap_or(false)
    {
        violations.push(push("缺少 unexplained_residual 字段；残差记录不能省略"));
    }
    if result.components.iter().any(|value| !value.is_finite()) {
        violations.push(push("components 含非有限值"));
    }
    if let Some(interaction) = result.interaction {
        if !interaction.is_finite() {
            violations.push(push("interaction 非有限值"));
        }
    }
    match result.status.as_str() {
        "composable" => {
            let Some(value) = result.value else {
                violations.push(push("composable 缺 value"));
                return violations;
            };
            if !value.is_finite() {
                violations.push(push("composable 的 value 非有限"));
            }
            if result.components.len() != 2 {
                violations.push(push(&format!(
                    "composable 的 components 必须是 2 个，实际 {}",
                    result.components.len()
                )));
            }
            let expected = match result.interaction {
                Some(interaction) => result.components.iter().sum::<f64>() + interaction,
                // 声明为可加模型：没有 interaction 项时组合值等于分量之和。
                None => result.components.iter().sum::<f64>(),
            };
            if (value - expected).abs() > 1e-12 {
                violations.push(push(&format!(
                    "value={value} 与 components+interaction={expected} 复算不一致"
                )));
            }
        }
        "interface_mismatch" | "frame_mismatch" | "bypass_unresolved" | "undetermined"
        | "error" => {
            if result.value.is_some() {
                violations.push(push("非 composable 不得携带 value"));
            }
            if result.reason.as_deref().unwrap_or("").trim().is_empty() {
                violations.push(push("非 composable 必须给 reason"));
            }
        }
        other => violations.push(push(&format!("未知 status `{other}`"))),
    }
    violations
}

pub(crate) const ID_UNIT_TRAJECTORY: &str = "process.unit_trajectory_consistent";
pub(crate) const TH_UNIT_TRAJECTORY: &str =
    "status ∈ {ok,partial,undetermined,error}；ok 必须有 >=1 个 series、全部 points 为 ok 且 gaps 项数=0；每个 point 的 at 非空、duplicate at 项数=0；非 ok point 不得携带 value；禁止 total/score 字段";
pub(crate) const FIX_UNIT_TRAJECTORY: &str =
    "补每个 checkpoint 的 unit result，或把状态降为 partial/undetermined；不要用总分替代多单位轨迹";

pub(crate) fn check_unit_trajectory(value: &Value) -> Vec<Violation> {
    let result: atlas_process::UnitTrajectoryResult = match parse(
        value,
        ID_UNIT_TRAJECTORY,
        TH_UNIT_TRAJECTORY,
        FIX_UNIT_TRAJECTORY,
        "atlas.unit_trajectory/1",
    ) {
        Ok(result) => result,
        Err(error) => return error,
    };
    let push = |message: String| {
        violation(
            ID_UNIT_TRAJECTORY,
            TH_UNIT_TRAJECTORY,
            FIX_UNIT_TRAJECTORY,
            &message,
        )
    };
    let mut violations = Vec::new();
    if !matches!(
        result.status.as_str(),
        "ok" | "partial" | "undetermined" | "error"
    ) {
        violations.push(push(format!("未知 status `{}`", result.status)));
    }
    if let Some(object) = value.as_object() {
        if object.contains_key("total") || object.contains_key("score") {
            violations.push(push("轨迹不得包含 total/score；多单位不能被压成一个总分".into()));
        }
    }
    if result.status == "ok" {
        if result.series.is_empty() {
            violations.push(push("ok 但没有任何 series".into()));
        }
        if !result.gaps.is_empty() {
            violations.push(push("ok 但 gaps 非空".into()));
        }
    } else if result.reason.as_deref().unwrap_or("").trim().is_empty() {
        violations.push(push("非 ok 必须给 reason".into()));
    }
    for series in &result.series {
        if series.unit_id.trim().is_empty() {
            violations.push(push("series.unit_id 为空".into()));
        }
        if series.points.is_empty() {
            violations.push(push(format!("series `{}` 没有 points", series.unit_id)));
        }
        if !matches!(
            series.status.as_str(),
            "ok" | "partial" | "undetermined" | "error"
        ) {
            violations.push(push(format!(
                "series `{}` 未知 status `{}`",
                series.unit_id, series.status
            )));
        }
        if series.status == "ok" && !series.gaps.is_empty() {
            violations.push(push(format!("series `{}` status=ok 但 gaps 非空", series.unit_id)));
        }
        let mut seen = std::collections::BTreeSet::new();
        for point in &series.points {
            if point.at.trim().is_empty() {
                violations.push(push(format!("series `{}` 有空 at", series.unit_id)));
            }
            if !seen.insert(point.at.as_str()) {
                violations.push(push(format!(
                    "series `{}` 重复 at `{}`",
                    series.unit_id, point.at
                )));
            }
            if point.status == "ok" && point.value.is_none() {
                violations.push(push(format!(
                    "series `{}` @ `{}` status=ok 但缺 value",
                    series.unit_id, point.at
                )));
            }
            if point.status != "ok" && point.value.is_some() {
                violations.push(push(format!(
                    "series `{}` @ `{}` 非 ok 不得携带 value",
                    series.unit_id, point.at
                )));
            }
        }
    }
    violations
}
