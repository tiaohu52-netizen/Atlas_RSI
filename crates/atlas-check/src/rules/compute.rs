//! 计算语言产物的语义 lint。
//!
//! `atlas.computation/2` 的约束（引用 ground、DAG 无环、输出单位等于端口单位）
//! 与 `atlas.computation_result/2` 的自洽约束（ok 带值带单位、非 ok 带原因、
//! 整包状态等于逐输出推出的状态）都不是 JSON Schema 能表达的。
//! `atlas compute check|run` 已实现同一套校验；这里**直接复用**，
//! 不写第二份判断。
//!
//! 为什么产物门也要接：一份「ok 但没有 unit」或「输出单位与端口不符」的
//! 计算包能通过 schema，却无法被任何消费方解释成测量。语义层是同一个闸的
//! 一部分，不是另一个入口。

use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::report::{violation, Violation};

use super::{
    FIX_COMPARISON, FIX_COMPUTE_SEMANTICS, FIX_GRAPH_ARG_PORTS, FIX_GRAPH_COMPARABILITY,
    FIX_GRAPH_IDENTITY_COMPARABILITY, FIX_GRAPH_LEVEL, FIX_GRAPH_NO_ACTION, FIX_GRAPH_OP_DECLARED,
    FIX_GRAPH_ORPHAN, FIX_GRAPH_PARAMETER_FRAME, FIX_GRAPH_REFERENCE, FIX_GRAPH_UNIT,
    FIX_GRAPH_VECTOR_FRAME, FIX_QUERY_SEMANTICS, ID_COMPARISON, ID_COMPUTATION,
    ID_COMPUTATION_DISPATCH, ID_COMPUTATION_RESULT, ID_GRAPH_ARG_PORTS, ID_GRAPH_COMPARABILITY,
    ID_GRAPH_IDENTITY_COMPARABILITY, ID_GRAPH_LEVEL, ID_GRAPH_NO_ACTION, ID_GRAPH_OP_DECLARED,
    ID_GRAPH_ORPHAN, ID_GRAPH_PARAMETER_FRAME, ID_GRAPH_REFERENCE, ID_GRAPH_UNIT,
    ID_GRAPH_VECTOR_FRAME, ID_QUERY, ID_QUERY_RESULT, TH_COMPARISON, TH_COMPUTE_SEMANTICS,
    TH_GRAPH_ARG_PORTS, TH_GRAPH_COMPARABILITY, TH_GRAPH_IDENTITY_COMPARABILITY, TH_GRAPH_LEVEL,
    TH_GRAPH_NO_ACTION, TH_GRAPH_OP_DECLARED, TH_GRAPH_ORPHAN, TH_GRAPH_PARAMETER_FRAME,
    TH_GRAPH_REFERENCE, TH_GRAPH_UNIT, TH_GRAPH_VECTOR_FRAME, TH_QUERY_SEMANTICS,
};

/// 对计算包 / 计算结果做跨字段校验。
pub(crate) fn check_compute_semantics(artifact: &Value) -> Vec<Violation> {
    let schema = artifact
        .get("schema")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let (id, messages) = match schema {
        atlas_compute::SCHEMA_COMPUTATION => (
            ID_COMPUTATION,
            messages_of::<atlas_compute::Computation>(artifact, |item| item.contract_violations()),
        ),
        atlas_compute::SCHEMA_COMPUTATION_RESULT => (
            ID_COMPUTATION_RESULT,
            messages_of::<atlas_compute::ComputationResult>(artifact, |item| item.violations()),
        ),
        atlas_compute::SCHEMA_COMPUTATION_DISPATCH => (
            ID_COMPUTATION_DISPATCH,
            messages_of::<atlas_compute::ComputationDispatch>(artifact, |item| item.violations()),
        ),
        other => (
            ID_COMPUTATION,
            vec![format!(
                "schema `{other}` 不是 atlas.computation* 三类产物之一；本规则不猜契约"
            )],
        ),
    };
    messages
        .into_iter()
        .map(|message| violation(id, TH_COMPUTE_SEMANTICS, FIX_COMPUTE_SEMANTICS, &message))
        .collect()
}

/// `graph.orphan_value`：输出必须有下游引用或被登记为终点。
pub(crate) fn check_graph_orphan(artifact: &Value) -> Vec<Violation> {
    graph_rule(
        artifact,
        atlas_compute::RULE_ORPHAN,
        ID_GRAPH_ORPHAN,
        TH_GRAPH_ORPHAN,
        FIX_GRAPH_ORPHAN,
    )
}

/// `graph.no_action_semantics`：训练 / 裁定动作不得混进算术包。
pub(crate) fn check_graph_no_action(artifact: &Value) -> Vec<Violation> {
    graph_rule(
        artifact,
        atlas_compute::RULE_NO_ACTION,
        ID_GRAPH_NO_ACTION,
        TH_GRAPH_NO_ACTION,
        FIX_GRAPH_NO_ACTION,
    )
}

/// `graph.unit_equality`：边两端单位严格相等。
pub(crate) fn check_graph_unit(artifact: &Value) -> Vec<Violation> {
    graph_rule(
        artifact,
        atlas_compute::RULE_UNIT,
        ID_GRAPH_UNIT,
        TH_GRAPH_UNIT,
        FIX_GRAPH_UNIT,
    )
}

fn graph_rule(
    artifact: &Value,
    rule: &str,
    id: &str,
    threshold: &str,
    remediation: &str,
) -> Vec<Violation> {
    if artifact.get("schema").and_then(Value::as_str) != Some(atlas_compute::SCHEMA_COMPUTATION) {
        // 图级规则只适用于 computation；其它产物由各自的语义契约规则负责。
        return Vec::new();
    }
    match serde_json::from_value::<atlas_compute::Computation>(artifact.clone()) {
        Ok(computation) => computation
            .graph_violations()
            .into_iter()
            .filter(|item| item.rule == rule)
            .map(|item| violation(id, threshold, remediation, &item.message))
            .collect(),
        Err(err) => vec![violation(
            id,
            threshold,
            remediation,
            &format!("计算包无法按契约解析：{err}"),
        )],
    }
}

pub(super) fn messages_of<T: DeserializeOwned>(
    artifact: &Value,
    check: impl FnOnce(&T) -> Vec<String>,
) -> Vec<String> {
    match serde_json::from_value::<T>(artifact.clone()) {
        Ok(value) => check(&value),
        Err(err) => vec![format!("计算产物无法按契约解析：{err}")],
    }
}

/// 对比较产物做跨字段校验。
///
/// 复用 [`atlas_compute::Comparison::violations`]：手改的结论、伪造的差值、
/// 缺见证的跨产物比较都会在第二遍复算时现形；这里不写第二套判断。
pub(crate) fn check_comparison_semantics(artifact: &Value) -> Vec<Violation> {
    let schema = artifact
        .get("schema")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let messages = if schema == atlas_compute::SCHEMA_COMPARISON {
        messages_of::<atlas_compute::Comparison>(artifact, |item| item.violations())
    } else {
        vec![format!(
            "schema `{schema}` 不是 atlas.comparison/1；本规则不猜契约"
        )]
    };
    messages
        .into_iter()
        .map(|message| violation(ID_COMPARISON, TH_COMPARISON, FIX_COMPARISON, &message))
        .collect()
}

/// 对查询 / 查询结果做跨字段校验。
///
/// `atlas.query/1` 复用 `Query::violations()`；`atlas.query_result/1` 只能做
/// 结果自身可验证的部分（`QueryResult::violations()`）——没有外部查询上下文时
/// 不伪造输出覆盖 / 单位 / 绑定 ground 的一致性。
pub(crate) fn check_query_semantics(artifact: &Value) -> Vec<Violation> {
    let schema = artifact
        .get("schema")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let (id, messages) = match schema {
        atlas_compute::SCHEMA_QUERY => (
            ID_QUERY,
            messages_of::<atlas_compute::Query>(artifact, |item| item.violations()),
        ),
        atlas_compute::SCHEMA_QUERY_RESULT => (
            ID_QUERY_RESULT,
            messages_of::<atlas_compute::QueryResult>(artifact, |item| item.violations()),
        ),
        other => (
            ID_QUERY,
            vec![format!(
                "schema `{other}` 不是 atlas.query / atlas.query_result 两类产物之一；本规则不猜契约"
            )],
        ),
    };
    messages
        .into_iter()
        .map(|message| violation(id, TH_QUERY_SEMANTICS, FIX_QUERY_SEMANTICS, &message))
        .collect()
}

/// Check the reference where the output author declared it a prerequisite.
pub(crate) fn check_graph_reference(artifact: &Value) -> Vec<Violation> {
    let computation = match serde_json::from_value::<atlas_compute::Computation>(artifact.clone()) {
        Ok(computation) => computation,
        Err(err) => {
            return vec![violation(
                ID_GRAPH_REFERENCE,
                TH_GRAPH_REFERENCE,
                FIX_GRAPH_REFERENCE,
                &format!("计算包无法按契约解析：{err}"),
            )]
        }
    };
    let mut out = Vec::new();
    for output in &computation.outputs {
        if output.missing_required_reference() {
            out.push(violation(
                ID_GRAPH_REFERENCE,
                TH_GRAPH_REFERENCE,
                FIX_GRAPH_REFERENCE,
                &format!(
                    "输出 `{}` 声明裁定节点 `{}` 需要 reference，请提供比较参照",
                    output.id, output.node
                ),
            ));
        }
    }
    out
}

/// `graph.level_discipline`：级别必须由算术来源决定。
///
/// 复用 [`atlas_compute::Computation::graph_violations`] 的同一份判据；
/// 这里只做规则 id 到产物门 id 的映射，不写第二套级别判断。
pub(crate) fn check_graph_level(artifact: &Value) -> Vec<Violation> {
    graph_rule(
        artifact,
        atlas_compute::RULE_LEVEL,
        ID_GRAPH_LEVEL,
        TH_GRAPH_LEVEL,
        FIX_GRAPH_LEVEL,
    )
}

/// `graph.comparability`：跨 tokenizer 的 token 级值必须先归一化。
pub(crate) fn check_graph_comparability(artifact: &Value) -> Vec<Violation> {
    graph_rule(
        artifact,
        atlas_compute::RULE_COMPARABILITY,
        ID_GRAPH_COMPARABILITY,
        TH_GRAPH_COMPARABILITY,
        FIX_GRAPH_COMPARABILITY,
    )
}

/// `graph.identity_comparability`：同一量关系下身份 / 条件 facet 必须一致。
pub(crate) fn check_graph_identity_comparability(artifact: &Value) -> Vec<Violation> {
    graph_rule(
        artifact,
        atlas_compute::RULE_IDENTITY_COMPARABILITY,
        ID_GRAPH_IDENTITY_COMPARABILITY,
        TH_GRAPH_IDENTITY_COMPARABILITY,
        FIX_GRAPH_IDENTITY_COMPARABILITY,
    )
}

/// `graph.parameter_frame_comparability`：参数切片的 frame / 变换 / 形状必须可比。
pub(crate) fn check_graph_parameter_frame(artifact: &Value) -> Vec<Violation> {
    graph_rule(
        artifact,
        atlas_compute::RULE_PARAMETER_FRAME,
        ID_GRAPH_PARAMETER_FRAME,
        TH_GRAPH_PARAMETER_FRAME,
        FIX_GRAPH_PARAMETER_FRAME,
    )
}

/// `graph.vector_frame_comparability`：向量切片的 frame / 变换 / 形状必须可比。
pub(crate) fn check_graph_vector_frame(artifact: &Value) -> Vec<Violation> {
    graph_rule(
        artifact,
        atlas_compute::RULE_VECTOR_FRAME,
        ID_GRAPH_VECTOR_FRAME,
        TH_GRAPH_VECTOR_FRAME,
        FIX_GRAPH_VECTOR_FRAME,
    )
}

/// `graph.arg_ports`：二元及以上算子的端口名必须能按签名归位。
pub(crate) fn check_graph_arg_ports(artifact: &Value) -> Vec<Violation> {
    graph_rule(
        artifact,
        atlas_compute::RULE_ARG_PORTS,
        ID_GRAPH_ARG_PORTS,
        TH_GRAPH_ARG_PORTS,
        FIX_GRAPH_ARG_PORTS,
    )
}

/// `graph.op_declared`：声明了级别的算子必须来自声明库，且内核算子要写效果。
///
/// 单独走 [`atlas_compute::Computation::op_declaration_violations`]：这条是产物门的
/// 完整性检查，**不进入**执行路径的 `graph_violations`——未声明 op 在执行路径上的
/// 合法终态是 `needs_backend`，不能因此把整包判死。
pub(crate) fn check_graph_op_declared(artifact: &Value) -> Vec<Violation> {
    if artifact.get("schema").and_then(Value::as_str) != Some(atlas_compute::SCHEMA_COMPUTATION) {
        return Vec::new();
    }
    match serde_json::from_value::<atlas_compute::Computation>(artifact.clone()) {
        Ok(computation) => computation
            .op_declaration_violations()
            .into_iter()
            .filter(|item| item.rule == atlas_compute::RULE_OP_DECLARED)
            .map(|item| {
                violation(
                    ID_GRAPH_OP_DECLARED,
                    TH_GRAPH_OP_DECLARED,
                    FIX_GRAPH_OP_DECLARED,
                    &item.message,
                )
            })
            .collect(),
        Err(err) => vec![violation(
            ID_GRAPH_OP_DECLARED,
            TH_GRAPH_OP_DECLARED,
            FIX_GRAPH_OP_DECLARED,
            &format!("计算包无法按契约解析：{err}"),
        )],
    }
}
