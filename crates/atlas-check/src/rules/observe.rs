//! 观测产物（`atlas.observation_graph/1` / `atlas.observation/1`）的语义闸。
//!
//! 校验**直接复用** `atlas-observe` 的实现：结构违规 + 图闭包由它算，
//! 这里只负责把结果包成产物门的 [`Violation`]（带 id / 阈值 / 修法）。
//!
//! 与算术包刻意不同的一点：观测的 `side` / `event` / `artifact` 端口是**合法
//! sink**，没有下游不算孤儿。这条差异由 `atlas_observe::closure_violations`
//! 自己表达，本模块不得再加一条更严的规则——那会把「诊断必须被使用」写进门禁，
//! 结果就是没人敢写诊断。

use serde_json::Value;

use crate::report::{violation, Violation};

use super::{
    FIX_OBSERVE_SEMANTICS, ID_OBSERVATION, ID_OBSERVATION_GRAPH, TH_OBSERVE_SEMANTICS,
};

/// 观测计划：结构 + 闭包。
pub(crate) fn check_observation_plan_semantics(artifact: &Value) -> Vec<Violation> {
    let messages = plan_messages(artifact);
    wrap(ID_OBSERVATION_GRAPH, messages)
}

/// 观测记录：逐记录字段自洽，并且（若产物内嵌了计划）逐条指回计划的节点 / 端口。
pub(crate) fn check_observation_semantics(artifact: &Value) -> Vec<Violation> {
    let messages = match serde_json::from_value::<atlas_observe::Observation>(artifact.clone()) {
        Ok(observation) => {
            let mut out = Vec::new();
            match embedded_plan(artifact) {
                Some(Ok(plan)) => out.extend(observation.violation_messages(&plan)),
                Some(Err(message)) => out.push(message),
                None => out.push(
                    "产物未内嵌 `plan_document`，只校验记录自身字段；\
                     要校验「记录是否指回计划」，请改用 `atlas observe record`"
                        .to_string(),
                ),
            }
            out
        }
        Err(err) => vec![format!("产物无法按契约解析：{err}")],
    };
    wrap(ID_OBSERVATION, messages)
}

/// 计划消息：结构违规 + 闭包违规（后者由 crate 判定，旁路 sink 合法）。
fn plan_messages(artifact: &Value) -> Vec<String> {
    let plan = match serde_json::from_value::<atlas_observe::ObservationPlan>(artifact.clone()) {
        Ok(plan) => plan,
        Err(err) => return vec![format!("产物无法按契约解析：{err}")],
    };
    let mut out = plan.violation_messages();
    out.extend(
        atlas_observe::closure_violations(&plan)
            .into_iter()
            .map(|item| item.to_string()),
    );
    out
}

/// 内嵌计划（可选）：`None` = 没有，`Some(Err)` = 有但解析不了。
fn embedded_plan(artifact: &Value) -> Option<Result<atlas_observe::ObservationPlan, String>> {
    let raw = artifact.get("plan_document")?;
    Some(
        serde_json::from_value::<atlas_observe::ObservationPlan>(raw.clone()).map_err(|err| {
            format!("内嵌的 `plan_document` 无法按契约解析：{err}；只校验了记录自身字段")
        }),
    )
}

fn wrap(id: &str, messages: Vec<String>) -> Vec<Violation> {
    messages
        .into_iter()
        .map(|message| violation(id, TH_OBSERVE_SEMANTICS, FIX_OBSERVE_SEMANTICS, &message))
        .collect()
}