//! 证据信封四类产物的一致性规则（第三条闸门的复算层）。
//!
//! 这四条规则不检查「产物字段有没有填」，也不采信生成器写下的 `status`。
//! 诚实的复算方式是唯一的判定来源：**读产物里内嵌的完整请求（`request` 字段），
//! 用 `atlas-envelope` 自己的判定入口把结论重算一遍，再把复算产物与记录产物
//! 逐字段比对**。`assess_answerability` / `assess_validity` / `search_witness` /
//! `assess_sensitivity` 接收声明出来的要求、观测、界与容差，返回的产物就是判定
//! 应该长成的样子；记录的状态若不能从声明输入复现，即为违规——生成器的话不是证据。
//! 因此本模块不重抄四项判定的语义：语义住在 owning crate，产物闸门只问
//! 「你写的结论是否可复现」，也不在这里发明任何阈值、模型名或固定维度清单。
//!
//! 生产方约定：落盘给 `atlas check` 消费的判定产物，在 `request` 字段里内嵌
//! 产出该判定的那份请求。缺少 `request`、请求读不进契约、或 owning crate 对
//! 该请求返回 Err（声明本身不成立）都是违规，绝不把「复算无从进行」折叠成通过。

use serde_json::Value;

use crate::report::{violation, Violation};
use atlas_envelope::{
    assess_answerability, assess_sensitivity, assess_validity, search_witness, AnswerableRequest,
    EvidenceAssessment, ExecutableWitness, MethodSensitivity, RevalidationRequest,
    SensitivityRequest, UpdateAssessment, WitnessRequest,
};

pub(crate) const ID_ASSESSMENT_CONSISTENCY: &str = "envelope.assessment_consistency";
pub(crate) const TH_ASSESSMENT_CONSISTENCY: &str =
    "产物必须内嵌 1 份 atlas.answerable_request/1 于 request 字段，并以 atlas-envelope 复算为准；复算与记录产物的不一致字段项数必须 = 0；请求缺失或复算失败不得按通过处理";
pub(crate) const FIX_ASSESSMENT_CONSISTENCY: &str =
    "用内嵌 request 重跑 envelope.assess 重新生成产物；status 与 satisfied/missing/blocked/optional_* 清单改回复算结果，不能只改记录字段";

pub(crate) const ID_UPDATE_CONSISTENCY: &str = "envelope.update_consistency";
pub(crate) const TH_UPDATE_CONSISTENCY: &str =
    "产物必须内嵌 1 份 atlas.revalidation_request/1 于 request 字段；status/overlap/bound/margin 等字段必须与按声明复算的 envelope.revalidate 结果一致，不一致字段项数必须 = 0";
pub(crate) const FIX_UPDATE_CONSISTENCY: &str =
    "用内嵌 request 重跑 envelope.revalidate 重新生成产物；依赖不完整或缺界/margin 时保持 must_remeasure，不要手写 unaffected/bounded";

pub(crate) const ID_WITNESS_CONSISTENCY: &str = "envelope.witness_consistency";
pub(crate) const TH_WITNESS_CONSISTENCY: &str =
    "产物必须内嵌 1 份 atlas.witness_request/1 于 request 字段，按声明容差重评候选类；admissible/rejected/status/disagreement 与复算的不一致字段项数必须 = 0";
pub(crate) const FIX_WITNESS_CONSISTENCY: &str =
    "用内嵌 request 重跑 envelope.witness 重新生成产物；不足 2 个可采纳候选或目标点无分歧时保持 no_witness 与其 caveat，不得升级成 verified";

pub(crate) const ID_SENSITIVITY_CONSISTENCY: &str = "envelope.sensitivity_consistency";
pub(crate) const TH_SENSITIVITY_CONSISTENCY: &str =
    "产物必须内嵌 1 份 atlas.sensitivity_request/1 于 request 字段，按声明维度重新归组后复算；status/flips/groups/missing_cells/control_gaps/spreads 的不一致字段项数必须 = 0";
pub(crate) const FIX_SENSITIVITY_CONSISTENCY: &str =
    "用内嵌 request 重跑 envelope.sensitivity 重新生成产物；没有可比组时保持 untested，缺结论标签或必需控制时保持 undetermined，不要因为数值接近就改成 stable";

/// 复算主流程：解析记录产物 → 读内嵌 request → owning crate 复算 → 逐字段比对。
///
/// 两侧都先过 owning crate 的类型再序列化，比较的是契约类型表达的字段，
/// 不是手抄的第二份字段清单；消息按字段点名，位置就是那个字段。
fn rederive<Req, Art, F>(
    value: &Value,
    id: &str,
    threshold: &str,
    remediation: &str,
    request_label: &str,
    artifact_label: &str,
    recompute: F,
) -> Vec<Violation>
where
    Req: serde::de::DeserializeOwned,
    Art: serde::Serialize + serde::de::DeserializeOwned,
    F: FnOnce(&Req) -> Result<Art, String>,
{
    let push = |at: &str, detail: String| {
        violation(id, threshold, remediation, &format!("{at}：{detail}"))
    };
    let recorded: Art = match serde_json::from_value::<Art>(value.clone()) {
        Ok(recorded) => recorded,
        Err(error) => {
            return vec![push(
                "产物本身",
                format!("无法按 {artifact_label} 解析记录产物：{error}"),
            )];
        }
    };
    let Some(request) = value.get("request") else {
        return vec![push(
            "`request` 字段",
            "产物没有内嵌 1 份判定请求；声明输入缺失时复算无从进行，记录的 status 不构成证据".into(),
        )];
    };
    let request: Req = match serde_json::from_value::<Req>(request.clone()) {
        Ok(request) => request,
        Err(error) => {
            return vec![push(
                "`request` 字段",
                format!("内嵌请求无法按 {request_label} 解析：{error}"),
            )];
        }
    };
    let recomputed = match recompute(&request) {
        Ok(recomputed) => recomputed,
        Err(problem) => {
            return vec![push(
                "`request` 字段",
                format!("按内嵌声明复算失败：{problem}；记录产物声称的判定无法从声明输入得到"),
            )];
        }
    };
    let (Ok(recorded_value), Ok(recomputed_value)) = (
        serde_json::to_value(&recorded),
        serde_json::to_value(&recomputed),
    ) else {
        return vec![push(
            "产物本身",
            "记录产物或复算产物无法序列化成比较用的 JSON".into(),
        )];
    };
    let (Some(recorded_object), Some(recomputed_object)) =
        (recorded_value.as_object(), recomputed_value.as_object())
    else {
        return vec![push("产物本身", "判定产物不是 JSON 对象".into())];
    };
    let mut violations = Vec::new();
    let mut fields: Vec<&String> = recorded_object.keys().chain(recomputed_object.keys()).collect();
    fields.sort();
    fields.dedup();
    for field in fields {
        let got = recorded_object.get(field);
        let want = recomputed_object.get(field);
        if got != want {
            violations.push(push(
                &format!("`{field}` 字段"),
                format!(
                    "记录为 {}，按声明复算为 {}",
                    brief(got),
                    brief(want)
                ),
            ));
        }
    }
    violations
}

/// 把字段值压成一条可读且有限长的比较证据；整段 JSON 原样贴进消息会淹没报告。
fn brief(value: Option<&Value>) -> String {
    const LIMIT: usize = 160;
    let text = match value {
        Some(value) => value.to_string(),
        None => "（缺字段）".to_string(),
    };
    let count = text.chars().count();
    if count > LIMIT {
        let head: String = text.chars().take(LIMIT).collect();
        format!("{head}…（共 {count} 字符）")
    } else {
        text
    }
}

pub(crate) fn check_evidence_assessment(value: &Value) -> Vec<Violation> {
    rederive::<AnswerableRequest, EvidenceAssessment, _>(
        value,
        ID_ASSESSMENT_CONSISTENCY,
        TH_ASSESSMENT_CONSISTENCY,
        FIX_ASSESSMENT_CONSISTENCY,
        atlas_envelope::schema::SCHEMA_ANSWERABLE_REQUEST,
        atlas_envelope::schema::SCHEMA_EVIDENCE_ASSESSMENT,
        assess_answerability,
    )
}

pub(crate) fn check_update_assessment(value: &Value) -> Vec<Violation> {
    rederive::<RevalidationRequest, UpdateAssessment, _>(
        value,
        ID_UPDATE_CONSISTENCY,
        TH_UPDATE_CONSISTENCY,
        FIX_UPDATE_CONSISTENCY,
        atlas_envelope::schema::SCHEMA_REVALIDATION_REQUEST,
        atlas_envelope::schema::SCHEMA_UPDATE_ASSESSMENT,
        assess_validity,
    )
}

pub(crate) fn check_executable_witness(value: &Value) -> Vec<Violation> {
    rederive::<WitnessRequest, ExecutableWitness, _>(
        value,
        ID_WITNESS_CONSISTENCY,
        TH_WITNESS_CONSISTENCY,
        FIX_WITNESS_CONSISTENCY,
        atlas_envelope::schema::SCHEMA_WITNESS_REQUEST,
        atlas_envelope::schema::SCHEMA_EXECUTABLE_WITNESS,
        search_witness,
    )
}

pub(crate) fn check_method_sensitivity(value: &Value) -> Vec<Violation> {
    rederive::<SensitivityRequest, MethodSensitivity, _>(
        value,
        ID_SENSITIVITY_CONSISTENCY,
        TH_SENSITIVITY_CONSISTENCY,
        FIX_SENSITIVITY_CONSISTENCY,
        atlas_envelope::schema::SCHEMA_SENSITIVITY_REQUEST,
        atlas_envelope::schema::SCHEMA_METHOD_SENSITIVITY,
        assess_sensitivity,
    )
}
