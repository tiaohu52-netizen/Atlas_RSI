//! Structural consistency for model views, sessions and session reports.

use atlas_session::{
    model_view_violations, session_violations, ModelView, Session, SessionRevalidation,
};
use serde_json::Value;

use crate::report::{violation, Violation};

pub(crate) const ID_MODEL_VIEW: &str = "session.model_view_consistent";
pub(crate) const TH_MODEL_VIEW: &str =
    "schema/id/model/kind/producer/availability 非空；model 至少有 1 个 revision 或 fingerprint";
pub(crate) const FIX_MODEL_VIEW: &str =
    "重新运行 atlas session view，并补上模型 revision 或 fingerprint";

pub(crate) const ID_SESSION: &str = "session.entries_consistent";
pub(crate) const TH_SESSION: &str =
    "binding 名唯一；entry seq 从 0 连续；status 合法；ok 有 result_ref；非 ok 有 unresolved";
pub(crate) const FIX_SESSION: &str =
    "重新运行 atlas session open/append；缺失一律显式写 unresolved，不补默认值";

pub(crate) const ID_REVALIDATION: &str = "session.revalidation_consistent";
pub(crate) const TH_REVALIDATION: &str =
    "status ∈ {unaffected,must_remeasure,undetermined}；must_remeasure 至少有 1 个 affected entry；reason 非空";
pub(crate) const FIX_REVALIDATION: &str =
    "重新运行 atlas session revalidate；依赖未写明时返回 undetermined，不冒充 unaffected";

pub(crate) fn check_model_view(value: &Value) -> Vec<Violation> {
    let view: ModelView = match serde_json::from_value(value.clone()) {
        Ok(view) => view,
        Err(error) => {
            return vec![violation(
                ID_MODEL_VIEW,
                TH_MODEL_VIEW,
                FIX_MODEL_VIEW,
                &format!("无法按 atlas.model_view/1 解析：{error}"),
            )]
        }
    };
    model_view_violations(&view)
        .into_iter()
        .map(|message| violation(ID_MODEL_VIEW, TH_MODEL_VIEW, FIX_MODEL_VIEW, &message))
        .collect()
}

pub(crate) fn check_session(value: &Value) -> Vec<Violation> {
    let session: Session = match serde_json::from_value(value.clone()) {
        Ok(session) => session,
        Err(error) => {
            return vec![violation(
                ID_SESSION,
                TH_SESSION,
                FIX_SESSION,
                &format!("无法按 atlas.session/1 解析：{error}"),
            )]
        }
    };
    session_violations(&session)
        .into_iter()
        .map(|message| violation(ID_SESSION, TH_SESSION, FIX_SESSION, &message))
        .collect()
}

pub(crate) fn check_session_revalidation(value: &Value) -> Vec<Violation> {
    let revalidation: SessionRevalidation = match serde_json::from_value(value.clone()) {
        Ok(item) => item,
        Err(error) => {
            return vec![violation(
                ID_REVALIDATION,
                TH_REVALIDATION,
                FIX_REVALIDATION,
                &format!("无法按 atlas.session_revalidation/1 解析：{error}"),
            )]
        }
    };
    let mut violations = Vec::new();
    if revalidation.schema != atlas_session::SCHEMA_SESSION_REVALIDATION {
        violations.push(violation(
            ID_REVALIDATION,
            TH_REVALIDATION,
            FIX_REVALIDATION,
            "schema 不是 atlas.session_revalidation/1",
        ));
    }
    if !matches!(
        revalidation.status.as_str(),
        "unaffected" | "must_remeasure" | "undetermined"
    ) {
        violations.push(violation(
            ID_REVALIDATION,
            TH_REVALIDATION,
            FIX_REVALIDATION,
            &format!("未知 status `{}`", revalidation.status),
        ));
    }
    if revalidation.status == "must_remeasure" && revalidation.affected_entries.is_empty() {
        violations.push(violation(
            ID_REVALIDATION,
            TH_REVALIDATION,
            FIX_REVALIDATION,
            "must_remeasure 必须列出至少 1 个 affected entry",
        ));
    }
    if revalidation.reason.trim().is_empty() {
        violations.push(violation(
            ID_REVALIDATION,
            TH_REVALIDATION,
            FIX_REVALIDATION,
            "reason 不能为空",
        ));
    }
    violations
}
