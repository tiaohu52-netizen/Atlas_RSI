//! Offline: verify the bindings and receipt structure. Only a live catalog can attest the values.

use crate::report::{violation, Rule, Violation};
use atlas_capability::cooperation::{structural_violations, CooperationReport};
use serde_json::Value;

const ID: &str = "cooperation.structure";
const THRESHOLD: &str =
    "协作报告的请求、路线、回执与摘要的结构违例数必须为 0（此项不证明当前目录执行过这些方法）";
const FIX: &str = "按原请求重新生成报告；用 atlas check 在已批准的方法与组合目录上重放";

pub(super) fn rule() -> Rule {
    Rule {
        id: ID.into(),
        kind: "cooperation_report".into(),
        threshold: THRESHOLD.into(),
        remediation: FIX.into(),
        check,
    }
}

fn check(value: &Value) -> Vec<Violation> {
    let messages = match serde_json::from_value::<CooperationReport>(value.clone()) {
        Ok(report) => structural_violations(&report),
        Err(err) => vec![format!("无法解析协作报告：{err}")],
    };
    messages
        .iter()
        .map(|reason| violation(ID, THRESHOLD, FIX, reason))
        .collect()
}
