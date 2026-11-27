//! 响应批次与跨空间对照报告的语义 lint。
//!
//! `atlas.response/1` 的引用完整性、ready 证据完整性与 `atlas.response_contrast/1`
//! 的结论复算都不是 JSON Schema 能表达的；这里**直接复用**
//! `atlas_space::response` 已有的 `violations()`，不在产物门重写第二套判断。
//!
//! 规则统一收 `&Value`（与其它规则同签名）：产物可能不合约，解析失败也要
//! 记成一条明确违规，而不是当成「没有违规」。

use serde_json::Value;

use crate::report::{violation, Violation};

use super::{
    FIX_RESPONSE_CONSISTENT, FIX_RESPONSE_CONTRAST, ID_RESPONSE_CONSISTENT,
    ID_RESPONSE_CONTRAST, TH_RESPONSE_CONSISTENT, TH_RESPONSE_CONTRAST,
};

/// 响应批次的跨字段校验；解析失败同样是一条违规（不伪装成通过）。
pub(super) fn check_response_semantics(artifact: &Value) -> Vec<Violation> {
    let messages = match atlas_space::response::ResponseBatch::from_json_value(artifact) {
        Ok(batch) => batch.violations(),
        Err(error) => vec![format!("response artifact cannot be parsed: {error}")],
    };
    messages
        .into_iter()
        .map(|message| {
            violation(
                ID_RESPONSE_CONSISTENT,
                TH_RESPONSE_CONSISTENT,
                FIX_RESPONSE_CONSISTENT,
                &message,
            )
        })
        .collect()
}

/// 对照报告在第二遍复算尺度与残差，手改的结论 / 读数无法通过闸门。
pub(super) fn check_response_contrast(artifact: &Value) -> Vec<Violation> {
    let messages = match atlas_space::response::ResponseContrastReport::from_json_value(artifact) {
        Ok(report) => report.violations(),
        Err(error) => vec![format!(
            "response contrast report cannot be parsed: {error}"
        )],
    };
    messages
        .into_iter()
        .map(|message| {
            violation(
                ID_RESPONSE_CONTRAST,
                TH_RESPONSE_CONTRAST,
                FIX_RESPONSE_CONTRAST,
                &message,
            )
        })
        .collect()
}
