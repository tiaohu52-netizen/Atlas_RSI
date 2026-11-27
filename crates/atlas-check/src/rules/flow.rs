//! `atlas.plan/1` 的真实校验：复用 `atlas-flow`，不再只做 legacy 识别。
//!
//! `atlas.plan/1` 还没有由 Rust 类型生成的 JSON Schema，因此契约层只能把它
//! 识别为 legacy；但「没有 schema」不等于「不能校验」。这里把计划交给
//! `atlas flow` 的同一套端口/引用/拓扑/预算检查，错误是真实诊断，不是字段猜测。

use serde_json::Value;

use crate::report::Violation;
use crate::rules::ID_FLOW_PLAN;

/// 判断产物是否声称自己是 `atlas.plan/1`。
pub(crate) fn is_plan(artifact: &Value) -> bool {
    artifact.get("schema").and_then(Value::as_str) == Some(atlas_flow::SCHEMA_PLAN)
}

/// 用 `atlas-flow` 校验计划；只把 `Error` 级诊断变成违规，`Warning` 不影响闸门。
pub(crate) fn check_flow_plan(artifact: &Value) -> Vec<Violation> {
    let bytes = match serde_json::to_vec(artifact) {
        Ok(bytes) => bytes,
        Err(err) => {
            return vec![Violation {
                rule_id: ID_FLOW_PLAN.to_string(),
                at: "artifact".to_string(),
                message: format!(
                    "计划无法重新序列化：{err}；修法：确认产物来自 JSON 解析而非手工构造的内存值"
                ),
            }]
        }
    };
    let receipt = atlas_flow::validate_json(&bytes);
    receipt
        .checks
        .iter()
        .filter(|diagnostic| diagnostic.severity == atlas_flow::Severity::Error)
        .map(|diagnostic| Violation {
            rule_id: ID_FLOW_PLAN.to_string(),
            at: format!("{}:{}", diagnostic.stage, diagnostic.subject),
            message: format!(
                "atlas flow 拒绝（{}）：{}；修法：按诊断修正计划后用 `atlas flow validate --plan <file>` 复跑",
                diagnostic.code, diagnostic.message
            ),
        })
        .collect()
}
