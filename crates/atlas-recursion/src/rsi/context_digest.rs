//! 上下文摘要契约：对既有报告做确定性抄录与勾稽。
//!
//! 证据等级口径：本契约不引入新的测量或推断，只把来源报告里已经存在的字段
//! 按其规范化序列化字节做内容寻址（`sha256:` 摘要），并逐字段抄录可勾稽读数。
//! 因此它是 **L2 派生量**——依赖既有报告、可完全复算，但不是新的实测事实。
//!
//! 与债务销账机制的关系：活体债务台账（`inventory_debts`）只把「被某个必需输入
//! 端口消费」的 schema 视为已销账。RSI 闭环把上下文探针产出的报告 schema 并进
//! `available` 后重算台账；单纯并进 `available` 本身不销账，只有当目录里存在以该
//! schema 为必需输入的操作时，合并才会真实消除对应的 `missing` 事实债。本模块登记
//! 的四个消费操作（`rsi.digest_*`）正是为四份终端报告补上这条目录级必需消费边，
//! 使合并能够被计数。来源报告缺可勾稽字段时如实点名缺失，绝不伪造读数。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::RsiError;
use crate::rsi::specimen_lab::SCHEMA_SPECIMEN_LAB_REPORT;
use crate::rsi::{SCHEMA_EMERGENCE_REPORT, SCHEMA_STORAGE_REPORT, SCHEMA_TOPOLOGY_TRAIN};

/// 上下文摘要契约 id。
pub const SCHEMA_CONTEXT_DIGEST: &str = "atlas.context_digest/1";

/// 涌现终端报告里恒应存在的顶层字段；缺失时具名报缺。
const EMERGENCE_FIELDS: &[&str] = &[
    "request",
    "observations",
    "conclusions",
    "spectral_evaluations",
    "compression_probes",
    "emergence_digest",
];
/// 存储终端报告里恒应存在的顶层字段。
const STORAGE_FIELDS: &[&str] = &["request", "tensors", "storage_digest"];
/// 训练动力学终端报告里恒应存在的顶层字段。
const TOPOLOGY_FIELDS: &[&str] = &[
    "request",
    "hidden",
    "intermediate",
    "layers",
    "initial_loss",
    "final_loss",
    "dynamics",
    "truth_rows",
    "certificate",
    "topology_train_digest",
];
/// 标本实验终端报告里恒应存在的顶层字段。
const SPECIMEN_FIELDS: &[&str] = &["request", "records", "arena", "provenance", "report_digest"];

/// 对一份来源报告做确定性抄录与勾稽后得到的上下文摘要。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContextDigest {
    /// 契约 id；必须等于 [`SCHEMA_CONTEXT_DIGEST`]。
    pub schema: String,
    /// 来源报告的契约 schema id。
    pub source: String,
    /// 对来源报告规范化序列化字节的内容寻址（`sha256:` 前缀）。
    pub digest: String,
    /// 逐字段从来源报告确定性重算的勾稽读数（数组/对象记计数，标量记原值）。
    pub summary: Value,
    /// 勾稽行，每条形如 `字段名 等于 值`（或具名报缺的 `缺可勾稽字段：…`）。
    pub checks: Vec<String>,
}

/// 校验一份上下文摘要；返回所有具名违规，空表示通过（fail-closed）。
pub fn context_digest_violations(digest: &ContextDigest) -> Vec<String> {
    let mut out = Vec::new();
    if digest.schema != SCHEMA_CONTEXT_DIGEST {
        out.push(format!(
            "schema 必须是 `{}`，得到 `{}`",
            SCHEMA_CONTEXT_DIGEST, digest.schema
        ));
    }
    if digest.source.trim().is_empty() {
        out.push("source 不能为空：必须写明来源报告的 schema id".into());
    }
    if !is_sha256_digest(&digest.digest) {
        out.push(format!(
            "digest 必须是 sha256: 前缀加 64 位小写十六进制，得到 `{}`",
            digest.digest
        ));
    }
    match &digest.summary {
        Value::Null => out.push("summary 缺失：必须逐字段给出勾稽读数".into()),
        Value::Object(map) if map.is_empty() => {
            out.push("summary 为空：至少抄录一个来源字段".into())
        }
        Value::Object(_) => {}
        _ => out.push("summary 必须是对象：勾稽读数是字段到读数的映射".into()),
    }
    if digest.checks.is_empty() {
        out.push("checks 不能为空：每条形如 `字段名 等于 值`".into());
    }
    out
}

/// 从来源报告生成上下文摘要。
///
/// 只做确定性抄录与计数：从报告的 `schema` 字段取来源 id，对规范化序列化字节做
/// `sha256:` 内容寻址，并逐顶层字段抄录勾稽读数（数组/对象记计数，标量记原值）。
/// 来源报告缺可勾稽字段时在 `checks` 里具名写明缺哪个字段，不伪造读数。
pub fn run_context_digest(report: &Value) -> Result<ContextDigest, RsiError> {
    let object: &Map<String, Value> = report
        .as_object()
        .ok_or_else(|| RsiError::Invalid("来源报告必须是 JSON 对象".into()))?;
    let source = object
        .get("schema")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| value.to_string())
        .ok_or_else(|| RsiError::Invalid("来源报告缺 `schema` 字段：无法确认来源".into()))?;

    let digest = sha256_text(&canonical(report));

    let mut readings: BTreeMap<String, Value> = BTreeMap::new();
    let mut checks: Vec<String> = Vec::new();
    for (field, value) in object {
        match value {
            Value::Array(items) => {
                readings.insert(field.clone(), Value::from(items.len() as u64));
                checks.push(format!("{field} 长度 等于 {}", items.len()));
            }
            Value::Object(map) => {
                readings.insert(field.clone(), Value::from(map.len() as u64));
                checks.push(format!("{field} 字段数 等于 {}", map.len()));
            }
            Value::Null => {
                checks.push(format!("缺可勾稽字段：{field}（值为空）"));
            }
            other => {
                readings.insert(field.clone(), other.clone());
                checks.push(format!("{field} 等于 {}", scalar_text(other)));
            }
        }
    }
    if let Some(expected) = expected_fields(&source) {
        for field in expected {
            if !object.contains_key(*field) {
                checks.push(format!("缺可勾稽字段：{field}"));
            }
        }
    }
    if checks.is_empty() {
        checks.push("缺可勾稽字段：报告无任何顶层字段可抄录".into());
    }

    Ok(ContextDigest {
        schema: SCHEMA_CONTEXT_DIGEST.into(),
        source,
        digest,
        summary: Value::Object(readings.into_iter().collect()),
        checks,
    })
}

/// 给定来源契约 id，返回其恒应存在的顶层勾稽字段表；未知来源返回 `None`。
fn expected_fields(source: &str) -> Option<&'static [&'static str]> {
    if source == SCHEMA_EMERGENCE_REPORT {
        Some(EMERGENCE_FIELDS)
    } else if source == SCHEMA_STORAGE_REPORT {
        Some(STORAGE_FIELDS)
    } else if source == SCHEMA_TOPOLOGY_TRAIN {
        Some(TOPOLOGY_FIELDS)
    } else if source == SCHEMA_SPECIMEN_LAB_REPORT {
        Some(SPECIMEN_FIELDS)
    } else {
        None
    }
}

/// 把标量值渲染成勾稽行里的可读文本；字符串去掉 JSON 引号。
fn scalar_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// 校验 `sha256:` 前缀加 64 位小写十六进制。
fn is_sha256_digest(text: &str) -> bool {
    text.len() == 71
        && text.starts_with("sha256:")
        && text[7..]
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rsi::{inventory_debts, DEBT_MISSING, SCHEMA_EMERGENCE_REPORT};
    use atlas_capability::{
        CapabilityClosureRequest, OperationPort, OperationSpec, SCHEMA_CLOSURE_REQUEST,
    };

    fn consuming_operation(id: &str, input: &str, output: &str) -> OperationSpec {
        OperationSpec {
            id: id.into(),
            component: "test".into(),
            inputs: vec![OperationPort {
                role: "report".into(),
                schema: input.into(),
                required: true,
                value: None,
            }],
            constraints: Vec::new(),
            output_schema: output.into(),
            read_only: true,
            deterministic: true,
        }
    }

    fn closure_request(
        available: &[&str],
        operations: Vec<OperationSpec>,
    ) -> CapabilityClosureRequest {
        CapabilityClosureRequest {
            schema: SCHEMA_CLOSURE_REQUEST.into(),
            available: available.iter().map(|item| (*item).to_string()).collect(),
            operations,
            max_depth: 8,
            max_nodes: 1024,
        }
    }

    #[test]
    fn required_consumption_edge_clears_fact_debt_when_merged() {
        let consumer = consuming_operation(
            "test.consume_emergence",
            SCHEMA_EMERGENCE_REPORT,
            "atlas.digest_output/1",
        );
        let ticket_id = format!("{}:{}", DEBT_MISSING, SCHEMA_EMERGENCE_REPORT);

        let ledger_without = inventory_debts(&closure_request(&[], vec![consumer.clone()]));
        assert!(
            ledger_without
                .tickets
                .iter()
                .any(|ticket| ticket.id == ticket_id),
            "无生产者必需输入应生成 missing 工单 `{ticket_id}`"
        );
        let open_without = ledger_without.counts.open;
        assert!(open_without > 0);

        let ledger_with =
            inventory_debts(&closure_request(&[SCHEMA_EMERGENCE_REPORT], vec![consumer]));
        assert!(
            ledger_with.counts.open < open_without,
            "把被必需消费的 schema 放进 available 后 open 应下降：{} -> {}",
            open_without,
            ledger_with.counts.open
        );
        assert!(
            !ledger_with
                .tickets
                .iter()
                .any(|ticket| ticket.id == ticket_id),
            "合并后被必需消费的 schema 不应再有 missing 工单"
        );
    }

    #[test]
    fn merge_without_consumer_does_not_change_open_count() {
        let other = consuming_operation(
            "test.consume_other",
            "atlas.other_input/1",
            "atlas.other_output/1",
        );
        let ledger_without = inventory_debts(&closure_request(&[], vec![other.clone()]));
        let ledger_with =
            inventory_debts(&closure_request(&[SCHEMA_EMERGENCE_REPORT], vec![other]));
        assert_eq!(
            ledger_without.counts.open, ledger_with.counts.open,
            "操作集不含消费该 schema 的操作时，把它放进 available 不应改变 open 计数"
        );
    }

    #[test]
    fn digest_of_deterministic_transcription_passes_checks() {
        let report = serde_json::json!({
            "schema": SCHEMA_EMERGENCE_REPORT,
            "observations": [1, 2, 3],
            "conclusions": [],
            "spectral_evaluations": 7,
            "compression_probes": 2,
            "emergence_digest": "sha256:abc",
        });
        let digest = run_context_digest(&report).expect("应能抄录合法报告");
        assert_eq!(digest.schema, SCHEMA_CONTEXT_DIGEST);
        assert_eq!(digest.source, SCHEMA_EMERGENCE_REPORT);
        assert!(is_sha256_digest(&digest.digest));
        assert!(context_digest_violations(&digest).is_empty());
    }

    #[test]
    fn missing_field_is_named_not_fabricated() {
        let report = serde_json::json!({
            "schema": SCHEMA_EMERGENCE_REPORT,
            "observations": [1, 2, 3],
            "conclusions": [],
            "spectral_evaluations": 7,
            "emergence_digest": "sha256:abc",
        });
        let digest = run_context_digest(&report).expect("缺字段也应生成摘要并具名报缺");
        assert!(
            digest
                .checks
                .iter()
                .any(|line| line.contains("缺可勾稽字段") && line.contains("compression_probes")),
            "缺失字段必须在 checks 里具名，实际 checks: {:?}",
            digest.checks
        );
        assert!(
            digest.summary.get("compression_probes").is_none(),
            "缺失字段不能伪造读数"
        );
    }

    #[test]
    fn report_without_schema_is_rejected() {
        let report = serde_json::json!({ "observations": [1] });
        assert!(
            run_context_digest(&report).is_err(),
            "缺 schema 字段应 fail-closed"
        );
    }

    #[test]
    fn tampered_digest_is_named_violation() {
        let mut digest = ContextDigest {
            schema: SCHEMA_CONTEXT_DIGEST.into(),
            source: "atlas.example/1".into(),
            digest: "sha256:XYZ".into(),
            summary: serde_json::json!({ "a": 1 }),
            checks: vec!["a 等于 1".into()],
        };
        assert!(!context_digest_violations(&digest).is_empty());
        digest.digest = format!("sha256:{}", "a".repeat(64));
        assert!(context_digest_violations(&digest).is_empty());
    }
}
