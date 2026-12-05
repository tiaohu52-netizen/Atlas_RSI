//! 三层闸入口。

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::Digest;

/// Trusted caller-supplied Catalog snapshot for rules whose claims depend on live registration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogContext {
    /// Full Catalog manifest including variants and authority metadata.
    pub manifest: Value,
    /// Approved composition definitions in sorted id order.
    pub approved_compositions: Vec<atlas_assembly_contract::CompositionDefinition>,
    /// Canonical operation projection used by capability algorithms.
    pub operations: Vec<atlas_capability::OperationSpec>,
}

impl CatalogContext {
    /// Construct the exact cross-language operation projection from a full manifest.
    pub fn new(
        manifest: Value,
        approved_compositions: Vec<atlas_assembly_contract::CompositionDefinition>,
        operations: Vec<atlas_capability::OperationSpec>,
    ) -> Self {
        Self { manifest, approved_compositions, operations }
    }

    /// Stable digest of the full catalog manifest, including registered operation versions.
    pub fn catalog_digest(&self) -> String {
        digest_json(&self.manifest)
    }

    /// Stable digest of the approved composition definitions in their current order.
    pub fn composition_digest(&self) -> String {
        let mut approved = self.approved_compositions.clone();
        approved.sort_by(|left, right| left.id.cmp(&right.id));
        digest_json(&serde_json::to_value(&approved).unwrap_or(Value::Null))
    }

    /// Validate the serialized Catalog views and all derived capability surfaces.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let required = ["schema", "components", "operations", "variants", "authority"];
        let mut errors = Vec::new();
        for field in required {
            if self.manifest.get(field).is_none() {
                errors.push(format!("Catalog manifest 缺少 `{field}`"));
            }
        }
        if self.manifest["schema"].as_str() != Some(atlas_assembly_contract::SCHEMA_ASSEMBLY) {
            errors.push("Catalog manifest schema 必须是 atlas.assembly/1".into());
        }
        if !self.manifest["variants"].is_array() || self.manifest["authority"].as_str().unwrap_or("").trim().is_empty() {
            errors.push("Catalog manifest variants 必须是数组且 authority 必须非空".into());
        }
        if let Some(components) = self.manifest["components"].as_array() {
            let mut component_ids = std::collections::BTreeSet::new();
            for component in components {
                match serde_json::from_value::<atlas_assembly_contract::Component>(component.clone()) {
                    Ok(component) => {
                        if component.id.trim().is_empty() || !component_ids.insert(component.id.clone()) {
                            errors.push(format!("Catalog component id `{}` 缺失或重复", component.id));
                        }
                        if component.operations.iter().any(|operation| operation.component != component.id) {
                            errors.push(format!("Catalog component `{}` 包含 owner 不匹配的 operation", component.id));
                        }
                    }
                    Err(_) => {
                        errors.push("Catalog manifest 含无法解析的 Component descriptor".into());
                        break;
                    }
                }
            }
        }
        let manifest_operations = self.manifest["operations"].as_array();
        let component_operations = self.manifest["components"]
            .as_array()
            .map(|components| components.iter().flat_map(|component| {
                component.get("operations").and_then(Value::as_array).into_iter().flatten().cloned()
            }).collect::<Vec<_>>());
        match (manifest_operations, component_operations) {
            (Some(operations), Some(mut nested)) => {
                let ids = operations.iter().filter_map(|operation| operation["id"].as_str()).collect::<std::collections::BTreeSet<_>>();
                if ids.len() != operations.len() {
                    errors.push("Catalog manifest.operations 含缺失或重复 operation id".into());
                }
                let mut flat = operations.clone();
                flat.sort_by(|left, right| left["id"].as_str().cmp(&right["id"].as_str()));
                nested.sort_by(|left, right| left["id"].as_str().cmp(&right["id"].as_str()));
                if flat != nested {
                    errors.push("Catalog manifest components[].operations 与 operations 不一致".into());
                }
                let projection = operations.iter()
                    .map(|value| serde_json::from_value::<atlas_assembly_contract::Operation>(value.clone()))
                    .collect::<Result<Vec<_>, _>>();
                match projection {
                    Ok(operations) => {
                        let projected = operations.iter().map(operation_spec_from_manifest).collect::<Vec<_>>();
                        if atlas_capability::catalog_digest(&projected) != atlas_capability::catalog_digest(&self.operations) {
                            errors.push("CatalogContext.operations 与 manifest operation projection 不一致".into());
                        }
                    }
                    Err(error) => errors.push(format!("Catalog operation 无法解析：{error}")),
                }
            }
            _ => errors.push("Catalog manifest operations/components 必须是数组".into()),
        }
        let operation_versions: std::collections::BTreeMap<String, String> = self.manifest["operations"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|operation| Some((operation["id"].as_str()?.to_string(), operation["version"].as_str()?.to_string())))
            .collect();
        let component_operation_ids: std::collections::BTreeSet<String> = self.manifest["operations"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|operation| operation["id"].as_str().map(str::to_string))
            .collect();
        let mut approved = self.approved_compositions.clone();
        approved.sort_by(|left, right| left.id.cmp(&right.id));
        let mut ids = std::collections::BTreeSet::new();
        for composition in &approved {
            if !ids.insert(composition.id.as_str()) {
                errors.push(format!("approved composition `{}` 重复", composition.id));
            }
            if !component_operation_ids.contains(&composition.id) {
                errors.push(format!("approved composition `{}` 不在当前 Catalog", composition.id));
            }
            if operation_versions.get(&composition.id) != Some(&composition.version) {
                errors.push(format!("approved composition `{}` 的版本与 Catalog 不一致", composition.id));
            }
            for (operation, version) in &composition.locked_operations {
                if operation_versions.get(operation) != Some(version) {
                    errors.push(format!("approved composition `{}` 的 operation `{operation}` 版本锁不匹配", composition.id));
                }
            }
        }
        if errors.is_empty() { Ok(()) } else { Err(errors) }
    }

    /// Create the R3 request attestation from this trusted snapshot.
    pub fn attestation(&self) -> atlas_recursion::CatalogAttestation {
        let mut approved = self.approved_compositions.clone();
        approved.sort_by(|left, right| left.id.cmp(&right.id));
        atlas_recursion::CatalogAttestation {
            catalog_digest: self.catalog_digest(),
            composition_digest: self.composition_digest(),
            approved_compositions: approved.iter().map(|item| item.id.clone()).collect(),
            operations: self.operations.clone(),
        }
    }
}

/// Project a manifest operation into the capability operation spec, so catalog digests and planning compare the same fields.
pub fn operation_spec_from_manifest(
    operation: &atlas_assembly_contract::Operation,
) -> atlas_capability::OperationSpec {
    atlas_capability::OperationSpec {
        id: operation.id.clone(),
        component: operation.component.clone(),
        inputs: operation.inputs.iter().map(|port| atlas_capability::OperationPort {
            role: port.name.clone(),
            schema: port.schema.clone(),
            required: port.required,
            value: None,
        }).collect(),
        constraints: operation.constraints.iter().map(|constraint| atlas_capability::OperationConstraint {
            kind: constraint.kind.clone(),
            ports: constraint.ports.clone(),
        }).collect(),
        output_schema: operation.output.schema.clone(),
        read_only: operation.read_only,
        deterministic: operation.deterministic,
    }
}

fn digest_json(value: &Value) -> String {
    let canonical = value.to_string();
    format!("sha256:{}", hex::encode(sha2::Sha256::digest(canonical.as_bytes())))
}

use crate::array;
use crate::contract::contract_check;
use crate::detect::detect_kind;
use crate::report::{CheckEntry, CheckReport, Rule, KIND_ANY, KIND_UNKNOWN, UNVERIFIED_SUFFIX};
use crate::rules::{check_flow_plan, infer_rules, is_plan, lint_rules, ID_FLOW_PLAN};

// ---------------------------------------------------------------------------
// 三层闸的入口
// ---------------------------------------------------------------------------

/// 对一个产物跑完整三层闸：契约层 → 语义 lint 层 → 产物反推层。
///
/// 无外部上下文的离线入口仍可检查纯自洽合同；需要 live Catalog 证明的规则会 fail-closed。
pub fn check_artifact(kind: &str, artifact: &Value) -> CheckReport {
    check_artifact_with_context(kind, artifact, None)
}

/// 对产物运行三层闸，并把可信 Catalog snapshot 提供给依赖当前注册面的规则。
///
/// 逐臂判定以同类对象数组落盘；数组按元素逐项跑闸，再按检查名聚合。
pub fn check_artifact_with_context(
    kind: &str,
    artifact: &Value,
    context: Option<&CatalogContext>,
) -> CheckReport {
    if let Some(items) = artifact.as_array() {
        return array::check_array(kind, items);
    }
    // `/1` 计算产物在契约层之前迁移到 `/2`；否则新版 schema 会把旧产物判死。
    let migrated = atlas_compute::migrate::migrate_artifact(artifact);
    let artifact = &migrated;

    let mut checks: Vec<CheckEntry> = Vec::new();

    // 第一层：契约层。
    checks.push(contract_check(kind, artifact));

    // 旧格式：已识别，但没有 Rust 契约。披露项不是通过：未做字段级校验 ⇒ ok=false。
    if kind == "legacy" {
        let plan_note = if is_plan(artifact) {
            "；atlas.plan/1 另由 flow.plan_valid 做端口/引用/拓扑/预算校验"
        } else {
            ""
        };
        checks.push(CheckEntry {
            name: format!("legacy{UNVERIFIED_SUFFIX}"),
            ok: false,
            details: vec![format!(
                "旧格式 schema id 已识别；没有 Rust 类型契约，未做字段级校验（这不是通过）；字段校验请用对应的旧工具{plan_note}"
            )],
        });
        // 没有 schema ≠ 不能校验：计划用 atlas-flow 的真实诊断。
        if is_plan(artifact) {
            let violations = check_flow_plan(artifact);
            checks.push(CheckEntry {
                name: format!("lint:{ID_FLOW_PLAN}"),
                ok: violations.is_empty(),
                details: violations
                    .into_iter()
                    .map(|violation| violation.message)
                    .collect(),
            });
        }
    }

    // 第二层：语义 lint。
    for rule in lint_rules() {
        if rule.kind == kind || rule.kind == KIND_ANY {
            checks.push(rule_entry("lint", rule, artifact));
        }
    }

    // 第三层：产物反推。Catalog attestation 使用可信上下文替换离线 fail-closed 项。
    for rule in infer_rules() {
        if rule.kind != kind && rule.kind != KIND_ANY {
            continue;
        }
        if kind == "recursion_report_2"
            && rule.id == "recursion.catalog_attestation"
            && context.is_some()
        {
            checks.push(crate::rules::catalog_attestation_entry(artifact, context));
        } else {
            checks.push(rule_entry("infer", rule, artifact));
        }
    }

    let ok = checks.iter().all(|entry| entry.ok);
    CheckReport { ok, checks }
}

/// 自动判定产物种类后跑三层闸 —— **给 CLI 用的入口**。
///
/// **为什么要有这个入口**：调用方拿到的是「一份产物 JSON」，不一定带 `schema` 字段
/// （也可能是 NDJSON 的一行）。让每个调用方自己判种类，等于把 atlas-core 的版本常量
/// 抄到每个调用点 —— 版本一改就漂。
///
/// 推不出种类时用 [`KIND_UNKNOWN`]：契约层报「schema 生成失败」并降级，
/// 语义层与反推层没有适用规则（不会拿 bundle 的规则去查一个 scene）。
pub fn check_artifact_auto(artifact: &Value) -> CheckReport {
    let migrated = atlas_compute::migrate::migrate_artifact(artifact);
    let kind = detect_kind(&migrated).unwrap_or(KIND_UNKNOWN);
    check_artifact(kind, &migrated)
}

/// 解析 JSON 后跑三层闸；JSON 本身坏了也返回报告（错误是数据，不崩）。
pub fn check_artifact_json(kind: &str, json_text: &str) -> CheckReport {
    match serde_json::from_str::<Value>(json_text) {
        Ok(value) => check_artifact(kind, &value),
        Err(err) => CheckReport {
            ok: false,
            checks: vec![CheckEntry {
                name: "parse".to_string(),
                ok: false,
                details: vec![format!("产物不是合法 JSON：{err}")],
            }],
        },
    }
}

fn rule_entry(layer: &str, rule: &Rule, artifact: &Value) -> CheckEntry {
    let violations = (rule.check)(artifact);
    CheckEntry {
        name: format!("{layer}:{}", rule.id),
        ok: violations.is_empty(),
        details: violations.into_iter().map(|v| v.message).collect(),
    }
}
