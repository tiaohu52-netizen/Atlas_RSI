//! `capability doctor`: local self-check without a model or backend.
//!
//! It verifies the layer an agent actually needs: catalog discovery, registry
//! identity, port contract coverage, the exact-port planner, one shared-plan
//! execution, and the registered discipline rules.
//!
//! The checks live in one function so that the MCP `atlas_doctor` tool and this
//! command cannot drift apart: two copies of the same self-check would report
//! different statuses for the same machine.

use super::{operation_specs, write_value, PORT_SCHEMA_EXCEPTIONS};
use crate::{Args, Fault};
use atlas_assembly::{run_shared_plan, Catalog, SharedNode, SharedPlan, TypedValue};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// One self-check: a name, whether it passed, the honest status label and the
/// detail behind it.
pub(crate) struct CapabilityCheck {
    pub name: &'static str,
    pub ok: bool,
    pub status: &'static str,
    pub detail: String,
}

impl CapabilityCheck {
    /// The published form. Both surfaces print the same object, so a caller can
    /// compare them field by field.
    pub(crate) fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "ok": self.ok,
            "status": self.status,
            "detail": self.detail,
        })
    }
}

fn check(name: &'static str, ok: bool, detail: String) -> CapabilityCheck {
    CapabilityCheck {
        name,
        ok,
        status: if ok { "ok" } else { "degraded" },
        detail,
    }
}

/// The checks `atlas capability doctor` runs, over the discovered catalog.
///
/// The MCP `atlas_doctor` tool calls this same function: one implementation,
/// one status per check.
pub(crate) fn capability_checks() -> Result<Vec<CapabilityCheck>, Fault> {
    let (catalog, _) = crate::catalog::discover()?;
    capability_checks_on(&catalog)
}

/// 同一份检查跑在一份已经发现过的目录上：调用方已经 `discover()` 时不必再发现一次。
pub(crate) fn capability_checks_on(catalog: &Catalog) -> Result<Vec<CapabilityCheck>, Fault> {
    let mut checks = Vec::new();
    let operations = catalog.operations();
    let components: BTreeSet<&str> = operations
        .iter()
        .map(|operation| operation.component.as_str())
        .collect();
    checks.push(check(
        "catalog",
        !operations.is_empty(),
        format!(
            "{} operations / {} components",
            operations.len(),
            components.len()
        ),
    ));
    let unavailable: Vec<&str> = operations
        .iter()
        .filter(|operation| operation.availability != atlas_assembly::Availability::Ready)
        .map(|operation| operation.id.as_str())
        .collect();
    checks.push(check(
        "availability",
        unavailable.is_empty(),
        format!(
            "{} ready / {} unavailable",
            operations.len() - unavailable.len(),
            unavailable.len()
        ),
    ));

    let registry = atlas_registry::entries();
    let mut kinds = BTreeSet::new();
    let mut ids = BTreeSet::new();
    let mut registry_ok = true;
    for entry in registry {
        if !kinds.insert(entry.kind) || !ids.insert(entry.schema_id) {
            registry_ok = false;
        }
    }
    checks.push(check(
        "registry",
        registry_ok,
        format!("{} kinds / {} ids", kinds.len(), ids.len()),
    ));

    let mut known: BTreeSet<&str> = registry.iter().map(|entry| entry.schema_id).collect();
    for (_, schema_id) in atlas_registry::alias_ids() {
        known.insert(schema_id);
    }
    let mut ports: BTreeSet<String> = BTreeSet::new();
    for operation in &operations {
        ports.insert(operation.output.schema.clone());
        for port in &operation.inputs {
            ports.insert(port.schema.clone());
        }
    }
    let unregistered: Vec<&String> = ports
        .iter()
        .filter(|schema| !known.contains(schema.as_str()))
        .collect();
    // Native/worker subprocess bridges carry a raw JSON envelope; `application/json`
    // names its media type, not a typed contract. The exception list is declared once and
    // read by the audit report too, so both surfaces judge the same catalog alike.
    let ports_ok = unregistered.iter().all(|schema| {
        matches!(schema.as_str(), "atlas.plan/1")
            || PORT_SCHEMA_EXCEPTIONS.contains(&schema.as_str())
    });
    checks.push(check(
        "ports",
        ports_ok,
        if unregistered.is_empty() {
            format!("{} port schemas registered", ports.len())
        } else {
            format!(
                "{} port schemas; unregistered: {}",
                ports.len(),
                unregistered
                    .iter()
                    .map(|schema| schema.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        },
    ));

    match operation_specs(catalog) {
        Ok(specs) => {
            let plan = atlas_capability::plan(
                &specs,
                &["atlas.value.json/1"],
                "atlas.check_report/1",
            );
            let law = atlas_capability::plan_violations(&plan);
            let plan_ok = plan.complete
                && law.is_empty()
                && plan
                    .nodes
                    .iter()
                    .map(|node| node.operation.as_str())
                    .collect::<Vec<_>>()
                    == ["check.artifact"];
            checks.push(check(
                "plan",
                plan_ok,
                format!(
                    "complete={} nodes={} law_errors={}",
                    plan.complete,
                    plan.nodes.len(),
                    law.len()
                ),
            ));
        }
        Err(error) => checks.push(check("plan", false, error.to_string())),
    }

    let mut globals = BTreeMap::new();
    globals.insert(
        "probe".to_string(),
        TypedValue {
            schema: "atlas.value.json/1".into(),
            value: json!({"probe": "doctor"}),
        },
    );
    let plan = SharedPlan {
        schema: atlas_assembly::shared_plan::SCHEMA_SHARED_PLAN.into(),
        id: "capability-doctor".into(),
        globals,
        nodes: vec![SharedNode {
            id: "n1".into(),
            operation: "check.artifact".into(),
            kind: atlas_assembly::shared_plan::NODE_KIND_CATALOG.into(),
            effect: "read".into(),
            inputs: BTreeMap::from([("artifact".into(), "global:probe".into())]),
            semantic_key: String::new(),
            semantic: None,
            output_schema: "atlas.check_report/1".into(),
        }],
        derivations: Vec::new(),
        roots: vec!["n1".into()],
    };
    match run_shared_plan(catalog, None, &plan, &plan.roots, None) {
        Ok(result) => {
            let step_ok = result
                .steps
                .get("n1")
                .map(|step| {
                    step.status == "ready"
                        && step
                            .output
                            .as_ref()
                            .map(|output| output.schema.as_str())
                            == Some("atlas.check_report/1")
                })
                .unwrap_or(false);
            checks.push(check(
                "shared_plan_run",
                result.complete && result.evaluations == 1 && step_ok,
                format!(
                    "complete={} evaluations={} status={}",
                    result.complete,
                    result.evaluations,
                    result
                        .steps
                        .get("n1")
                        .map(|step| step.status.as_str())
                        .unwrap_or("absent")
                ),
            ));
        }
        Err(error) => checks.push(check("shared_plan_run", false, error)),
    }

    let required_rules = [
        "capability_plan.plan_law",
        "shared_plan.structure",
        "shared_plan_result.complete",
    ];
    let missing_rules: Vec<&str> = required_rules
        .iter()
        .copied()
        .filter(|id| atlas_check::rule_by_id(id).is_none())
        .collect();
    checks.push(check(
        "rules",
        missing_rules.is_empty(),
        if missing_rules.is_empty() {
            format!("{} discipline rules registered", required_rules.len())
        } else {
            format!("missing rules: {}", missing_rules.join(", "))
        },
    ));

    Ok(checks)
}

/// native 面在 CLI 自检里的来源：与 `availability` 同一份发现结果。
const NATIVE_SOURCE: &str =
    "capability_checks：crate::catalog::discover()（与 availability 同一份发现结果）";

pub(super) fn doctor_capabilities(args: &Args) -> Result<(), Fault> {
    // 一份发现结果同时供检查与口径使用：同一份目录不需要发现两次。
    let (catalog, _) = crate::catalog::discover()?;
    let checks = capability_checks_on(&catalog)?;
    // 目录两面的计数口径：默认只报这份目录的 native 登记口径，不探测 worker ——
    // worker.* 的登记量要起 Python 解释器并导入每个 op 模块（见 scope 的 reason）；
    // `--probe` 才现场把 worker.* 挂到克隆上量一次，报 manifest 全量。
    let scope = if args.switch("probe") {
        super::scope::CatalogScope::with_worker_probe(&catalog)
    } else {
        super::scope::CatalogScope::native_only(&catalog)
    };
    let mut published: Vec<Value> = checks.iter().map(CapabilityCheck::to_json).collect();
    scope.announce(&mut published, NATIVE_SOURCE);
    let ok = checks.iter().all(|check| check.ok) && scope.check_passes();
    // 口径以元数据发布：检查是「通过 / 未通过」，没探测 worker 就不替对账下判定，
    // 所以它不进 checks，而是与 checks 并列。
    let mut value = json!({
        "ok": ok,
        "checks": published,
        "catalog_scope": scope.to_json(NATIVE_SOURCE),
    });
    if let Some(version) = option_env!("ATLAS_CODE_VERSION") {
        value["code_version"] = Value::from(version);
    }
    write_value(&value, args.flag("out").map(Path::new), args.switch("json"))?;
    if ok {
        Ok(())
    } else {
        Err(Fault::Runtime("capability doctor 有检查未通过".into()))
    }
}
