//! The MCP self-check: the shared capability checks plus the worker-side ones.
//!
//! The shared checks live in `crate::capability::capability_checks` so that
//! `atlas capability doctor` and `atlas_doctor` cannot drift apart: two
//! copies of the same self-check would report different statuses for the same
//! machine. The worker-side checks and the known gaps come from the same
//! coverage inventory the `atlas_catalog` surface publishes, so the two faces
//! cannot disagree about what the worker declares either.
//!
//! The worker-side checks are labels, not booleans: a missing worker stays
//! "missing". It is never folded into false, and never into ok. A backend
//! registry that only declares manifests stays "declared"; an operation
//! inventory that was only observed stays "observed".

use super::{coverage, Service};
use crate::Fault;
use serde_json::{json, Value};

/// The published form of one worker-side check.
///
/// There is no "ok" boolean here on purpose: what is missing must stay a
/// label, so a caller can tell "not there" from "checked and fine".
fn label(name: &str, status: &str, detail: String) -> Value {
    json!({
        "name": name,
        "status": status,
        "detail": detail,
    })
}

/// The worker operations the inventory says are not usable.
fn blocked_operations(worker: &Value) -> Value {
    worker
        .get("blocked")
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()))
}

/// The self-check the `atlas_doctor` tool answers with.
pub(super) fn report(service: &mut Service) -> Result<Value, Fault> {
    let shared = crate::capability::capability_checks()?;
    let mut checks: Vec<Value> = Vec::new();

    // The worker runtime: where the Python worker would come from.
    match crate::worker::resolve_worker(None) {
        Ok(runtime) => checks.push(json!({
            "name": "worker",
            "status": "ok",
            "detail": runtime.source.as_str(),
            "error": Value::Null,
        })),
        Err(error) => checks.push(json!({
            "name": "worker",
            "status": "missing",
            "detail": error.to_string(),
            "error": error.to_string(),
        })),
    }

    // The Python interpreter the worker would run under.
    let python = crate::worker::resolve_python(None);
    checks.push(json!({
        "name": "python",
        "status": if python.command.is_empty() { "missing" } else { "ok" },
        "command": python.command,
        "detail": python.source.as_str(),
    }));

    // The worker-side inventory and the known gaps: the same coverage
    // inventory the catalog face publishes, so both faces count the same
    // things. A failure here stays a label; it is not folded into zero.
    let coverage = match service.invoker() {
        Ok(invoker) => match invoker.catalog() {
            Ok(catalog) => match coverage::inventory(catalog) {
                Ok(inventory) => inventory,
                Err(error) => json!({"error": error.to_string()}),
            },
            Err(error) => coverage::unavailable(&error.to_string())
                .unwrap_or_else(|error| json!({"error": error.to_string()})),
        },
        Err(error) => coverage::unavailable(&error.to_string())
            .unwrap_or_else(|error| json!({"error": error.to_string()})),
    };
    let worker = match coverage.get("worker") {
        Some(value) => value.clone(),
        None => Value::Null,
    };
    let backends = match coverage.get("backends") {
        Some(value) => value.clone(),
        None => Value::Null,
    };
    let summary = match coverage.get("summary") {
        Some(value) => value.clone(),
        None => Value::Null,
    };

    // 目录两面的计数口径：`atlas_catalog` 发布 manifest（native 编译契约 +
    // 登记进 manifest 的 worker.*），`capability_checks` 的 catalog/availability
    // 只跑 native 目录。两个数字都从同一份发现结果派生，差额由 catalog_scope 对账。
    let (native, _) = crate::catalog::discover()?;
    let scope = catalog_scope(&coverage, native.operations().len(), native.components().len());

    // The backend registry: the operations that need a backend read it from here.
    // A registry that only declares manifests is "declared", not "ok".
    let backend_status = match backends.get("status").and_then(Value::as_str) {
        Some(status) => status.to_string(),
        None => "missing".to_string(),
    };
    let backend_detail = match backends.get("count").and_then(Value::as_u64) {
        Some(count) => format!("{count} manifests"),
        None => match backends.get("reason").and_then(Value::as_str) {
            Some(reason) => reason.to_string(),
            None => "后端清单没有给出数量".to_string(),
        },
    };
    checks.push(json!({
        "name": "backends",
        "status": backend_status,
        "detail": backend_detail,
    }));

    // The worker operation inventory: how many operations the worker declares.
    // An inventory that was only observed is "observed", not "ok".
    checks.push(json!({
        "name": "worker_operations",
        "operation_count": summary.get("worker_operations").cloned().unwrap_or(Value::Null),
        "specimen_operation_count": summary.get("worker_specimen_operations").cloned().unwrap_or(Value::Null),
        "status": match worker.get("status").and_then(Value::as_str) {
            Some(status) => status.to_string(),
            None => "missing".to_string(),
        },
    }));

    // The shared checks: the same catalog/registry/port/planner checks the
    // CLI face runs.
    checks.extend(shared.iter().map(|check| check.to_json()));
    announce_catalog_scope(&mut checks, &scope);
    checks.push(json!({
        "name": "catalog_scope",
        "ok": scope["reconciled"],
        "status": match scope["reconciled"].as_bool() {
            Some(true) => "ok",
            Some(false) => "degraded",
            None => "unavailable",
        },
        "detail": scope["detail"],
        "operations": scope["operations"],
        "components": scope["components"],
        "fields": scope["fields"],
        "covers": scope["covers"],
        "excludes": scope["excludes"],
        "reason": scope["reason"],
        "sources": scope["sources"],
    }));

    // The task root the server was started with.
    let root = &service.tasks.root;
    checks.push(label(
        "task_root",
        if root.is_dir() { "ok" } else { "missing" },
        format!("{}", root.display()),
    ));

    let gaps = json!({
        "blocked_worker_operations": blocked_operations(&worker),
        "gap_closure_summary": match coverage.get("gap_closure_summary") {
            Some(value) => value.clone(),
            None => Value::Null,
        },
        "note": "缺 worker 或后端时先读 atlas_guide 的路线，再决定是否换模型或注册后端",
    });

    let status = if checks.iter().all(|check| {
        !matches!(
            check.get("status").and_then(Value::as_str),
            Some("missing") | Some("needs_backend") | Some("unavailable")
        )
    }) {
        "ok"
    } else {
        "degraded"
    };

    Ok(json!({
        "atlas_version": env!("CARGO_PKG_VERSION"),
        "checks": checks,
        "gaps": gaps,
        "scope": "现有面自检：worker/python 解析、后端注册表、worker 操作目录、目录/注册表/端口/规划器检查与已知缺口；目录类检查与 atlas capability doctor 同源；操作总量按 manifest 与 native 两面分解，见 catalog 与 catalog_scope 检查",
        "status": status,
        "store": &service.store,
        "task_root": root,
        "workspace": service.workspace,
    }))
}

/// 目录两面对账：manifest（atlas_catalog）与 native（capability_checks）之间的
/// 差额必须正好是 manifest 里登记的 worker.*。
///
/// 能不能把 manifest 当总数读，由 coverage 自己声明的口径（`summary.count_scope`）
/// 决定，不由数字反推：声明缺席或只覆盖 native 时，四个计数给 `null` 并写明原因，
/// `reconciled` 也给 `null`——不给缩小的数字，也不给一个恒真的对账。
fn catalog_scope(coverage: &Value, native_operations: usize, native_components: usize) -> Value {
    let catalog = coverage.get("catalog");
    let declared = coverage
        .get("summary")
        .and_then(|summary| summary.get("count_scope"));
    let covers_worker = declared
        .and_then(|scope| scope.get("covers"))
        .and_then(Value::as_array)
        .map(|covers| covers.iter().any(|cover| cover.as_str() == Some("worker")));
    let declared_reason = declared
        .and_then(|scope| scope.get("reason"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .filter(|reason| !reason.trim().is_empty());
    let declared_covers = declared
        .and_then(|scope| scope.get("covers"))
        .cloned()
        .unwrap_or(Value::Null);
    let declared_excludes = declared
        .and_then(|scope| scope.get("excludes"))
        .cloned()
        .unwrap_or(Value::Null);
    let fields = json!(["operations", "components"]);
    let sources = json!({
        "manifest": "atlas_catalog：Invoker::catalog() 的 manifest（native 编译契约 + 登记进 manifest 的 worker.*）",
        "native": "capability_checks：crate::catalog::discover()（与 availability 同一份发现结果）",
        "identity": "manifest = native + worker.*；components = native +（manifest 登记了 worker.* 时的 1）",
    });

    // 只有口径声明覆盖 worker 时，manifest 才是总数。
    if covers_worker != Some(true) {
        let reason = match (covers_worker, declared_reason) {
            (Some(false), Some(reason)) => reason,
            (Some(false), None) => {
                "coverage 声明这份目录只覆盖 native：manifest 不能当总数读，四个计数给 null".to_string()
            }
            _ => "coverage 没有声明计数口径（summary.count_scope 缺席）：无法判定 manifest 是否覆盖 worker.*，四个计数给 null".to_string(),
        };
        return json!({
            "operations": {
                "manifest": Value::Null,
                "native": native_operations,
                "worker": Value::Null,
            },
            "components": {
                "manifest": Value::Null,
                "native": native_components,
                "worker": Value::Null,
            },
            "reconciled": Value::Null,
            "fields": fields,
            "covers": declared_covers,
            "excludes": declared_excludes,
            "reason": reason,
            "detail": format!(
                "{reason}；native 子集：{native_operations} operations / {native_components} components"
            ),
            "sources": sources,
        });
    }

    let manifest_operations = catalog
        .and_then(|section| section.get("operation_count"))
        .and_then(Value::as_u64);
    let manifest_components = catalog
        .and_then(|section| section.get("component_count"))
        .and_then(Value::as_u64);
    let worker_operations = catalog
        .and_then(|section| section.get("worker_operations"))
        .and_then(Value::as_array)
        .map(|operations| operations.len() as u64);
    let worker_mounted = catalog
        .and_then(|section| section.get("worker_mounted"))
        .and_then(Value::as_bool);
    let worker_components = match worker_mounted {
        Some(true) => 1u64,
        _ => 0u64,
    };
    let reconciled = match (manifest_operations, manifest_components, worker_operations) {
        (Some(manifest), Some(components), Some(worker)) => Some(
            manifest == native_operations as u64 + worker
                && components == native_components as u64 + worker_components,
        ),
        _ => None,
    };
    let component_text = manifest_components
        .map_or_else(|| "?".to_string(), |count| count.to_string());
    let detail = match (manifest_operations, worker_operations) {
        (Some(manifest), Some(worker)) => format!(
            "manifest {manifest} operations / {component_text} components = native {native_operations} + worker.* {worker}（对账 {}）",
            match reconciled {
                Some(true) => "一致",
                Some(false) => "不一致",
                None => "未判定",
            }
        ),
        _ => "manifest 的 operation_count 不可读：目录未打开或 manifest 没有该字段，无法与 native 目录对账"
            .to_string(),
    };
    json!({
        "operations": {
            "manifest": manifest_operations,
            "native": native_operations,
            "worker": worker_operations,
        },
        "components": {
            "manifest": manifest_components,
            "native": native_components,
            "worker": worker_mounted.map(|_| worker_components),
        },
        "reconciled": reconciled,
        "fields": fields,
        "covers": declared_covers,
        "excludes": declared_excludes,
        "reason": Value::Null,
        "detail": detail,
        "sources": sources,
    })
}

/// 把对账结果挂到共享检查上：catalog 报 manifest 全量并列出分解，availability
/// 的数字标成 native 口径。
fn announce_catalog_scope(checks: &mut [Value], scope: &Value) {
    let operations = &scope["operations"];
    let components = &scope["components"];
    for check in checks.iter_mut() {
        match check.get("name").and_then(Value::as_str) {
            Some("catalog") => {
                if let (Some(manifest), Some(native), Some(worker)) = (
                    operations["manifest"].as_u64(),
                    operations["native"].as_u64(),
                    operations["worker"].as_u64(),
                ) {
                    check["detail"] = json!(format!(
                        "{manifest} operations / {} components（manifest 全量 = native {native} + worker.* {worker}）",
                        components["manifest"]
                    ));
                    check["count_scope"] = scope["sources"].clone();
                } else {
                    // 口径不完整时共享的 catalog 检查数的是 native 子集：标明这一点，
                    // 不让这个数字被读成 manifest 全量。
                    check["detail"] = json!(format!(
                        "native {} operations / {} components（manifest 全量不可读：{}）",
                        operations["native"],
                        components["native"],
                        scope["reason"]
                    ));
                    check["count_scope"] = json!({
                        "fields": scope["fields"],
                        "covers": scope["covers"],
                        "excludes": scope["excludes"],
                        "reason": scope["reason"],
                    });
                }
                check["operations"] = operations.clone();
                check["components"] = components.clone();
            }
            Some("availability") => {
                if let Some(worker) = operations["worker"].as_u64() {
                    let detail = check["detail"].as_str().unwrap_or_default();
                    check["detail"] = json!(format!(
                        "native {detail}（worker.* {worker} 个的可用性见 catalog 检查）"
                    ));
                }
                check["operations"] = json!({"native": operations["native"]});
                check["count_scope"] =
                    json!("native 目录：与 capability_checks 的 catalog 检查同一份发现结果");
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `coverage::inventory` 发布的口径：这份目录登记了 worker.* 且 worker 被观察到时
    /// `covers` 含 worker，manifest 才能当总数读。夹具只发布 `catalog_scope` 实际读取的
    /// 三项（covers / excludes / reason）；`fields` 由 `catalog_scope` 自己给出。
    fn coverage_fixture(operations: usize, components: usize, worker: usize, mounted: bool) -> Value {
        let worker_operations: Vec<Value> = (0..worker)
            .map(|index| json!({"operation": format!("worker.op{index}")}))
            .collect();
        let count_scope = if mounted {
            json!({
                "covers": ["native", "worker"],
                "excludes": [],
                "reason": Value::Null,
            })
        } else {
            json!({
                "covers": ["native"],
                "excludes": ["worker"],
                "reason": "worker 可达但这份目录没有登记任何 worker.* 操作：这四个字段只覆盖 native，因此给 null 而不是缩小的数字",
            })
        };
        json!({
            "summary": { "count_scope": count_scope },
            "catalog": {
                "operation_count": operations,
                "component_count": components,
                "worker_mounted": mounted,
                "worker_operations": worker_operations,
            }
        })
    }

    /// 契约：两个 MCP 面对操作总量给出同一口径，差额正好是登记的 worker.*。
    #[test]
    fn the_two_faces_reconcile_the_operation_total() {
        let scope = catalog_scope(&coverage_fixture(542, 76, 118, true), 424, 75);
        assert_eq!(scope["reconciled"], json!(true), "{scope}");
        assert_eq!(scope["operations"]["manifest"], json!(542));
        assert_eq!(scope["operations"]["native"], json!(424));
        assert_eq!(scope["operations"]["worker"], json!(118));
        assert_eq!(scope["components"]["worker"], json!(1));
        let detail = scope["detail"].as_str().expect("detail");
        assert!(detail.contains("manifest 542"), "{detail}");
        assert!(detail.contains("native 424"), "{detail}");
        assert!(detail.contains("worker.* 118"), "{detail}");
    }

    /// 契约：差额不成立时报不一致，而不是把两个数字并排放着。
    ///
    /// 把 reconciled 改成常量 true，这条就红。
    #[test]
    fn a_broken_identity_is_reported_as_a_mismatch() {
        let scope = catalog_scope(&coverage_fixture(542, 76, 100, true), 424, 75);
        assert_eq!(scope["reconciled"], json!(false), "{scope}");
        assert!(
            scope["detail"].as_str().expect("detail").contains("不一致"),
            "{scope}"
        );
    }

    /// 契约：共享检查的 catalog 报 manifest 全量并给出分解，availability 标 native 口径。
    #[test]
    fn the_shared_checks_quote_the_same_total() {
        let mut checks = vec![
            json!({"name": "catalog", "ok": true, "status": "ok", "detail": "424 operations / 75 components"}),
            json!({"name": "availability", "ok": true, "status": "ok", "detail": "424 ready / 0 unavailable"}),
            json!({"name": "ports", "ok": true, "status": "ok", "detail": "83 port schemas registered"}),
        ];
        let scope = catalog_scope(&coverage_fixture(542, 76, 118, true), 424, 75);
        announce_catalog_scope(&mut checks, &scope);
        assert_eq!(
            checks[0]["detail"],
            json!("542 operations / 76 components（manifest 全量 = native 424 + worker.* 118）")
        );
        assert_eq!(checks[0]["operations"]["manifest"], json!(542));
        assert_eq!(checks[0]["operations"]["native"], json!(424));
        assert_eq!(checks[0]["operations"]["worker"], json!(118));
        assert_eq!(
            checks[1]["detail"],
            json!("native 424 ready / 0 unavailable（worker.* 118 个的可用性见 catalog 检查）")
        );
        assert_eq!(checks[1]["operations"]["native"], json!(424));
        assert_eq!(checks[2]["detail"], json!("83 port schemas registered"));
    }

    /// 契约：coverage 声明只覆盖 native 时，manifest 不能当总数读——四个计数与
    /// `reconciled` 一律给 null 并写明原因，不给缩小的数字，也不给恒真的对账。
    #[test]
    fn a_native_only_scope_never_reports_a_total() {
        let scope = catalog_scope(&coverage_fixture(542, 76, 118, false), 424, 75);
        assert_eq!(scope["reconciled"], Value::Null, "{scope}");
        assert_eq!(scope["operations"]["manifest"], Value::Null, "{scope}");
        assert_eq!(scope["operations"]["worker"], Value::Null, "{scope}");
        assert_eq!(scope["components"]["manifest"], Value::Null, "{scope}");
        assert_eq!(scope["components"]["worker"], Value::Null, "{scope}");
        assert_eq!(scope["covers"], json!(["native"]), "{scope}");
        assert_eq!(scope["excludes"], json!(["worker"]), "{scope}");
        assert!(
            scope["reason"].as_str().expect("reason").contains("native"),
            "{scope}"
        );
    }

    /// 契约：coverage 根本没有声明计数口径时同样不给总数——不猜、不用数字反推。
    #[test]
    fn an_undeclared_scope_never_reports_a_total() {
        let mut coverage = coverage_fixture(542, 76, 118, true);
        coverage.as_object_mut().expect("object").remove("summary");
        let scope = catalog_scope(&coverage, 424, 75);
        assert_eq!(scope["reconciled"], Value::Null, "{scope}");
        assert_eq!(scope["operations"]["manifest"], Value::Null, "{scope}");
        assert_eq!(scope["components"]["manifest"], Value::Null, "{scope}");
        assert_eq!(scope["covers"], Value::Null, "{scope}");
        assert!(
            scope["reason"].as_str().expect("reason").contains("count_scope"),
            "{scope}"
        );
    }
}
