//! `closure.fixpoint`, `crystal.lineage` and `shared_plan.receipt_sound`: closure replay,
//! crystal laws and the law of the execution receipts that support a crystal.

use crate::engine::CatalogContext;
use crate::report::{violation, CheckEntry, CheckReport, Violation};
use crate::{check_artifact, detect_kind, KIND_UNKNOWN};
use atlas_capability::{
    capability_closure_violations, path_digest, precision_tier,
    receipt_violations, ArtifactRef, CapabilityClosure, ConsumptionGraph, PlanCrystal,
    PlanReceipt, SCHEMA_CAPABILITY_CLOSURE, SCHEMA_CONSUMPTION_GRAPH, SCHEMA_PLAN_CRYSTAL,
    SCHEMA_PLAN_RECEIPT,
};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

mod consumption;
pub(crate) use consumption::{
    check_consumption_bundle_sound, check_consumption_graph_sound, FIX_CONSUMPTION_BUNDLE_SOUND,
    FIX_CONSUMPTION_GRAPH_SOUND, ID_CONSUMPTION_BUNDLE_SOUND, ID_CONSUMPTION_GRAPH_SOUND,
    TH_CONSUMPTION_BUNDLE_SOUND, TH_CONSUMPTION_GRAPH_SOUND,
};
pub use consumption::{check_bundle, BundleArtifactReport, BundleReport};

pub(crate) const ID_CLOSURE_FIXPOINT: &str = "closure.fixpoint";
pub(crate) const ID_RECURSION_CATALOG_ATTESTATION: &str = "recursion.catalog_attestation";
pub(crate) const TH_RECURSION_CATALOG_ATTESTATION: &str =
    "R3 report 必须绑定当前 Catalog digest、批准组合集合与同一 operation projection；缺少可信上下文或任一摘要/面不一致的数量必须为 0";
pub(crate) const FIX_RECURSION_CATALOG_ATTESTATION: &str =
    "通过 atlas check 的 Catalog-bound 模式校验，并从当前 Catalog/ATLAS_COMPOSITIONS 重新生成 R3 closure 与 measurement basis";
pub(crate) const TH_CLOSURE_FIXPOINT: &str =
    "闭包必须等于同一请求重放的结果，且每条见证计划从请求输入出发、结构合法（违例数 ≤ 0）";
pub(crate) const FIX_CLOSURE_FIXPOINT: &str =
    "用 capability closure 重新求解；不要手改 reachable/frontier/truncated 或见证计划";

pub(crate) fn check_recursion_catalog_attestation_offline(value: &Value) -> Vec<Violation> {
    let report: atlas_recursion::RecursionReport2 = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => return vec![violation(
            ID_RECURSION_CATALOG_ATTESTATION,
            TH_RECURSION_CATALOG_ATTESTATION,
            FIX_RECURSION_CATALOG_ATTESTATION,
            &format!("无法解析 recursion_report/2：{error}"),
        )],
    };
    // 只有「声明了能力主张」（closure 或测量基请求在场）的 R3 报告才需要 live Catalog 证明；
    // 如实产出 closure_missing / measurement_basis_missing 的报告没有可证的主张，离线可通过。
    let claims_capability = report.request.closure.is_some()
        || report.request.measurement_basis_request.is_some();
    if report.request.layers.iter().any(|layer| layer == atlas_recursion::LAYER_R3) && claims_capability {
        vec![violation(
            ID_RECURSION_CATALOG_ATTESTATION,
            TH_RECURSION_CATALOG_ATTESTATION,
            FIX_RECURSION_CATALOG_ATTESTATION,
            "离线规则不能证明当前 Catalog；请通过 CatalogContext 校验",
        )]
    } else {
        Vec::new()
    }
}

pub(crate) fn recursion_catalog_attestation_entry(
    value: &Value,
    context: Option<&CatalogContext>,
) -> CheckEntry {
    let violations = match context {
        None => vec![violation(
            ID_RECURSION_CATALOG_ATTESTATION,
            TH_RECURSION_CATALOG_ATTESTATION,
            FIX_RECURSION_CATALOG_ATTESTATION,
            "R3 当前 Catalog 证明缺少可信 CatalogContext",
        )],
        Some(context) => check_recursion_catalog_attestation(value, context),
    };
    CheckEntry {
        name: format!("infer:{ID_RECURSION_CATALOG_ATTESTATION}"),
        ok: violations.is_empty(),
        details: violations.into_iter().map(|item| item.message).collect(),
    }
}

fn check_recursion_catalog_attestation(
    value: &Value,
    context: &CatalogContext,
) -> Vec<Violation> {
    let mut violations = Vec::new();
    if let Err(errors) = context.validate() {
        return errors.into_iter().map(|message| violation(
            ID_RECURSION_CATALOG_ATTESTATION,
            TH_RECURSION_CATALOG_ATTESTATION,
            FIX_RECURSION_CATALOG_ATTESTATION,
            &message,
        )).collect();
    }
    let report: atlas_recursion::RecursionReport2 = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => return vec![violation(
            ID_RECURSION_CATALOG_ATTESTATION,
            TH_RECURSION_CATALOG_ATTESTATION,
            FIX_RECURSION_CATALOG_ATTESTATION,
            &format!("无法解析 recursion_report/2：{error}"),
        )],
    };
    let request = &report.request;
    if !request.layers.iter().any(|layer| layer == atlas_recursion::LAYER_R3) {
        return violations;
    }
    // 与核同一口径：只有声明了能力主张（closure / 测量基请求在场）才要求 attestation；
    // 诚实缺失报告没有可证的主张，不因缺 attestation 被拒。
    let claims_capability = request.closure.is_some() || request.measurement_basis_request.is_some();
    if !claims_capability {
        return violations;
    }
    let Some(attestation) = &request.catalog_attestation else {
        return vec![violation(
            ID_RECURSION_CATALOG_ATTESTATION,
            TH_RECURSION_CATALOG_ATTESTATION,
            FIX_RECURSION_CATALOG_ATTESTATION,
            "request 缺少 catalog_attestation",
        )];
    };
    let mut approved = context.approved_compositions.clone();
    approved.sort_by(|left, right| left.id.cmp(&right.id));
    let approved_ids = approved.iter().map(|item| item.id.clone()).collect::<Vec<_>>();
    let manifest_digest = context.catalog_digest();
    let composition_digest = context.composition_digest();
    if manifest_digest != attestation.catalog_digest {
        violations.push(violation(
            ID_RECURSION_CATALOG_ATTESTATION,
            TH_RECURSION_CATALOG_ATTESTATION,
            FIX_RECURSION_CATALOG_ATTESTATION,
            "request.catalog_attestation.catalog_digest 与当前 Catalog manifest 不一致",
        ));
    }
    let mut attested_ids = attestation.approved_compositions.clone();
    attested_ids.sort();
    attested_ids.dedup();
    if composition_digest != attestation.composition_digest
        || attestation.approved_compositions != approved_ids
        || attested_ids != attestation.approved_compositions
    {
        violations.push(violation(
            ID_RECURSION_CATALOG_ATTESTATION,
            TH_RECURSION_CATALOG_ATTESTATION,
            FIX_RECURSION_CATALOG_ATTESTATION,
            "批准组合 definitions/IDs 的摘要或清单与当前 ATLAS_COMPOSITIONS 不一致",
        ));
    }
    // 逐主张核对：attestation 的面必须与当前 Catalog 一致，且每个在场的能力面
    // （closure / 测量基请求）的 operation projection 都必须绑定同一可信面。
    if attestation.operations != context.operations {
        violations.push(violation(
            ID_RECURSION_CATALOG_ATTESTATION,
            TH_RECURSION_CATALOG_ATTESTATION,
            FIX_RECURSION_CATALOG_ATTESTATION,
            "catalog_attestation.operations 与当前 Catalog projection 不一致",
        ));
    }
    if let Some(closure) = &request.closure {
        if &closure.request.operations != &context.operations {
            violations.push(violation(
                ID_RECURSION_CATALOG_ATTESTATION,
                TH_RECURSION_CATALOG_ATTESTATION,
                FIX_RECURSION_CATALOG_ATTESTATION,
                "R3 closure 的 operation projection 与当前 Catalog 不一致",
            ));
        }
    }
    if let Some(basis) = &request.measurement_basis_request {
        if &basis.operations != &context.operations {
            violations.push(violation(
                ID_RECURSION_CATALOG_ATTESTATION,
                TH_RECURSION_CATALOG_ATTESTATION,
                FIX_RECURSION_CATALOG_ATTESTATION,
                "R3 measurement_basis 的 operation projection 与当前 Catalog 不一致",
            ));
        }
    }
    violations
}

/// Verify a `atlas.capability_closure/1` artifact by replaying its own request.
pub(crate) fn check_closure_fixpoint(value: &Value) -> Vec<Violation> {
    let closure: CapabilityClosure = match serde_json::from_value(value.clone()) {
        Ok(closure) => closure,
        Err(error) => {
            return vec![violation(
                ID_CLOSURE_FIXPOINT,
                TH_CLOSURE_FIXPOINT,
                FIX_CLOSURE_FIXPOINT,
                &format!("无法按 {SCHEMA_CAPABILITY_CLOSURE} 解析：{error}"),
            )]
        }
    };
    let messages = capability_closure_violations(&closure);
    messages
        .into_iter()
        .map(|message| {
            violation(
                ID_CLOSURE_FIXPOINT,
                TH_CLOSURE_FIXPOINT,
                FIX_CLOSURE_FIXPOINT,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_CRYSTAL_LINEAGE: &str = "crystal.lineage";
pub(crate) const TH_CRYSTAL_LINEAGE: &str =
    "结晶候选的支持度/摘要/lineage/条件分布/组合定义必须自洽（违例数 ≤ 0）";
pub(crate) const FIX_CRYSTAL_LINEAGE: &str =
    "用 capability crystallize 重新挖掘；不要手改 count/lineage/conditions/composition";

/// Verify a `atlas.plan_crystal/1` artifact: proposals must be self-consistent.
pub(crate) fn check_crystal_lineage(value: &Value) -> Vec<Violation> {
    let crystal: PlanCrystal = match serde_json::from_value(value.clone()) {
        Ok(crystal) => crystal,
        Err(error) => {
            return vec![violation(
                ID_CRYSTAL_LINEAGE,
                TH_CRYSTAL_LINEAGE,
                FIX_CRYSTAL_LINEAGE,
                &format!("无法按 {SCHEMA_PLAN_CRYSTAL} 解析：{error}"),
            )]
        }
    };
    let mut messages = Vec::new();
    if crystal.schema != SCHEMA_PLAN_CRYSTAL {
        messages.push(format!(
            "schema 必须是 {SCHEMA_PLAN_CRYSTAL}，得到 {}",
            crystal.schema
        ));
    }
    if crystal.threshold == 0 {
        messages.push("threshold 必须 ≥ 1".into());
    }
    let mut digests = BTreeSet::new();
    let mut supported = 0usize;
    for candidate in &crystal.candidates {
        if !digests.insert(candidate.digest.as_str()) {
            messages.push(format!("digest 重复 `{}`", candidate.digest));
        }
        let expected = path_digest(&candidate.path);
        if candidate.digest != expected {
            messages.push(format!(
                "候选 `{}` 的 digest 与路径重算不一致",
                candidate.digest
            ));
        }
        match serde_json::from_str::<Value>(&candidate.path) {
            Ok(Value::Array(_)) => {}
            _ => messages.push(format!(
                "候选 `{}` 的 path 不是结构化 JSON 数组",
                candidate.digest
            )),
        }
        if candidate.count != candidate.lineage.len() {
            messages.push(format!(
                "候选 `{}` count={} 与 lineage {} 不一致",
                candidate.digest,
                candidate.count,
                candidate.lineage.len()
            ));
        }
        if candidate.count < crystal.threshold {
            messages.push(format!(
                "候选 `{}` 支持度 {} 低于阈值 {}",
                candidate.digest, candidate.count, crystal.threshold
            ));
        }
        supported += candidate.count;
        match candidate.composition.validate() {
            Ok(()) => {}
            Err(errors) => {
                for error in errors {
                    messages.push(format!("候选 `{}` 的组合定义违规：{error}", candidate.digest));
                }
            }
        }
        // A single-root crystal must declare its typed output: without it the proposal
        // produces only the FC1 envelope and cannot be planned or closed over again.
        if candidate.composition.outputs.len() == 1 {
            match &candidate.composition.typed_output {
                None => messages.push(format!(
                    "候选 `{}` 只有一个输出却没有 typed_output；注册后它不会成为该 schema 的生产者",
                    candidate.digest
                )),
                Some(typed) if typed.step != candidate.composition.outputs[0] => messages.push(
                    format!(
                        "候选 `{}` 的 typed_output step `{}` 不是唯一输出 `{}`",
                        candidate.digest, typed.step, candidate.composition.outputs[0]
                    ),
                ),
                Some(typed) if typed.schema.trim().is_empty() => messages.push(format!(
                    "候选 `{}` 的 typed_output 缺 schema",
                    candidate.digest
                )),
                Some(_) => {}
            }
        } else if let Some(typed) = &candidate.composition.typed_output {
            if !candidate.composition.outputs.contains(&typed.step) {
                messages.push(format!(
                    "候选 `{}` 的 typed_output step `{}` 不在 outputs 里",
                    candidate.digest, typed.step
                ));
            }
        }
        let mut execution_ids = BTreeSet::new();
        for (lineage_index, lineage) in candidate.lineage.iter().enumerate() {
            if lineage.plan_id.trim().is_empty() || lineage.result_id.trim().is_empty() {
                messages.push(format!("候选 `{}` 的 lineage 缺 plan/result id", candidate.digest));
            }
            // 每条 lineage 的 support 是这条贡献记录当时消费的工件引用。
            // 不同执行的工件版本可以不同，因此不要求同一候选各条 lineage 的 support 一致；
            // 只要求每条引用本身逐字段合法。
            for (artifact_index, artifact) in lineage.support.iter().enumerate() {
                for message in artifact.violations() {
                    messages.push(format!(
                        "候选 `{}` 的 lineage[{lineage_index}] 的 support[{artifact_index}].{message}",
                        candidate.digest
                    ));
                }
            }
            // 执行身份去重：同一 execution_id 在一条 lineage 里出现两次，
            // 意味着同一执行被计了两次支持（重试不是新执行）。
            if let Some(execution_id) = &lineage.execution_id {
                if execution_id.trim().is_empty() {
                    messages.push(format!(
                        "候选 `{}` 的 lineage 含空 execution_id",
                        candidate.digest
                    ));
                } else if !execution_ids.insert(execution_id.as_str()) {
                    messages.push(format!(
                        "候选 `{}` 的 lineage 含重复 execution_id `{execution_id}`（同一执行只计一次）",
                        candidate.digest
                    ));
                }
            }
            if lineage.roots.is_empty() {
                messages.push(format!("候选 `{}` 的 lineage 没有 roots", candidate.digest));
            } else if lineage.roots != candidate.composition.outputs {
                messages.push(format!(
                    "候选 `{}` 的 lineage roots 与组合 outputs 不一致",
                    candidate.digest
                ));
            }
        }
        // The declared distribution must be the exact histogram of the lineage;
        // aggregate counts alone would let a drifting value hide behind the same key.
        let mut expected_conditions: std::collections::BTreeMap<String, std::collections::BTreeMap<String, u64>> =
            std::collections::BTreeMap::new();
        for lineage in &candidate.lineage {
            for (key, value) in &lineage.conditions {
                *expected_conditions
                    .entry(key.clone())
                    .or_default()
                    .entry(value.clone())
                    .or_insert(0) += 1;
            }
        }
        if expected_conditions != candidate.conditions {
            messages.push(format!(
                "候选 `{}` 的条件分布与 lineage 不一致",
                candidate.digest
            ));
        }
        let expected_conditioned: BTreeSet<&str> = expected_conditions
            .iter()
            .filter(|(_, values)| values.len() > 1)
            .map(|(key, _)| key.as_str())
            .collect();
        let mut seen = BTreeSet::new();
        for key in &candidate.conditioned {
            if !seen.insert(key.as_str()) {
                messages.push(format!("候选 `{}` 的 conditioned 重复 `{key}`", candidate.digest));
            }
        }
        if seen != expected_conditioned {
            messages.push(format!(
                "候选 `{}` 的 conditioned 与实际漂移条件不一致",
                candidate.digest
            ));
        }
    }
    let mut seen_unresolved = BTreeSet::new();
    for operation in &crystal.unresolved {
        if operation.trim().is_empty() {
            messages.push("unresolved 含空 operation id".into());
        } else if !seen_unresolved.insert(operation.as_str()) {
            messages.push(format!("unresolved 重复 `{operation}`"));
        }
    }
    if let Some(receipts) = crystal.meta.get("receipts").and_then(Value::as_u64) {
        if receipts < supported as u64 {
            messages.push(format!(
                "meta.receipts={receipts} 小于候选支持度合计 {supported}"
            ));
        }
    }
    messages
        .into_iter()
        .map(|message| {
            violation(
                ID_CRYSTAL_LINEAGE,
                TH_CRYSTAL_LINEAGE,
                FIX_CRYSTAL_LINEAGE,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_SHARED_PLAN_RECEIPT_SOUND: &str = "shared_plan.receipt_sound";
pub(crate) const TH_SHARED_PLAN_RECEIPT_SOUND: &str =
    "回执必须自证是同一次执行：plan/result 同一 id、root 与 cell 对得上、条件键值非空（违例数 ≤ 0）";
pub(crate) const FIX_SHARED_PLAN_RECEIPT_SOUND: &str =
    "用 atlas capability run --receipt 重新记录回执；不要手改 plan/result/conditions";

/// Verify an `atlas.shared_plan_receipt/1` artifact: the support a crystal claims must be
/// the execution the receipt actually describes.
pub(crate) fn check_shared_plan_receipt_sound(value: &Value) -> Vec<Violation> {
    let receipt: PlanReceipt = match serde_json::from_value(value.clone()) {
        Ok(receipt) => receipt,
        Err(error) => {
            return vec![violation(
                ID_SHARED_PLAN_RECEIPT_SOUND,
                TH_SHARED_PLAN_RECEIPT_SOUND,
                FIX_SHARED_PLAN_RECEIPT_SOUND,
                &format!("无法按 {SCHEMA_PLAN_RECEIPT} 解析：{error}"),
            )]
        }
    };
    receipt_violations(&receipt)
        .into_iter()
        .map(|message| {
            violation(
                ID_SHARED_PLAN_RECEIPT_SOUND,
                TH_SHARED_PLAN_RECEIPT_SOUND,
                FIX_SHARED_PLAN_RECEIPT_SOUND,
                &message,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests;
