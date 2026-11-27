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

pub(crate) const ID_CONSUMPTION_GRAPH_SOUND: &str = "consumption.graph_sound";
pub(crate) const TH_CONSUMPTION_GRAPH_SOUND: &str =
    "消费图的引用、边端点、层级与精度不得回退或洗白（违例数 ≤ 0）";
pub(crate) const FIX_CONSUMPTION_GRAPH_SOUND: &str =
    "重新记录多级消费图；不要手改 nodes/edges 的 level 或 precision";

/// Verify an `atlas.consumption_graph/1` artifact: nodes and edges must obey the
/// multi-level consumption vocabulary.
pub(crate) fn check_consumption_graph_sound(value: &Value) -> Vec<Violation> {
    let graph: ConsumptionGraph = match serde_json::from_value(value.clone()) {
        Ok(graph) => graph,
        Err(error) => {
            return vec![violation(
                ID_CONSUMPTION_GRAPH_SOUND,
                TH_CONSUMPTION_GRAPH_SOUND,
                FIX_CONSUMPTION_GRAPH_SOUND,
                &format!("无法按 {SCHEMA_CONSUMPTION_GRAPH} 解析：{error}"),
            )]
        }
    };
    graph
        .violations()
        .into_iter()
        .map(|message| {
            violation(
                ID_CONSUMPTION_GRAPH_SOUND,
                TH_CONSUMPTION_GRAPH_SOUND,
                FIX_CONSUMPTION_GRAPH_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_CONSUMPTION_BUNDLE_SOUND: &str = "consumption.bundle_sound";
pub(crate) const TH_CONSUMPTION_BUNDLE_SOUND: &str =
    "bundle 内可双向确认身份的引用，level 必须与消费图节点相等、precision 强度不得强于节点声明；身份表冲突与引用违规数必须为 0（无法确认身份的引用计入 skipped_refs，不报违规）";
pub(crate) const FIX_CONSUMPTION_BUNDLE_SOUND: &str =
    "重新记录消费图或回执/血缘中的上游引用；不要手改 level 或 precision，也不要用更强精度替换生产方声明";

/// 一份产物的 bundle 逐份校验结果。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BundleArtifactReport {
    /// 产物在 bundle 中的序号（从 0 开始，按装载顺序）。
    pub index: usize,
    /// 自动识别的产物种类；推不出时为 `unknown`。
    pub kind: String,
    /// 既有 per-kind 三层闸报告。
    pub report: CheckReport,
}

/// bundle 门汇总报告：逐份产物结果、跨产物裁定与跳过计数。
///
/// 裁定边界：只裁定 bundle 内能按 `(digest, id)` 双向确认身份的引用；
/// 在 bundle 内找不到同身份对象的引用一律跳过并计入 [`BundleReport::skipped_refs`]，
/// 不报违规。store 级内容校验留待后续波次。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BundleReport {
    /// 跨产物一致性违规（规则 `consumption.bundle_sound`）。
    pub cross: Vec<Violation>,
    /// 逐份产物的既有三层闸结果，按装载顺序排列。
    pub per_artifact: Vec<BundleArtifactReport>,
    /// bundle 内找不到同 `(digest, id)` 身份而跳过的引用数。
    pub skipped_refs: usize,
}

impl BundleReport {
    /// bundle 门是否通过：每份产物通过且没有跨产物违规。
    pub fn ok(&self) -> bool {
        self.cross.is_empty() && self.per_artifact.iter().all(|entry| entry.report.ok)
    }
}

/// 校验一个 bundle：逐份跑既有 per-kind 三层闸，再跑跨产物身份一致性门。
///
/// 逐份结果按装载顺序保留；跨产物门只裁定 bundle 内能按 `(digest, id)` 双向确认
/// 身份的引用，找不到同身份对象的引用计入 `skipped_refs`，不报违规；store 级内容
/// 校验不在本入口，留待后续波次。
pub fn check_bundle(artifacts: &[Value]) -> BundleReport {
    let per_artifact = artifacts
        .iter()
        .enumerate()
        .map(|(index, artifact)| {
            let migrated = atlas_compute::migrate::migrate_artifact(artifact);
            let kind = detect_kind(&migrated).unwrap_or(KIND_UNKNOWN).to_string();
            let report = check_artifact(&kind, &migrated);
            BundleArtifactReport {
                index,
                kind,
                report,
            }
        })
        .collect();
    let (cross, skipped_refs) = check_consumption_bundle(artifacts);
    BundleReport {
        cross,
        per_artifact,
        skipped_refs,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Identity {
    level: String,
    precision: Option<String>,
}

fn precision_label(precision: &Option<String>) -> &str {
    precision.as_deref().unwrap_or("未声明")
}

/// 跨产物消费一致性门：只裁定 bundle 内可双向确认身份的引用。
///
/// 身份是 `(digest, id)` 二元组：消费图节点用 digest 定内容、id 定运行；引用只有在
/// bundle 内找到同身份节点时才参与裁定。找不到同身份对象的引用一律跳过并计入
/// `skipped_refs`，不报违规；store 级内容校验留待后续波次。身份命中时 level 必须
/// 相等，precision 强度不得强于节点声明（P0 最强、P4 最弱）。
pub(crate) fn check_consumption_bundle_sound(value: &Value) -> Vec<Violation> {
    match value.as_array() {
        Some(artifacts) => check_consumption_bundle(artifacts).0,
        None => vec![violation(
            ID_CONSUMPTION_BUNDLE_SOUND,
            TH_CONSUMPTION_BUNDLE_SOUND,
            FIX_CONSUMPTION_BUNDLE_SOUND,
            "bundle 门输入不是 JSON 数组，无法裁定跨产物身份",
        )],
    }
}

fn check_consumption_bundle(artifacts: &[Value]) -> (Vec<Violation>, usize) {
    let mut violations = Vec::new();
    let mut identities: BTreeMap<(String, String), Identity> = BTreeMap::new();
    let mut id_digests: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for (artifact_index, artifact) in artifacts.iter().enumerate() {
        if artifact.get("schema").and_then(Value::as_str) != Some(SCHEMA_CONSUMPTION_GRAPH) {
            continue;
        }
        let graph: ConsumptionGraph = match serde_json::from_value(artifact.clone()) {
            Ok(graph) => graph,
            Err(error) => {
                violations.push(violation(
                    ID_CONSUMPTION_BUNDLE_SOUND,
                    TH_CONSUMPTION_BUNDLE_SOUND,
                    FIX_CONSUMPTION_BUNDLE_SOUND,
                    &format!(
                        "artifacts[{artifact_index}] 无法按 {SCHEMA_CONSUMPTION_GRAPH} 解析，身份表不完整：{error}"
                    ),
                ));
                continue;
            }
        };
        for (node_index, node) in graph.nodes.iter().enumerate() {
            let id = node.id.trim().to_string();
            let digest = node.digest.trim().to_string();
            id_digests
                .entry(id.clone())
                .or_default()
                .insert(digest.clone());
            let identity = Identity {
                level: node.level.clone(),
                precision: node.precision.clone(),
            };
            let pair = (digest.clone(), id.clone());
            match identities.entry(pair) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(identity);
                }
                std::collections::btree_map::Entry::Occupied(slot) => {
                    let existing = slot.get();
                    if existing.level != identity.level {
                        violations.push(violation(
                            ID_CONSUMPTION_BUNDLE_SOUND,
                            TH_CONSUMPTION_BUNDLE_SOUND,
                            FIX_CONSUMPTION_BUNDLE_SOUND,
                            &format!(
                                "artifacts[{artifact_index}].nodes[{node_index}] 的身份 (digest={digest}, id={id}) 携带不同 level：表中 `{}`，本节点 `{}`",
                                existing.level, identity.level
                            ),
                        ));
                    }
                    if existing.precision != identity.precision {
                        violations.push(violation(
                            ID_CONSUMPTION_BUNDLE_SOUND,
                            TH_CONSUMPTION_BUNDLE_SOUND,
                            FIX_CONSUMPTION_BUNDLE_SOUND,
                            &format!(
                                "artifacts[{artifact_index}].nodes[{node_index}] 的身份 (digest={digest}, id={id}) 携带不同 precision：表中 `{}`，本节点 `{}`",
                                precision_label(&existing.precision),
                                precision_label(&identity.precision)
                            ),
                        ));
                    }
                }
            }
        }
    }

    for (id, digests) in &id_digests {
        if digests.len() > 1 {
            let listed = digests.iter().cloned().collect::<Vec<_>>().join(", ");
            violations.push(violation(
                ID_CONSUMPTION_BUNDLE_SOUND,
                TH_CONSUMPTION_BUNDLE_SOUND,
                FIX_CONSUMPTION_BUNDLE_SOUND,
                &format!(
                    "身份表冲突：同 id `{id}` 命中 {} 个不同 digest（{listed}）",
                    digests.len()
                ),
            ));
        }
    }

    let mut skipped_refs = 0usize;
    for (artifact_index, artifact) in artifacts.iter().enumerate() {
        match artifact.get("schema").and_then(Value::as_str) {
            Some(SCHEMA_PLAN_RECEIPT) => {
                let receipt: PlanReceipt = match serde_json::from_value(artifact.clone()) {
                    Ok(receipt) => receipt,
                    Err(error) => {
                        violations.push(violation(
                            ID_CONSUMPTION_BUNDLE_SOUND,
                            TH_CONSUMPTION_BUNDLE_SOUND,
                            FIX_CONSUMPTION_BUNDLE_SOUND,
                            &format!(
                                "artifacts[{artifact_index}] 无法按 {SCHEMA_PLAN_RECEIPT} 解析，upstream 未参与跨产物裁定：{error}"
                            ),
                        ));
                        continue;
                    }
                };
                for (reference_index, reference) in receipt.upstream.iter().enumerate() {
                    let at = format!("artifacts[{artifact_index}].upstream[{reference_index}]");
                    check_bundle_reference(
                        reference,
                        &at,
                        &identities,
                        &mut violations,
                        &mut skipped_refs,
                    );
                }
            }
            Some(SCHEMA_PLAN_CRYSTAL) => {
                let crystal: PlanCrystal = match serde_json::from_value(artifact.clone()) {
                    Ok(crystal) => crystal,
                    Err(error) => {
                        violations.push(violation(
                            ID_CONSUMPTION_BUNDLE_SOUND,
                            TH_CONSUMPTION_BUNDLE_SOUND,
                            FIX_CONSUMPTION_BUNDLE_SOUND,
                            &format!(
                                "artifacts[{artifact_index}] 无法按 {SCHEMA_PLAN_CRYSTAL} 解析，lineage.support 未参与跨产物裁定：{error}"
                            ),
                        ));
                        continue;
                    }
                };
                for (candidate_index, candidate) in crystal.candidates.iter().enumerate() {
                    for (lineage_index, lineage) in candidate.lineage.iter().enumerate() {
                        for (support_index, reference) in lineage.support.iter().enumerate() {
                            let at = format!(
                                "artifacts[{artifact_index}].candidates[{candidate_index}].lineage[{lineage_index}].support[{support_index}]"
                            );
                            check_bundle_reference(
                                reference,
                                &at,
                                &identities,
                                &mut violations,
                                &mut skipped_refs,
                            );
                        }
                    }
                }
            }
            _ => {}
        }
    }

    (violations, skipped_refs)
}

fn check_bundle_reference(
    reference: &ArtifactRef,
    at: &str,
    identities: &BTreeMap<(String, String), Identity>,
    violations: &mut Vec<Violation>,
    skipped_refs: &mut usize,
) {
    let digest = reference.digest.trim().to_string();
    let id = reference.id.trim().to_string();
    let identity = match identities.get(&(digest.clone(), id.clone())) {
        Some(identity) => identity,
        None => {
            *skipped_refs += 1;
            return;
        }
    };
    if reference.level != identity.level {
        violations.push(violation(
            ID_CONSUMPTION_BUNDLE_SOUND,
            TH_CONSUMPTION_BUNDLE_SOUND,
            FIX_CONSUMPTION_BUNDLE_SOUND,
            &format!(
                "{at}.level 为 `{}`，与消费图节点 (digest={digest}, id={id}) 的 `{}` 不相等",
                reference.level, identity.level
            ),
        ));
    }
    match (&reference.precision, &identity.precision) {
        (None, _) => {}
        (Some(used), None) => violations.push(violation(
            ID_CONSUMPTION_BUNDLE_SOUND,
            TH_CONSUMPTION_BUNDLE_SOUND,
            FIX_CONSUMPTION_BUNDLE_SOUND,
            &format!(
                "{at}.precision 声明为 `{used}`，但消费图节点 (digest={digest}, id={id}) 未声明 precision；不得把未声明精度的证据加强为 `{used}`"
            ),
        )),
        (Some(used), Some(declared)) => match (precision_tier(used), precision_tier(declared)) {
            (Some(used_tier), Some(declared_tier)) => {
                if used_tier < declared_tier {
                    violations.push(violation(
                        ID_CONSUMPTION_BUNDLE_SOUND,
                        TH_CONSUMPTION_BUNDLE_SOUND,
                        FIX_CONSUMPTION_BUNDLE_SOUND,
                        &format!(
                            "{at}.precision 为 `{used}`，强于消费图节点 (digest={digest}, id={id}) 的 `{declared}`；精度洗白不被接受"
                        ),
                    ));
                }
            }
            _ => violations.push(violation(
                ID_CONSUMPTION_BUNDLE_SOUND,
                TH_CONSUMPTION_BUNDLE_SOUND,
                FIX_CONSUMPTION_BUNDLE_SOUND,
                &format!(
                    "{at}.precision 或消费图节点的 precision 不是 P0–P4，无法比较强度"
                ),
            )),
        },
    }
}

#[cfg(test)]
mod tests;
