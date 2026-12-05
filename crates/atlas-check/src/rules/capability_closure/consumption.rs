//! 消费面守恒检查：消费图节点与 bundle 引用/身份的一致性。
//!
//! 2026-12-05 W156 拆分：正文逐字节搬自 capability_closure.rs（只移动，不重写）。

use super::*;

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
/// 不报违规。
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
/// 身份的引用，找不到同身份对象的引用计入 `skipped_refs`，不报违规。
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
/// `skipped_refs`，不报违规。身份命中时 level 必须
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

