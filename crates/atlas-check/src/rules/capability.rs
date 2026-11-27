//! `capability_plan.plan_law`: structural law for capability plans.

use crate::report::{violation, Violation};
use atlas_capability::{
    basis_cost_selection_violations, basis_cost_violations, harmonic, plan_violations,
    receipt_collection_violations, semantic_hypothesis_violations, BasisCostFace,
    BasisCostSelection, CapabilityDiscovery, CapabilityPlan, MeasurementBasis, ReceiptCollection,
    SemanticHypothesis, SCHEMA_MEASUREMENT_BASIS,
};
use serde_json::Value;
use std::collections::BTreeSet;

pub(crate) const ID_CAPABILITY_PLAN_LAW: &str = "capability_plan.plan_law";
pub(crate) const TH_CAPABILITY_PLAN_LAW: &str =
    "悬空 input/cell、后向 cell 引用、空 root 与完整计划 missing 项数必须 ≤ 0";
pub(crate) const FIX_CAPABILITY_PLAN_LAW: &str =
    "用 capability plan/discover 重新生成计划，或补齐 plan.inputs 与 cell 依赖；不要手写悬空边";
pub(crate) const ID_CAPABILITY_DISCOVERY_LAW: &str = "capability_discovery.plan_law";
pub(crate) const TH_CAPABILITY_DISCOVERY_LAW: &str =
    "发现报告内嵌 target 计划的悬空/后向引用项数必须 ≤ 0";
pub(crate) const FIX_CAPABILITY_DISCOVERY_LAW: &str =
    "重新运行 capability discover；不要手工改 target.plan 的 cell/input 引用";

pub(crate) fn check_capability_plan(value: &Value) -> Vec<Violation> {
    let plan: CapabilityPlan = match serde_json::from_value(value.clone()) {
        Ok(plan) => plan,
        Err(error) => {
            return vec![violation(
                ID_CAPABILITY_PLAN_LAW,
                TH_CAPABILITY_PLAN_LAW,
                FIX_CAPABILITY_PLAN_LAW,
                &format!("无法按 atlas.capability_plan/1 解析：{error}"),
            )]
        }
    };
    plan_violations(&plan)
        .into_iter()
        .map(|message| {
            violation(
                ID_CAPABILITY_PLAN_LAW,
                TH_CAPABILITY_PLAN_LAW,
                FIX_CAPABILITY_PLAN_LAW,
                &message,
            )
        })
        .collect()
}

pub(crate) fn check_capability_discovery(value: &Value) -> Vec<Violation> {
    let report: CapabilityDiscovery = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => {
            return vec![violation(
                ID_CAPABILITY_DISCOVERY_LAW,
                TH_CAPABILITY_DISCOVERY_LAW,
                FIX_CAPABILITY_DISCOVERY_LAW,
                &format!("无法按 atlas.capability_discovery/1 解析：{error}"),
            )]
        }
    };
    let mut out = Vec::new();
    for target in &report.targets {
        let Some(plan) = &target.plan else { continue; };
        for message in plan_violations(plan) {
            out.push(violation(
                ID_CAPABILITY_DISCOVERY_LAW,
                TH_CAPABILITY_DISCOVERY_LAW,
                FIX_CAPABILITY_DISCOVERY_LAW,
                &format!("{}：{message}", target.schema),
            ));
        }
    }
    out
}

pub(crate) const ID_PLAN_BASIS_COVERAGE: &str = "plan.basis_coverage";
pub(crate) const TH_PLAN_BASIS_COVERAGE: &str =
    "最小 L1 测量基的覆盖违例数必须 ≤ 0（覆盖/缺口互斥、每个覆盖项有合法 L2 计划、缺口有原因、近似比与算法一致）";
pub(crate) const FIX_PLAN_BASIS_COVERAGE: &str =
    "用 capability measurement_basis 重新求解；不要手改 covered_q/uncovered_q/plan/approximation";

/// Verify a `atlas.measurement_basis/1` artifact.
pub(crate) fn check_plan_basis_coverage(value: &Value) -> Vec<Violation> {
    let basis: MeasurementBasis = match serde_json::from_value(value.clone()) {
        Ok(basis) => basis,
        Err(error) => {
            return vec![violation(
                ID_PLAN_BASIS_COVERAGE,
                TH_PLAN_BASIS_COVERAGE,
                FIX_PLAN_BASIS_COVERAGE,
                &format!("无法按 {SCHEMA_MEASUREMENT_BASIS} 解析：{error}"),
            )]
        }
    };
    let mut messages = Vec::new();
    if basis.schema != SCHEMA_MEASUREMENT_BASIS {
        messages.push(format!(
            "schema 必须是 {SCHEMA_MEASUREMENT_BASIS}，得到 {}",
            basis.schema
        ));
    }
    if basis.complete != basis.uncovered_q.is_empty() {
        messages.push(format!(
            "complete={} 与 uncovered_q 数量 {} 不一致",
            basis.complete,
            basis.uncovered_q.len()
        ));
    }
    let mut covered: BTreeSet<&str> = BTreeSet::new();
    for schema in &basis.covered_q {
        if !covered.insert(schema.as_str()) {
            messages.push(format!("covered_q 重复 `{schema}`"));
        }
    }
    let mut gaps: BTreeSet<&str> = BTreeSet::new();
    for gap in &basis.uncovered_q {
        if covered.contains(gap.schema.as_str()) {
            messages.push(format!("`{}` 同时出现在 covered_q 与 uncovered_q", gap.schema));
        }
        if !gaps.insert(gap.schema.as_str()) {
            messages.push(format!("uncovered_q 重复 `{}`", gap.schema));
        }
        if gap.reason.trim().is_empty() {
            messages.push(format!("uncovered_q `{}` 没有原因", gap.schema));
        }
    }
    let mut required: BTreeSet<&str> = BTreeSet::new();
    for schema in &basis.required_l1 {
        if !required.insert(schema.as_str()) {
            messages.push(format!("required_l1 重复 `{schema}`"));
        }
    }
    for target in &basis.covered_q {
        let Some(plan) = basis.plan.get(target) else {
            messages.push(format!("covered_q `{target}` 没有派生计划"));
            continue;
        };
        if !plan.complete {
            messages.push(format!("covered_q `{target}` 的计划不完整"));
        }
        if &plan.target_schema != target {
            messages.push(format!(
                "covered_q `{target}` 的计划目标为 `{}`",
                plan.target_schema
            ));
        }
        for message in plan_violations(plan) {
            messages.push(format!("covered_q `{target}` 的计划违规：{message}"));
        }
        for input in &plan.inputs {
            if !required.contains(input.schema.as_str()) {
                messages.push(format!(
                    "covered_q `{target}` 的计划输入 `{}` 不在 required_l1",
                    input.schema
                ));
            }
        }
    }
    for target in basis.plan.keys() {
        if !covered.contains(target.as_str()) {
            messages.push(format!("plan 含未覆盖目标 `{target}`"));
        }
    }
    match basis.approximation.method.as_str() {
        "exact" => {
            if (basis.approximation.ratio_value - 1.0).abs() > 1e-12 {
                messages.push(format!(
                    "exact 近似比必须为 1，得到 {}",
                    basis.approximation.ratio_value
                ));
            }
        }
        "greedy" => {
            let expected = harmonic(basis.approximation.max_cover.max(1));
            if (basis.approximation.ratio_value - expected).abs() > 1e-9 {
                messages.push(format!(
                    "greedy 近似比 H({})={expected} 与声明 {} 不一致",
                    basis.approximation.max_cover, basis.approximation.ratio_value
                ));
            }
            if basis.approximation.ratio_symbol != "H(max_cover)" {
                messages.push(format!(
                    "greedy 近似比符号必须是 H(max_cover)，得到 {}",
                    basis.approximation.ratio_symbol
                ));
            }
        }
        other => messages.push(format!("未知近似方法 `{other}`")),
    }
    messages
        .into_iter()
        .map(|message| {
            violation(
                ID_PLAN_BASIS_COVERAGE,
                TH_PLAN_BASIS_COVERAGE,
                FIX_PLAN_BASIS_COVERAGE,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_SEMANTIC_HYPOTHESIS_SOUND: &str = "capability.semantic_hypothesis_sound";
pub(crate) const TH_SEMANTIC_HYPOTHESIS_SOUND: &str =
    "语义假设违例数必须 ≤ 0（status 必须由结构稳定性 + 待补 L1 重算：未稳定 ⇒ premature、稳定有待补 ⇒ proposed、稳定 L1 齐 ⇒ testable；authority 必须是 proposal 不得冒充新发现；现象/对照/反事实预测/可证伪条件/结构指针/出处非空）";
pub(crate) const FIX_SEMANTIC_HYPOTHESIS_SOUND: &str =
    "重跑 capability.hypothesize 让 status 由结构稳定性与待补 L1 重算；结构未稳定记 premature，语义假设永远是 proposal，不得手改成已确认发现";

pub(crate) fn check_semantic_hypothesis_sound(value: &Value) -> Vec<Violation> {
    let hypothesis: SemanticHypothesis = match serde_json::from_value(value.clone()) {
        Ok(hypothesis) => hypothesis,
        Err(error) => {
            return vec![violation(
                ID_SEMANTIC_HYPOTHESIS_SOUND,
                TH_SEMANTIC_HYPOTHESIS_SOUND,
                FIX_SEMANTIC_HYPOTHESIS_SOUND,
                &format!("无法按 atlas.semantic_hypothesis/1 解析：{error}"),
            )]
        }
    };
    semantic_hypothesis_violations(&hypothesis)
        .into_iter()
        .map(|message| {
            violation(
                ID_SEMANTIC_HYPOTHESIS_SOUND,
                TH_SEMANTIC_HYPOTHESIS_SOUND,
                FIX_SEMANTIC_HYPOTHESIS_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_BASIS_COST_FACE_SOUND: &str = "capability.basis_cost_face_sound";
pub(crate) const TH_BASIS_COST_FACE_SOUND: &str =
    "成本面违例数必须 ≤ 0（cost_face 必须等于选中 tap 的声明成本复算：只含 required_l1 中有声明者；missing_taps 排序去重且等于缺声明复算；complete 等于 missing 为空；内嵌测量基 schema 合法、成本 tap 名非空、出处非空；不补 0、不聚合标量）";
pub(crate) const FIX_BASIS_COST_FACE_SOUND: &str =
    "重跑 capability.basis_cost 让 cost_face/missing_taps/complete 由内嵌测量基+声明成本复算；成本维由调用方声明（核不硬编码维名/不聚合成标量），缺声明 tap 点名 missing_taps 不补 0，不得手改成本面结论";

pub(crate) fn check_basis_cost_face_sound(value: &Value) -> Vec<Violation> {
    let face: BasisCostFace = match serde_json::from_value(value.clone()) {
        Ok(face) => face,
        Err(error) => {
            return vec![violation(
                ID_BASIS_COST_FACE_SOUND,
                TH_BASIS_COST_FACE_SOUND,
                FIX_BASIS_COST_FACE_SOUND,
                &format!("无法按 atlas.basis_cost_face/1 解析：{error}"),
            )]
        }
    };
    basis_cost_violations(&face)
        .into_iter()
        .map(|message| {
            violation(
                ID_BASIS_COST_FACE_SOUND,
                TH_BASIS_COST_FACE_SOUND,
                FIX_BASIS_COST_FACE_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_RECEIPT_COLLECTION_SOUND: &str = "capability.receipt_collection_sound";
pub(crate) const TH_RECEIPT_COLLECTION_SOUND: &str =
    "回执集合违例数必须 ≤ 0（witnesses/rejected/duplicates/counts 必须全部由内嵌 sources+filter 复算：见证按回执内容摘要去重、摘要等于规范化 JSON 的 sha256、内嵌回执与投影一致、store:<digest> 来源必须核对通过、被拒来源具名保留、计数守恒 supplied = rejected + filtered_out + unique + duplicate_extra）";
pub(crate) const FIX_RECEIPT_COLLECTION_SOUND: &str =
    "重跑 capability.collect_receipts 让见证/拒绝/重复分组/计数由内嵌来源与筛选复算；不得手改摘要、内嵌回执或计数，不得把被拒来源静默丢弃，不得把同内容的多次出现冒充成多次已验证执行";

pub(crate) fn check_receipt_collection_sound(value: &Value) -> Vec<Violation> {
    let collection: ReceiptCollection = match serde_json::from_value(value.clone()) {
        Ok(collection) => collection,
        Err(error) => {
            return vec![violation(
                ID_RECEIPT_COLLECTION_SOUND,
                TH_RECEIPT_COLLECTION_SOUND,
                FIX_RECEIPT_COLLECTION_SOUND,
                &format!("无法按 atlas.receipt_collection/1 解析：{error}"),
            )]
        }
    };
    receipt_collection_violations(&collection)
        .into_iter()
        .map(|message| {
            violation(
                ID_RECEIPT_COLLECTION_SOUND,
                TH_RECEIPT_COLLECTION_SOUND,
                FIX_RECEIPT_COLLECTION_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_BASIS_COST_SELECTION_SOUND: &str = "capability.basis_cost_selection_sound";
pub(crate) const TH_BASIS_COST_SELECTION_SOUND: &str =
    "成本感知选择违例数必须 ≤ 0（selected/covered_q/uncovered_q/complete/cost_totals/budget_lines/unpriced/approximation/evaluations/frontier 必须全部由内嵌请求复算：目标轴是调用方声明的单个成本维、缺数值成本的候选进 unpriced 不补 0、预算是硬约束、无可行全覆盖时留 Pareto 前沿且 complete=false、贪心不得声称前沿或最优）";
pub(crate) const FIX_BASIS_COST_SELECTION_SOUND: &str =
    "重跑 capability.basis_cost_select 让选择与缺口由内嵌请求（测量基请求+声明成本+目标轴+预算）复算；不得手改 selected/cost_totals/unpriced/frontier，不得把缺成本补 0，不得发明权重或把多维聚合成总分";

pub(crate) fn check_basis_cost_selection_sound(value: &Value) -> Vec<Violation> {
    let selection: BasisCostSelection = match serde_json::from_value(value.clone()) {
        Ok(selection) => selection,
        Err(error) => {
            return vec![violation(
                ID_BASIS_COST_SELECTION_SOUND,
                TH_BASIS_COST_SELECTION_SOUND,
                FIX_BASIS_COST_SELECTION_SOUND,
                &format!("无法按 atlas.basis_cost_selection/1 解析：{error}"),
            )]
        }
    };
    basis_cost_selection_violations(&selection)
        .into_iter()
        .map(|message| {
            violation(
                ID_BASIS_COST_SELECTION_SOUND,
                TH_BASIS_COST_SELECTION_SOUND,
                FIX_BASIS_COST_SELECTION_SOUND,
                &message,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests;
