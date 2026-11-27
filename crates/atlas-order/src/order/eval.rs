//! 请求求值：逐对关系、全局前沿、传递性检查、切片枚举与视图过滤。

use serde_json::json;

use super::poset::{
    compare_pair, dilworth, labels_of, mirsky, prepare, relation_label, topological,
    ClassPoset, Relation, Slot,
};
use super::types::*;
use crate::{SCHEMA_ORDER_REPORT, SCHEMA_ORDER_REQUEST};

/// 由请求产出序报告。
pub fn evaluate_order(request: &OrderRequest, view: &str) -> Result<OrderReport, OrderError> {
    if !matches!(
        view,
        VIEW_FRONTIER | VIEW_ANTICHAIN | VIEW_DOMINANCE | VIEW_STRUCTURE
    ) {
        return Err(OrderError::undetermined(format!(
            "unknown_view: 视图 {view:?} 未登记（只有 frontier / antichain / dominance / structure）"
        )));
    }
    if request.max_slices == Some(0) {
        return Err(OrderError::missing(
            "max_slices_zero: 切片枚举预算为 0 ⇒ 什么都没枚举",
        ));
    }
    let prepared = prepare(request)?;
    let n = prepared.candidates.len();
    let d = prepared.axes.len();

    // 逐对关系。
    let mut pairwise: Vec<PairReport> = Vec::with_capacity(n * (n - 1) / 2);
    let mut assessments: Vec<Vec<Relation>> = vec![vec![Relation::Undetermined; n]; n];
    let mut conditional_involving: Vec<bool> = vec![false; n];
    let mut has_directed = false;
    let mut gaps: Vec<String> = Vec::new();
    for left in 0..n {
        for right in (left + 1)..n {
            let assessment = compare_pair(&prepared, left, right);
            assessments[left][right] = assessment.relation.clone();
            assessments[right][left] = match &assessment.relation {
                Relation::Dominates => Relation::DominatedBy,
                Relation::DominatedBy => Relation::Dominates,
                other => other.clone(),
            };
            if assessment.relation != Relation::Undetermined {
                has_directed = true;
            }
            if assessment.conditional {
                conditional_involving[left] = true;
                conditional_involving[right] = true;
            }
            for gap in &assessment.gaps {
                let entry = format!(
                    "{} vs {}：{}",
                    prepared.candidates[left].id, prepared.candidates[right].id, gap
                );
                if !gaps.contains(&entry) {
                    gaps.push(entry);
                }
            }
            pairwise.push(PairReport {
                left: prepared.candidates[left].id.clone(),
                right: prepared.candidates[right].id.clone(),
                relation: relation_label(&assessment.relation).into(),
                shared_axes: assessment
                    .shared
                    .iter()
                    .map(|a| prepared.axes[*a].id.clone())
                    .collect(),
                left_better: assessment.left_better.clone(),
                right_better: assessment.right_better.clone(),
                gaps: assessment.gaps.clone(),
                left_only: assessment.left_only.clone(),
                right_only: assessment.right_only.clone(),
                conditional: assessment.conditional,
            });
        }
    }

    // 全局极大元（只依赖一对一比较）。
    let front: Vec<String> = (0..n)
        .filter(|candidate| {
            !(0..n).any(|other| {
                other != *candidate && assessments[other][*candidate] == Relation::Dominates
            })
        })
        .map(|candidate| prepared.candidates[candidate].id.clone())
        .collect();
    let front_certain: Vec<String> = (0..n)
        .filter(|candidate| {
            !conditional_involving[*candidate]
                && !(0..n).any(|other| {
                    other != *candidate && assessments[other][*candidate] == Relation::Dominates
                })
        })
        .map(|candidate| prepared.candidates[candidate].id.clone())
        .collect();

    // 孤立候选：与所有其他候选都没有公共可比轴。单候选没有可比的对象，不算孤立。
    let isolated: Vec<String> = if n < 2 {
        Vec::new()
    } else {
        (0..n)
        .filter(|candidate| {
            (0..n).all(|other| {
                other == *candidate || assessments[*candidate][other] == Relation::Undetermined
            })
        })
        .map(|candidate| prepared.candidates[candidate].id.clone())
        .collect()
    };

    // 全局传递性检查（预算由调用方声明）。
    let mut transitivity_checked = false;
    let mut global_partial_order = None;
    let mut transitivity_witness: Option<Vec<String>> = None;
    if let Some(budget) = request.check_budget {
        let triples = (n as u64).saturating_pow(3);
        if triples <= budget as u64 {
            transitivity_checked = true;
            let mut witness = None;
            'outer: for a in 0..n {
                for b in 0..n {
                    if a == b || assessments[a][b] != Relation::Dominates {
                        continue;
                    }
                    for c in 0..n {
                        if c == a || c == b {
                            continue;
                        }
                        if assessments[b][c] == Relation::Dominates
                            && assessments[a][c] != Relation::Dominates
                        {
                            witness = Some(vec![
                                prepared.candidates[a].id.clone(),
                                prepared.candidates[b].id.clone(),
                                prepared.candidates[c].id.clone(),
                            ]);
                            break 'outer;
                        }
                    }
                }
            }
            global_partial_order = Some(witness.is_none());
            transitivity_witness = witness;
        }
    }

    // 切片枚举。
    let max_slices = request.max_slices.unwrap_or(u32::MAX) as usize;
    let mut slices: Vec<SliceReport> = Vec::new();
    let mut skipped_slices: usize = 0;
    let mut subsets_examined: usize = 0;
    for size in 1..=d {
        let mut combination: Vec<usize> = (0..size).collect();
        loop {
            subsets_examined += 1;
            if slices.len() >= max_slices {
                skipped_slices += 1;
            } else {
                let axis_ids: Vec<String> =
                    combination.iter().map(|a| prepared.axes[*a].id.clone()).collect();
                let directions: Vec<String> = combination
                    .iter()
                    .map(|a| prepared.axes[*a].direction.clone())
                    .collect();
                let mut groups: std::collections::BTreeMap<Vec<String>, Vec<usize>> =
                    std::collections::BTreeMap::new();
                for candidate in 0..n {
                    let mut calibers: Vec<String> = Vec::with_capacity(size);
                    let mut complete = true;
                    for axis in &combination {
                        match prepared.slots[candidate][*axis] {
                            Slot::Value(_) => {
                                calibers.push(
                                    prepared.calibers[candidate][*axis]
                                        .clone()
                                        .unwrap_or_default(),
                                );
                            }
                            _ => {
                                complete = false;
                                break;
                            }
                        }
                    }
                    if complete {
                        groups.entry(calibers).or_default().push(candidate);
                    }
                }
                for (calibers, mut members) in groups {
                    members.sort_by(|a, b| {
                        prepared.candidates[*a]
                            .id
                            .cmp(&prepared.candidates[*b].id)
                    });
                    let member_ids: Vec<String> = members
                        .iter()
                        .map(|m| prepared.candidates[*m].id.clone())
                        .collect();
                    let cells: Vec<Vec<i64>> = members
                        .iter()
                        .map(|m| {
                            combination
                                .iter()
                                .map(|a| match prepared.slots[*m][*a] {
                                    Slot::Value(cell) => cell.0,
                                    _ => 0,
                                })
                                .collect()
                        })
                        .collect();
                    let poset = ClassPoset::new(&axis_ids, &directions, &cells, &member_ids);
                    let maximal = poset.maximal();
                    let (chains, antichain, width) = dilworth(&poset);
                    let (layers, height) = mirsky(&poset)
                        .map(|(_, layers, height)| (layers, height))
                        .unwrap_or_else(|| (Vec::new(), 0));
                    let linear_extension = topological(&poset)
                        .map(|order| labels_of(&poset, &order))
                        .unwrap_or_default();
                    let collapsed = poset.m() == 1 && member_ids.len() > 1;
                    slices.push(SliceReport {
                        axes: axis_ids.clone(),
                        calibers,
                        members: member_ids,
                        front: labels_of(&poset, &maximal),
                        width,
                        antichain: labels_of(&poset, &antichain),
                        chains: chains
                            .iter()
                            .map(|chain| labels_of(&poset, chain))
                            .collect(),
                        layers: layers
                            .iter()
                            .map(|layer| labels_of(&poset, layer))
                            .collect(),
                        height,
                        linear_extension,
                        collapsed_into_one_indifference_class: collapsed,
                    });
                }
            }
            // 下一个组合（字典序）。
            let mut index = size;
            let mut advanced = false;
            while index > 0 {
                index -= 1;
                if combination[index] + 1 < d - (size - 1 - index) {
                    combination[index] += 1;
                    for next in (index + 1)..size {
                        combination[next] = combination[next - 1] + 1;
                    }
                    advanced = true;
                    break;
                }
            }
            if !advanced {
                break;
            }
        }
    }

    // 主切片：宽度最大；平局按轴 id 字典序。
    let mut primary: Option<&SliceReport> = None;
    for slice in &slices {
        if primary.is_none() {
            primary = Some(slice);
            continue;
        }
        let current = primary.unwrap();
        let better = slice.width > current.width
            || (slice.width == current.width && slice.axes < current.axes);
        if better {
            primary = Some(slice);
        }
    }
    let width_known_only = primary.map(|slice| slice.width).or({
        if n > 0 {
            Some(1)
        } else {
            None
        }
    });
    let width_including_isolated = width_known_only.map(|width| width + isolated.len());

    // 状态。
    let mut status = "ready".to_string();
    let mut reason: Option<String> = None;
    // 单候选没有逐对关系可判，但前沿即自身、宽度为 1 是平凡真结论（报告 §1.6.3）。
    let no_directed_conclusion = n >= 2 && !has_directed;
    if no_directed_conclusion {
        status = "undetermined".into();
        reason = Some(
            "no_directed_conclusion: 没有任何一对给出有向结论（全部缺读数 / 口径不等 / 无公共轴）"
                .into(),
        );
    } else if !gaps.is_empty() || skipped_slices > 0 || !isolated.is_empty() {
        status = "partial".into();
        let mut parts: Vec<String> = Vec::new();
        if !gaps.is_empty() {
            parts.push(format!("{} 条具名缺口", gaps.len()));
        }
        if skipped_slices > 0 {
            parts.push(format!("{skipped_slices} 个轴子集因预算未枚举"));
        }
        if !isolated.is_empty() {
            parts.push(format!("{} 个候选因缺读数孤立", isolated.len()));
        }
        reason = Some(parts.join("；"));
    }
    if global_partial_order == Some(false) {
        status = "partial".into();
        reason = Some(match reason {
            Some(previous) => format!("{previous}；全局关系非传递（witness 已点名）"),
            None => "全局关系非传递（witness 已点名）；切片内偏序结论仍有效".into(),
        });
    }

    // 视图过滤。
    let mut report = OrderReport {
        schema: SCHEMA_ORDER_REPORT.into(),
        view: view.into(),
        status,
        reason,
        axes: prepared.axes.clone(),
        candidate_count: n,
        front,
        front_certain,
        width_known_only,
        width_including_isolated,
        isolated,
        antichain: primary.map(|s| s.antichain.clone()).unwrap_or_default(),
        chains: primary.map(|s| s.chains.clone()).unwrap_or_default(),
        layers: primary.map(|s| s.layers.clone()).unwrap_or_default(),
        height: primary.map(|s| s.height),
        linear_extension: primary.map(|s| s.linear_extension.clone()).unwrap_or_default(),
        pairwise,
        slices,
        transitivity_checked,
        global_partial_order,
        transitivity_witness,
        gaps,
        skipped_slices: if skipped_slices > 0 {
            Some(skipped_slices)
        } else {
            None
        },
        provenance: json!({
            "estimator": "order_structure",
            "source": "declared_inputs",
            "synthetic_only": true,
            "zero_model": true,
            "view": view,
            "axes_declared": d,
            "candidates": n,
            "subsets_examined": subsets_examined,
            "max_slices": request.max_slices,
            "check_budget": request.check_budget,
            "reference": request.reference,
        }),
    };
    match view {
        VIEW_FRONTIER => {
            report.antichain.clear();
            report.chains.clear();
            report.layers.clear();
            report.height = None;
            report.linear_extension.clear();
            report.pairwise.clear();
            report.slices.clear();
        }
        VIEW_ANTICHAIN => {
            report.front.clear();
            report.front_certain.clear();
            report.pairwise.clear();
            report.slices.clear();
            report.transitivity_witness = None;
        }
        VIEW_DOMINANCE => {
            report.antichain.clear();
            report.chains.clear();
            report.layers.clear();
            report.height = None;
            report.linear_extension.clear();
            report.slices.clear();
            report.width_known_only = None;
            report.width_including_isolated = None;
        }
        _ => {}
    }
    Ok(report)
}

/// 请求端口的载荷标识。
pub fn order_request_schema() -> &'static str {
    SCHEMA_ORDER_REQUEST
}
