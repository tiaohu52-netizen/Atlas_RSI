use crate::verdict::FieldArtifact;

use super::super::types::*;
use super::aggregate::big_n_layers;
use super::{Aggregated, SelectedInternal};

pub(crate) fn model_summary(
    field: &FieldArtifact,
    agg: &Aggregated,
    lora_covered: f64,
) -> FusionModel {
    FusionModel {
        id: field.model.id.clone(),
        n_layers: big_n_layers(field),
        target_energy_total: agg.total,
        lora_reach_frac: if agg.total > 0.0 {
            lora_covered / agg.total
        } else {
            0.0
        },
        deficit_frac: if agg.total > 0.0 {
            (agg.total - lora_covered) / agg.total
        } else {
            0.0
        },
    }
}

pub(crate) fn missing(
    selected: &[SelectedInternal],
    regions: &[RegionCell],
    thresholds: &FusionThresholds,
) -> Vec<String> {
    let mut out = vec![
        "bridge 的 held-out 迁移读数（CE / Δpath），当前只有结构场与 CKA".to_string(),
        "匹配 null：同参数量随机 bridge、shuffled big states、Gaussian 特征，多 seed".to_string(),
        "big tap 状态的线性/非线性可读性：CKA 只测几何，不测可传递性".to_string(),
    ];
    if selected.is_empty() {
        out.push(format!(
            "没有候选同时过 CKA {:.2} 与 path {:.2}；条件最优桥位的路径护栏需要单独测量",
            thresholds.cka_floor, thresholds.path_floor
        ));
    }
    let no_path = regions.iter().filter(|r| r.path_cos.is_none()).count();
    if no_path > 0 {
        out.push(format!("{no_path} 个区域的 cos_response_path 未测"));
    }
    if regions
        .iter()
        .any(|r| r.layer < 0 && r.deficit_energy > 0.0)
    {
        out.push("embed 欠能位于 layer -1，任何 layer>=0 的桥都无法覆盖".to_string());
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn reasons(
    small: &FieldArtifact,
    big: &FieldArtifact,
    small_agg: &Aggregated,
    big_agg: &Aggregated,
    lora_covered: f64,
    deficit_total: f64,
    possibility: &Possibility,
    selected: &[SelectedInternal],
    cka: &FusionCka,
    thresholds: &FusionThresholds,
) -> Vec<String> {
    let mut why = Vec::new();
    why.push(format!(
        "small({}) 目标能量 {:.1}：LoRA 覆盖 {:.2}%，欠能 {:.2}%",
        small.model.id,
        small_agg.total,
        100.0 * lora_covered / small_agg.total,
        100.0 * deficit_total / small_agg.total
    ));
    let role_text: Vec<String> = possibility
        .deficit_by_role
        .iter()
        .filter(|(_, v)| **v > 0.0)
        .map(|(role, share)| format!("{role} {:.2}%", 100.0 * share))
        .collect();
    why.push(format!("欠能角色构成：{}", role_text.join(" / ")));
    why.push(format!(
        "big({}) 累计供给按 tap 读取；tap 0 是 embedding，min_tap={}",
        big.model.id, thresholds.min_tap
    ));
    if let Some(site) = &possibility.max_structural_site {
        why.push(format!(
            "结构上限：L{}←tap{}（CKA {:.3}，{:?}），相对 LoRA-only 最多 +{:.2} pp",
            site.small_layer,
            site.big_tap,
            site.cka,
            site.status,
            100.0 * site.marginal_reach_frac
        ));
    }
    if let Some(site) = &possibility.gate_pass_site {
        why.push(format!(
            "全门通过的最优：L{}←tap{}（CKA {:.3}），结构增量 +{:.2} pp",
            site.small_layer,
            site.big_tap,
            site.cka,
            100.0 * site.marginal_reach_frac
        ));
    } else if let Some(site) = &possibility.conditional_site {
        why.push(format!(
            "没有全门通过的桥；条件最优 L{}←tap{}（CKA {:.3}，{:?}），结构增量 +{:.2} pp",
            site.small_layer,
            site.big_tap,
            site.cka,
            site.status,
            100.0 * site.marginal_reach_frac
        ));
    }
    if selected.is_empty() {
        why.push(format!(
            "预算 {} 下没有可执行桥；上面给出的是需要补哪一项测量的条件解",
            thresholds.budget
        ));
    } else {
        for bridge in selected {
            why.push(format!(
                "选中 L{}←tap{}：新增覆盖 {:.2} pp，累计结构上限 {:.2}%，接口 {:?}",
                bridge.bridge.small_layer,
                bridge.bridge.big_tap,
                100.0 * bridge.bridge.newly_covered_share,
                100.0 * bridge.bridge.union_reach_frac,
                bridge.bridge.interface
            ));
        }
    }
    // 最大欠能层与它的最佳 CKA：这是“为什么早期欠能接不上”的结构事实。
    if let Some((layer, share)) = possibility
        .deficit_by_role
        .keys()
        .cloned()
        .flat_map(|role| {
            small_agg
                .cells
                .iter()
                .filter_map(move |((layer, r), cell)| {
                    (r == &role && cell.deficit() > 0.0).then_some((*layer, cell.deficit()))
                })
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
    {
        let best_cka = cka
            .cka
            .iter()
            .filter_map(|(tap_raw, row)| tap_raw.parse::<i32>().ok().map(|tap| (tap, row)))
            .filter(|(tap, _)| *tap >= thresholds.min_tap && *tap >= layer)
            .filter_map(|(_, row)| row.get(&layer.to_string()).copied())
            .fold(None::<f64>, |acc, v| Some(acc.map_or(v, |a| a.max(v))));
        why.push(format!(
            "最大欠能层 L{layer} 占 {:.2}%；它在 tap>=L 的最佳 CKA 为 {}，{} cka_floor {:.2}",
            100.0 * share / small_agg.total,
            best_cka.map_or("null".to_string(), |v| format!("{v:.3}")),
            best_cka
                .map(|v| if v >= thresholds.cka_floor {
                    "达到"
                } else {
                    "低于"
                })
                .unwrap_or("未测"),
            thresholds.cka_floor
        ));
    }
    let big_deficit = big_agg.cells.values().map(|c| c.deficit()).sum::<f64>() / big_agg.total;
    why.push(format!(
        "big 自身 LoRA 欠能 {:.2}%；两塔欠能角色相同，桥不能改变 big 的内部不可达",
        100.0 * big_deficit
    ));
    why
}
