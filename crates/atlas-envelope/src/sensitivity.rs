//! Method sensitivity: compare the conclusion labels the measurement side declared.
//!
//! The verdict reads **only** declared conclusion labels. Numeric spread is reported
//! and never decides anything: Atlas does not manufacture a threshold out of a number
//! and then claim the method is sensitive to it. `untested` and `undetermined` are
//! deferred states carrying what is missing, not passes.

use crate::contract::*;
use crate::schema::{SCHEMA_METHOD_PROTOCOL, SCHEMA_METHOD_SENSITIVITY, SCHEMA_SENSITIVITY_REQUEST};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

/// 一条可比组在网格里的位置：除被变化维度外，其余声明维度的取值。
///
/// `None` 表示这条观测没声明该维度——它按「未声明」归为同一档，Atlas 不替观测补值。
type GridKey = Vec<(String, Option<String>)>;

/// 一个可比组：固定住其他维度，只在 `dimension` 上取到若干 variant。
struct Group<'a> {
    dimension: &'a str,
    key: GridKey,
    by_variant: BTreeMap<&'a str, Vec<&'a MethodObservation>>,
    comparable: bool,
}

/// Compare declared conclusion labels across variants of each declared dimension.
pub fn assess(request: &SensitivityRequest) -> Result<MethodSensitivity, String> {
    if request.schema != SCHEMA_SENSITIVITY_REQUEST {
        return Err(format!(
            "request schema 应为 {SCHEMA_SENSITIVITY_REQUEST}，得到 {}",
            request.schema
        ));
    }
    let protocol = &request.protocol;
    if protocol.schema != SCHEMA_METHOD_PROTOCOL {
        return Err(format!(
            "protocol schema 应为 {SCHEMA_METHOD_PROTOCOL}，得到 {}",
            protocol.schema
        ));
    }
    if protocol.dimensions.is_empty() {
        return Err("protocol.dimensions 为空；没有维度就没有可比组".into());
    }
    if request.observations.is_empty() {
        return Err("sensitivity 需要至少一条观测；空网格不能给出任何判定".into());
    }
    let mut declared: BTreeSet<&str> = BTreeSet::new();
    for dimension in &protocol.dimensions {
        if !declared.insert(dimension.name.as_str()) {
            return Err(format!("协议维度名重复：{}", dimension.name));
        }
        let mut variants = BTreeSet::new();
        for variant in &dimension.variants {
            if !variants.insert(variant) {
                return Err(format!(
                    "维度 `{}` 的 variant 重复：{variant}",
                    dimension.name
                ));
            }
        }
    }
    let mut ids = BTreeSet::new();
    let mut rows: Vec<(BTreeMap<&str, &str>, &MethodObservation)> = Vec::new();
    for observation in &request.observations {
        if !ids.insert(observation.id.as_str()) {
            return Err(format!("观测 id 重复：{}", observation.id));
        }
        let mut assignments: BTreeMap<&str, &str> = BTreeMap::new();
        for variant in &observation.variant {
            if !declared.contains(variant.dimension.as_str()) {
                return Err(format!(
                    "观测 `{}` 声明了协议里没有的维度 `{}`；网格以 protocol.dimensions 为准",
                    observation.id, variant.dimension
                ));
            }
            if assignments
                .insert(variant.dimension.as_str(), variant.value.as_str())
                .is_some()
            {
                return Err(format!(
                    "观测 `{}` 重复声明维度 `{}`",
                    observation.id, variant.dimension
                ));
            }
        }
        if assignments.is_empty() {
            return Err(format!(
                "观测 `{}` 没有声明任何维度取值，无法归入方法网格",
                observation.id
            ));
        }
        rows.push((assignments, observation));
    }
    let mut groups: Vec<Group> = Vec::new();
    let mut untested_dimensions: Vec<String> = Vec::new();
    for dimension in &declared {
        let dimension_groups = groups_for(*dimension, &declared, &rows);
        if dimension_groups.iter().all(|group| !group.comparable) {
            untested_dimensions.push((*dimension).to_string());
        }
        groups.extend(dimension_groups);
    }
    let mut control_gaps: Vec<ControlGap> = Vec::new();
    for (_, observation) in &rows {
        for control in &protocol.required_controls {
            if !observation.controls.iter().any(|done| done == control) {
                control_gaps.push(ControlGap {
                    observation: observation.id.clone(),
                    control: control.clone(),
                });
            }
        }
    }
    let label_gaps: Vec<&str> = rows
        .iter()
        .filter(|(_, observation)| observation.conclusion.is_none())
        .map(|(_, observation)| observation.id.as_str())
        .collect();
    let mut reasons: Vec<String> = Vec::new();
    if !label_gaps.is_empty() {
        reasons.push(format!(
            "以下观测没有声明结论标签，无法参与比较：{}",
            label_gaps.join(", ")
        ));
    }
    if !control_gaps.is_empty() {
        reasons.push(format!(
            "以下观测缺少协议声明的必需控制：{}，因此不能主张「换方法结论不变」",
            control_gaps
                .iter()
                .map(|gap| format!("{}:{}", gap.observation, gap.control))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let mut flips: Vec<String> = Vec::new();
    let mut contradictory = false;
    for group in groups.iter().filter(|group| group.comparable) {
        let mut labels: BTreeSet<&str> = BTreeSet::new();
        for (variant, observations) in &group.by_variant {
            let mut variant_labels: BTreeSet<&str> = BTreeSet::new();
            for observation in observations {
                if let Some(conclusion) = &observation.conclusion {
                    variant_labels.insert(conclusion.as_str());
                }
            }
            if variant_labels.len() > 1 {
                contradictory = true;
                reasons.push(format!(
                    "同一 variant 声明了互相矛盾的结论标签（维度 `{}`，variant `{variant}`：{}）",
                    group.dimension,
                    variant_labels
                        .iter()
                        .copied()
                        .collect::<Vec<_>>()
                        .join(" / ")
                ));
            }
            labels.extend(variant_labels);
        }
        if labels.len() > 1 {
            flips.push(group.dimension.to_string());
        }
    }
    flips.sort();
    flips.dedup();
    let missing_cells = missing_cells_for(&groups, protocol);
    let status = if !label_gaps.is_empty() || !control_gaps.is_empty() || contradictory {
        SensitivityStatus::Undetermined
    } else if !groups.iter().any(|group| group.comparable) {
        reasons.push(
            "没有任何可比组：每个声明维度都取不到两个 variant。这是未测，不是 stable。".into(),
        );
        SensitivityStatus::Untested
    } else if !untested_dimensions.is_empty() {
        reasons.push(format!(
            "维度 {} 是 singleton（没有任何可比组），整张网格无法读全；存在没测的维度不能算 stable。",
            untested_dimensions.join(", ")
        ));
        SensitivityStatus::Undetermined
    } else if !flips.is_empty() {
        reasons.push(format!(
            "维度 {} 至少一个可比组内出现结论翻转；只依据测量方声明的结论标签判定。",
            flips.join(", ")
        ));
        SensitivityStatus::Sensitive
    } else if !missing_cells.is_empty() {
        reasons.push(
            "所有可比组都没有翻转，但协议声明过的 variant 在网格里有缺失 cell，缺 cell 不能当作一致。"
                .into(),
        );
        SensitivityStatus::Undetermined
    } else {
        reasons.push(
            "每个维度都有可比组、组内结论标签一致、声明的 variant 全部采到、必需控制齐全。".into(),
        );
        SensitivityStatus::Stable
    };
    let artifact_groups = groups
        .iter()
        .filter(|group| group.comparable)
        .map(|group| {
            let mut labels: Vec<String> = group
                .by_variant
                .values()
                .flatten()
                .filter_map(|observation| observation.conclusion.clone())
                .collect();
            labels.sort();
            labels.dedup();
            ComparisonGroup {
                dimension: group.dimension.to_string(),
                held: held_of(&group.key),
                variants: group
                    .by_variant
                    .keys()
                    .map(|variant| (*variant).to_string())
                    .collect(),
                labels,
                flipped: flips.iter().any(|flipped| flipped.as_str() == group.dimension),
            }
        })
        .collect();
    Ok(MethodSensitivity {
        request: request.clone(),
        schema: SCHEMA_METHOD_SENSITIVITY.into(),
        id: format!("{}.sensitivity", request.id),
        protocol: protocol.id.clone(),
        status,
        flips,
        reasons,
        groups: artifact_groups,
        untested_dimensions,
        missing_cells,
        control_gaps,
        spreads: spreads_for(&groups, protocol),
        caveat: "只比较测量方声明的结论标签；数值跨度只报告、不用于下结论，\
                 Atlas 也不从读数里生成阈值。本组件不执行方法网格：untested 与 \
                 undetermined 是缺证据的延迟状态，不是「方法无差异」的证明。"
            .into(),
        provenance: json!({
            "component": "envelope",
            "operation": "envelope.sensitivity",
            "protocol": protocol.id,
            "dimensions": protocol.dimensions,
            "required_controls": protocol.required_controls,
            "declared_tolerance": protocol.declared_tolerance,
            "observations": request.observations.len(),
        }),
    })
}
// MARKER
/// 按「除被变化维度外的其他声明维度」把观测归组。
///
/// 只在该维度取过值的观测才进组；其他维度没声明的观测按 `None` 归为同一档，
/// Atlas 不替观测补一个值进去。
fn groups_for<'a>(
    dimension: &'a str,
    declared: &BTreeSet<&'a str>,
    rows: &[(BTreeMap<&'a str, &'a str>, &'a MethodObservation)],
) -> Vec<Group<'a>> {
    let mut buckets: BTreeMap<GridKey, BTreeMap<&'a str, Vec<&'a MethodObservation>>> =
        BTreeMap::new();
    for (assignments, observation) in rows {
        let Some(value) = assignments.get(dimension).copied() else {
            continue;
        };
        let mut key: GridKey = Vec::new();
        for other in declared {
            if *other == dimension {
                continue;
            }
            key.push((
                (*other).to_string(),
                assignments.get(*other).map(|held| held.to_string()),
            ));
        }
        buckets
            .entry(key)
            .or_default()
            .entry(value)
            .or_default()
            .push(observation);
    }
    buckets
        .into_iter()
        .map(|(key, by_variant)| {
            let comparable = by_variant.len() >= 2;
            Group {
                dimension,
                key,
                by_variant,
                comparable,
            }
        })
        .collect()
}

/// 把归组键里实际声明出来的维度取值写成可展示的 held 列表。
fn held_of(key: &GridKey) -> Vec<DimensionVariant> {
    key.iter()
        .filter_map(|(dimension, value)| {
            value.as_ref().map(|value| DimensionVariant {
                dimension: dimension.clone(),
                value: value.clone(),
            })
        })
        .collect()
}

/// 协议声明过的 variant 在某个可比组里缺席，就是一个缺失 cell。
///
/// 维度没有声明 variant 清单时不报缺失：Atlas 不知道测量方想铺什么网格，
/// 也不替它假定一个完整笛卡尔积。
fn missing_cells_for(groups: &[Group<'_>], protocol: &MethodProtocol) -> Vec<MissingCell> {
    let mut out = Vec::new();
    for group in groups {
        let Some(declared) = protocol
            .dimensions
            .iter()
            .find(|dimension| dimension.name == group.dimension)
        else {
            continue;
        };
        for variant in &declared.variants {
            if !group.by_variant.contains_key(variant.as_str()) {
                out.push(MissingCell {
                    dimension: group.dimension.to_string(),
                    variant: variant.clone(),
                    held: held_of(&group.key),
                });
            }
        }
    }
    out
}

/// 组内数值跨度：只报告，不参与任何判定。
///
/// `beyond_declared_tolerance` 比较的是测量方自己声明的数，且观测在这张网格里
/// 不携带单位，所以这个布尔值只说明「相对你声明的容差有多大」，
/// 永远不决定 `sensitive` / `stable`。
fn spreads_for(groups: &[Group<'_>], protocol: &MethodProtocol) -> Vec<ValueSpread> {
    let mut out = Vec::new();
    for group in groups.iter().filter(|group| group.comparable) {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut counted = 0usize;
        for observation in group.by_variant.values().flatten() {
            let Some(value) = observation.value else {
                continue;
            };
            if !value.is_finite() {
                continue;
            }
            min = min.min(value);
            max = max.max(value);
            counted += 1;
        }
        if counted < 2 {
            continue;
        }
        let range = max - min;
        out.push(ValueSpread {
            dimension: group.dimension.to_string(),
            held: held_of(&group.key),
            min_value: min,
            max_value: max,
            range,
            beyond_declared_tolerance: protocol
                .declared_tolerance
                .as_ref()
                .map(|tolerance| range > tolerance.value),
        });
    }
    out
}
