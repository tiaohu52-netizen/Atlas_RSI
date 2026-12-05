//! `capability.negotiate` / `capability.explain` 的实现体：判定只读声明，不读名字。

use std::collections::BTreeSet;

use serde_json::Value;

use crate::{
    Alternative, AlternativeStatus, CapabilityContract, CapabilityExplanation, CapabilityGap,
    CapabilityRequest, ExplanationItem, ProviderCapability, ProviderDecl, AccessSurface,
    SCHEMA_CONTRACT, SCHEMA_EXPLANATION, TargetVerdict,
};

/// 可声明「不构成阻塞」的状态值：Atlas 协议里 `ready` / `ok` 表示可用。
const USABLE_STATUS: [&str; 2] = ["ready", "ok"];

/// 递归走一份声明 JSON，把**任何**布尔 `false` 与任何非 `ready` 的 `status` 字段
/// 收成具名阻塞项（带路径）。这就是「GGUF 的 `execution=not_ready` 必须如实传播」
/// 的实现方式：不看格式名、不看 adapter 名，只看声明里写了什么。
pub fn blocked_declarations(value: &Value, prefix: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    walk(value, prefix, &mut out);
    out.sort();
    out.dedup();
    out
}

/// 带**作用域**的声明走查：只保留路径里出现某个 `scope` 名称的阻塞项。
///
/// 为什么需要作用域：一份工件声明可以同时写 `parameter_surface = true` 与
/// `execution = not_ready`。「参数面可读」和「前向可执行」是两个不同的访问面，
/// 把整份文档的阻塞项套到所有目标量上会把可读的参数面也误报成不可用；
/// 完全不套又会把 `execution=not_ready` 藏起来。作用域按**调用方声明的面名**
/// 与路径段匹配，面名本身是数据，不含任何模型格式名。
pub fn blocked_declarations_scoped(
    value: &Value,
    prefix: &str,
    scope: &[String],
) -> Vec<(String, String)> {
    let all = blocked_declarations(value, prefix);
    if scope.is_empty() {
        return all;
    }
    all.into_iter()
        .filter(|(path, _)| {
            path.split(['.', '[', ']'])
                .any(|segment| scope.iter().any(|name| name == segment))
        })
        .collect()
}

fn walk(value: &Value, path: &str, out: &mut Vec<(String, String)>) {
    match value {
        Value::Object(map) => {
            for (key, inner) in map {
                let here = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                match inner {
                    Value::Bool(false) => out.push((
                        here.clone(),
                        format!("{here}=false（声明为不提供）"),
                    )),
                    Value::String(text) => {
                        if key == "status" && !USABLE_STATUS.contains(&text.as_str()) {
                            out.push((here.clone(), format!("{here}={text}")));
                        }
                    }
                    other => walk(other, &here, out),
                }
            }
        }
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                walk(item, &format!("{path}[{index}]"), out);
            }
        }
        _ => {}
    }
}

/// 面名 → 该面的所有声明（同一面可以被多个 provider 声明）。
pub fn surface_index(surfaces: &[AccessSurface]) -> std::collections::BTreeMap<String, Vec<&AccessSurface>> {
    let mut index: std::collections::BTreeMap<String, Vec<&AccessSurface>> = std::collections::BTreeMap::new();
    for surface in surfaces {
        index.entry(surface.surface.clone()).or_default().push(surface);
    }
    index
}

/// provider 里覆盖该量的能力声明。
fn producers_for<'a>(providers: &'a [ProviderDecl], quantity: &str) -> Vec<(&'a ProviderDecl, &'a ProviderCapability)> {
    let mut out = Vec::new();
    for provider in providers {
        for capability in &provider.capabilities {
            if capability.quantity == quantity {
                out.push((provider, capability));
            }
        }
    }
    out
}

fn gap(
    kind: impl Into<String>,
    edge: impl Into<String>,
    detail: impl Into<String>,
    unlock: impl Into<String>,
) -> CapabilityGap {
    CapabilityGap {
        kind: kind.into(),
        edge: edge.into(),
        detail: detail.into(),
        unlock: unlock.into(),
    }
}

/// 一个访问面集合是否满足需求；返回（满足的、缺的）。
fn cover(
    required: &[String],
    index: &std::collections::BTreeMap<String, Vec<&AccessSurface>>,
) -> (Vec<String>, Vec<String>) {
    let mut satisfied = Vec::new();
    let mut missing = Vec::new();
    for surface in required {
        let usable = index
            .get(surface)
            .map(|entries| entries.iter().any(|entry| entry.usable()))
            .unwrap_or(false);
        if usable {
            satisfied.push(surface.clone());
        } else {
            missing.push(surface.clone());
        }
    }
    (satisfied, missing)
}

/// 一条替代路径的评估：只看它声明的面是否 ready。
fn assess_alternative(
    alternative: &Alternative,
    index: &std::collections::BTreeMap<String, Vec<&AccessSurface>>,
) -> AlternativeStatus {
    let (satisfied, missing) = cover(&alternative.required_surfaces, index);
    let status = if alternative.required_surfaces.is_empty() {
        "undetermined"
    } else if missing.is_empty() {
        "answerable"
    } else if satisfied.is_empty() {
        "needs_backend"
    } else {
        "partial"
    };
    let mut gaps: Vec<CapabilityGap> = missing
        .into_iter()
        .map(|surface| {
            let declared = index
                .get(&surface)
                .map(|entries| {
                    entries
                        .iter()
                        .map(|entry| format!("{}={}", entry.surface, entry.status))
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .filter(|text| !text.is_empty())
                .unwrap_or_else(|| "未声明".into());
            gap(
                "missing_surface",
                format!("surface:{surface}(ready)"),
                format!("替代路径 `{}` 需要访问面 `{surface}`，声明状态：{declared}", alternative.via),
                format!("提供可用的 `{surface}` 访问面"),
            )
        })
        .collect();
    if alternative.required_surfaces.is_empty() {
        gaps.push(gap(
            "undeclared_requirement",
            format!("alternative:{}", alternative.via),
            "替代路径没有声明它需要的访问面；无法判定它能否成立".to_string(),
            "声明该替代路径需要哪些访问面",
        ));
    }
    AlternativeStatus {
        via: alternative.via.clone(),
        status: status.into(),
        gaps,
        cost: alternative.cost.clone(),
        note: "替代路径由调用方声明；本组件不代为发明替代方案".into(),
    }
}

/// 协商一个目标量。
pub fn negotiate_target(
    request: &CapabilityRequest,
    target: &crate::TargetQuantity,
    index: &std::collections::BTreeMap<String, Vec<&AccessSurface>>,
) -> TargetVerdict {
    let mut gaps: Vec<CapabilityGap> = Vec::new();
    let required_evidence = target
        .acceptable_evidence
        .first()
        .cloned()
        .or_else(|| request.required_evidence.clone())
        .unwrap_or_default();
    let acceptable: Vec<String> = if target.acceptable_evidence.is_empty() {
        request
            .required_evidence
            .clone()
            .map(|value| vec![value])
            .unwrap_or_default()
    } else {
        target.acceptable_evidence.clone()
    };

    // 1. 可识别性优先：声明不可识别 ⇒ undetermined，有后端也不变。
    if let Some(declared) = &target.identifiability {
        if declared == "unidentifiable" {
            gaps.push(gap(
                "unidentifiable",
                format!("identifiability:{}", target.quantity),
                "调用方声明该量数学上不可识别".to_string(),
                "补出可识别条件（额外约束/对照/参照），否则保持 undetermined",
            ));
            return TargetVerdict {
                quantity: target.quantity.clone(),
                object: target.object.clone(),
                status: "undetermined".into(),
                required_surfaces: target.required_surfaces.clone(),
                satisfied_surfaces: Vec::new(),
                available_measurements: Vec::new(),
                evidence_ceiling: "none".into(),
                required_evidence,
                gaps,
                cost: std::collections::BTreeMap::new(),
                alternatives: target
                    .alternatives
                    .iter()
                    .map(|item| assess_alternative(item, index))
                    .collect(),
                explanation: "量本身被声明为不可识别；这不是实现便利，也不是缺后端".into(),
            };
        }
    }

    let producers = producers_for(&request.providers, &target.quantity);
    let mut usable_producers = 0usize;
    let mut available_measurements: Vec<String> = Vec::new();
    let mut blocked: Vec<(String, String)> = Vec::new();
    let mut ceilings: BTreeSet<String> = BTreeSet::new();
    let mut cost: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
    let mut cost_unknown = false;

    let (satisfied, missing) = cover(&target.required_surfaces, index);

    for (provider, capability) in &producers {
        // provider 整份声明：只取与本目标量所需面同名的路径（作用域见上）。
        let provider_blocked = provider
            .declaration
            .as_ref()
            .map(|document| {
                blocked_declarations_scoped(document, &provider.id, &target.required_surfaces)
            })
            .unwrap_or_default();
        // 声明文档自带的阻塞字段（能力级）一律相关，因为它就挂在这个量上。
        let capability_blocked = blocked_declarations(
            &Value::Object(capability.meta.clone()),
            &format!("{}.capabilities[{}]", provider.id, capability.quantity),
        );
        let surface_blocked: Vec<(String, String)> = target
            .required_surfaces
            .iter()
            .flat_map(|surface| {
                index
                    .get(surface)
                    .into_iter()
                    .flatten()
                    .filter(|entry| !entry.usable())
                    .flat_map(|entry| {
                        entry
                            .declared
                            .as_ref()
                            .map(|document| blocked_declarations(document, &entry.surface))
                            .unwrap_or_default()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let all_blocked = {
            let mut merged = provider_blocked.clone();
            merged.extend(capability_blocked.clone());
            merged.extend(surface_blocked.clone());
            merged.sort();
            merged.dedup();
            merged
        };
        let provider_unavailable = provider.available == Some(false);
        let capability_unusable = capability
            .status
            .as_deref()
            .map(|status| !USABLE_STATUS.contains(&status))
            .unwrap_or(true); // 未声明状态 = 未知，不当成可用

        if provider_unavailable {
            gaps.push(gap(
                "blocked_declaration",
                format!("provider:{}.available=false", provider.id),
                format!("provider `{}` 自报不可用", provider.id),
                "让该 provider 可用，或声明别的 provider",
            ));
            continue;
        }
        // 适配器 manifest 的 `execution` 自述：进不去执行路径 ⇒ 具名拒绝该 provider。
        if let Some(gate) = crate::execution_gap(provider, target) {
            gaps.push(gate);
            continue;
        }
        if capability_unusable && all_blocked.is_empty() {
            gaps.push(gap(
                "blocked_declaration",
                format!("provider:{}.capabilities[{}].status", provider.id, capability.quantity),
                "该能力声明没有给状态；未声明 ≠ 可用".to_string(),
                "在该能力声明里补 `status: ready`（或 ok）",
            ));
        }
        blocked.extend(all_blocked.clone());
        let usable_capability = !capability_unusable && all_blocked.is_empty();
        if usable_capability {
            usable_producers += 1;
        }

        available_measurements.push(format!(
            "{}:{}（状态 {}，证据 {:?}）",
            provider.id,
            capability.quantity,
            capability.status.as_deref().unwrap_or("undeclared"),
            capability.evidence_grades,
        ));
        if usable_capability {
            for grade in &capability.evidence_grades {
                ceilings.insert(grade.clone());
            }
        }
        for surface in &capability.surfaces {
            if let Some(entries) = index.get(surface) {
                for entry in entries {
                    if entry.usable() {
                        for grade in &entry.evidence_grades {
                            ceilings.insert(grade.clone());
                        }
                    }
                }
            }
        }
        if request.budget.is_empty() && capability.cost.is_empty() {
            // 没有预算维度时不虚构成本。
        }
        for (dimension, _) in &request.budget {
            match capability.cost.get(dimension) {
                Some(value) => *cost.entry(dimension.clone()).or_insert(0.0) += *value,
                None => cost_unknown = true,
            }
        }
    }

    // 2. 缺访问面点名。
    for surface in &missing {
        let declared = index
            .get(surface)
            .map(|entries| {
                if entries.is_empty() {
                    "完全没有声明".to_string()
                } else {
                    entries
                        .iter()
                        .map(|entry| format!("{}（状态 {}，来源 {:?}）", entry.surface, entry.status, entry.origin))
                        .collect::<Vec<_>>()
                        .join("、")
                }
            })
            .unwrap_or_else(|| "完全没有声明".into());
        gaps.push(gap(
            "missing_surface",
            format!("surface:{surface}(ready)"),
            format!(
                "目标量 `{}` 需要可用的访问面 `{surface}`；当前声明：{declared}",
                target.quantity
            ),
            format!("提供 `{surface}` 访问面的可用 adapter/backend 声明"),
        ));
    }
    // 3. 阻塞声明点名（参数面可读 ≠ 前向证据）。
    for (path, detail) in &blocked {
        gaps.push(gap(
            "blocked_declaration",
            format!("declaration:{path}"),
            format!("声明字段阻塞该量：{detail}；被阻塞的声明不构成证据"),
            "补上真正可执行的后端路径（不是把声明字段改成 ready）",
        ));
    }
    // 4. 没有任何生产者声明该量。
    if producers.is_empty() {
        gaps.push(gap(
            "no_producer",
            format!("producer:{}", target.quantity),
            format!(
                "没有 adapter/backend 声明能量出 `{}`；点名缺的是生产者，不是笼统不支持",
                target.quantity
            ),
            format!(
                "声明一个能产出 `{}` 的 provider（含访问面与证据等级），或改用已声明的替代路径",
                target.quantity
            ),
        ));
    }
    let needs_access = target
        .requires_model_access
        .unwrap_or_else(|| !target.required_surfaces.is_empty());
    let declared_requirement =
        !target.required_surfaces.is_empty() || target.requires_model_access.is_some();
    if !declared_requirement {
        gaps.push(gap(
            "undeclared_requirement",
            format!("target:{}", target.quantity),
            "目标量既没有声明需要的访问面，也没有声明是否触达模型；无法判断「缺什么」，也不能声称可答".to_string(),
            "声明 targets[].required_surfaces，或明确 requires_model_access=false",
        ));
    }
    if cost_unknown && !request.budget.is_empty() {
        gaps.push(gap(
            "cost_unknown",
            format!("cost:{}", target.quantity),
            format!(
                "预算声明了维度 {:?}，但没有可用能力给出成本；不猜、不补 0",
                request.budget.keys().collect::<Vec<_>>()
            ),
            "在 provider 能力声明里补 cost",
        ));
    }

    // 5. 证据等级：只在没有任何阻塞、且至少一个可用生产者时才算够。
    let ceiling = if ceilings.is_empty() {
        "none".to_string()
    } else {
        ceilings.iter().cloned().collect::<Vec<_>>().join(",")
    };
    let grade_ok = acceptable.is_empty()
        || ceilings
            .iter()
            .any(|grade| acceptable.iter().any(|want| want == grade));
    if !grade_ok && !acceptable.is_empty() && !ceilings.is_empty() {
        gaps.push(gap(
            "evidence_below_requirement",
            format!("evidence:{}（要求 {:?}）", target.quantity, acceptable),
            format!("可用品只到证据等级 {ceiling}；读参数面不等于读到前向证据"),
            "提供能达到该证据等级的测量声明，或降低要求并写明适用域",
        ));
    }

    // 状态判定：阻塞声明与缺面都不许升级成可答。
    let blocked_by_declaration = !blocked.is_empty();
    let status = if !declared_requirement {
        "undetermined"
    } else if producers.is_empty() {
        if needs_access {
            "needs_backend"
        } else {
            "undetermined"
        }
    } else if !missing.is_empty() && satisfied.is_empty() {
        "needs_backend"
    } else if blocked_by_declaration && satisfied.is_empty() {
        "needs_backend"
    } else if !missing.is_empty() || blocked_by_declaration {
        "partial"
    } else if usable_producers == 0 {
        "needs_backend"
    } else if !grade_ok {
        "partial"
    } else {
        "answerable"
    };

    let explanation = match status {
        "answerable" => format!(
            "`{}` 所需的访问面都可用，且声明的证据等级覆盖要求",
            target.quantity
        ),
        "partial" => format!(
            "`{}` 只部分可答：满足 {:?}，缺 {:?}",
            target.quantity, satisfied, missing
        ),
        "needs_backend" => format!(
            "`{}` 当前不可执行：缺可用访问面或被声明状态阻塞；问题定义保留",
            target.quantity
        ),
        _ => format!("`{}` 无法判定：缺声明或缺可识别条件；不猜测", target.quantity),
    };

    TargetVerdict {
        quantity: target.quantity.clone(),
        object: target.object.clone(),
        status: status.into(),
        required_surfaces: target.required_surfaces.clone(),
        satisfied_surfaces: satisfied,
        available_measurements,
        evidence_ceiling: ceiling,
        required_evidence,
        gaps,
        cost,
        alternatives: target
            .alternatives
            .iter()
            .map(|item| assess_alternative(item, index))
            .collect(),
        explanation,
    }
}

/// `capability.negotiate` 的实现体。
pub fn negotiate(request: &CapabilityRequest) -> CapabilityContract {
    let index = surface_index(&request.surfaces);
    let targets: Vec<TargetVerdict> = request
        .targets
        .iter()
        .map(|target| negotiate_target(request, target, &index))
        .collect();
    let status = overall(&targets, request.targets.is_empty());
    CapabilityContract {
        schema: SCHEMA_CONTRACT.into(),
        id: request.id.clone(),
        question: request.question.clone(),
        status,
        targets,
        applicability: request.applicability.clone(),
        non_authorities: "本契约不执行模型、不选择模型、不授予访问权；ready 只表示按声明可答，不表示已观测".into(),
        declared_surfaces: request
            .surfaces
            .iter()
            .map(|entry| format!("{}={}", entry.surface, entry.status))
            .collect(),
        declared_providers: request
            .providers
            .iter()
            .map(|entry| {
                format!(
                    "{}(available {:?}，能力 {} 条)",
                    entry.id,
                    entry.available,
                    entry.capabilities.len()
                )
            })
            .collect(),
        meta: request.meta.clone(),
    }
}

fn overall(targets: &[TargetVerdict], empty: bool) -> String {
    if empty || targets.is_empty() {
        return "undetermined".into();
    }
    let mut has_answerable = false;
    let mut all_answerable = true;
    let mut any_needs_backend = false;
    let mut all_undetermined = true;
    for target in targets {
        match target.status.as_str() {
            "answerable" => has_answerable = true,
            "needs_backend" => any_needs_backend = true,
            "partial" => {}
            _ => {}
        }
        if target.status != "answerable" {
            all_answerable = false;
        }
        if target.status != "undetermined" {
            all_undetermined = false;
        }
    }
    if all_answerable {
        "answerable".into()
    } else if all_undetermined {
        "undetermined".into()
    } else if !has_answerable && any_needs_backend {
        "needs_backend".into()
    } else {
        "partial".into()
    }
}

/// `capability.explain`：把契约里的缺口逐条摊开；不新增判定、不改状态。
pub fn explain(contract: &CapabilityContract) -> CapabilityExplanation {
    let mut items: Vec<ExplanationItem> = Vec::new();
    let mut missing_surfaces: BTreeSet<String> = BTreeSet::new();
    let mut blocked: BTreeSet<String> = BTreeSet::new();
    for target in &contract.targets {
        for gap in &target.gaps {
            if gap.kind == "missing_surface" {
                missing_surfaces.insert(gap.edge.clone());
            }
            if gap.kind == "blocked_declaration" {
                blocked.insert(gap.edge.clone());
            }
        }
        items.push(ExplanationItem {
            quantity: target.quantity.clone(),
            status: target.status.clone(),
            why: if target.gaps.is_empty() {
                target.explanation.clone()
            } else {
                format!(
                    "{}；缺的边：{}",
                    target.explanation,
                    target
                        .gaps
                        .iter()
                        .map(|gap| format!("[{}] {}", gap.kind, gap.edge))
                        .collect::<Vec<_>>()
                        .join("，")
                )
            },
            unlock: target
                .gaps
                .iter()
                .map(|gap| gap.unlock.clone())
                .collect::<Vec<_>>()
                .join("；"),
        });
    }
    CapabilityExplanation {
        schema: SCHEMA_EXPLANATION.into(),
        contract: contract.id.clone(),
        status: contract.status.clone(),
        items,
        missing_surfaces: missing_surfaces.into_iter().collect(),
        blocked_declarations: blocked.into_iter().collect(),
        note: "解释只重述协商结论与具名缺口；不改变任何状态，也不引入新的判定".into(),
    }
}

#[cfg(test)]
mod tests;
