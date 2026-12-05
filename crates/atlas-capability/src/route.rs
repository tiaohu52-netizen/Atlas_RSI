//! `capability.route`：按声明给出候选路由，顺序只按声明事实，不解读成质量结论。

use std::collections::BTreeMap;

use crate::{
    blocked_declarations_scoped, surface_index, CapabilityGap, CapabilityRequest, CapabilityRoute,
    RouteItem, SCHEMA_ROUTE,
};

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

/// 一条候选路由的可用性判定（与 negotiate 同一口径，不另起一套规则）。
pub fn route(request: &CapabilityRequest) -> CapabilityRoute {
    let index = surface_index(&request.surfaces);
    let mut routes: Vec<RouteItem> = Vec::new();
    let mut no_route: Vec<String> = Vec::new();

    for target in &request.targets {
        let mut matched_any = false;
        let mut candidates: Vec<RouteItem> = Vec::new();
        for provider in &request.providers {
            for capability in &provider
                .capabilities
                .iter()
                .filter(|item| item.quantity == target.quantity)
                .collect::<Vec<_>>()
            {
                matched_any = true;
                let mut gaps: Vec<CapabilityGap> = Vec::new();
                if provider.available == Some(false) {
                    gaps.push(gap(
                        "blocked_declaration",
                        format!("provider:{}.available=false", provider.id),
                        format!("provider `{}` 自报不可用", provider.id),
                        "让该 provider 可用，或声明别的 provider",
                    ));
                }
                if capability
                    .status
                    .as_deref()
                    .map(|status| status != "ready" && status != "ok")
                    .unwrap_or(true)
                {
                    gaps.push(gap(
                        "blocked_declaration",
                        format!(
                            "provider:{}.capabilities[{}].status",
                            provider.id, capability.quantity
                        ),
                        "该能力没有声明可用状态；未声明 ≠ 可用".to_string(),
                        "补 `status: ready`（或 ok）",
                    ));
                }
                // 适配器 manifest 的 `execution` 自述：进不去执行路径 ⇒ 具名阻塞。
                if let Some(gate) = crate::execution_gap(provider, target) {
                    gaps.push(gate);
                }
                let scoped: Vec<String> = target.required_surfaces.clone();
                for (path, detail) in provider
                    .declaration
                    .as_ref()
                    .map(|document| blocked_declarations_scoped(document, &provider.id, &scoped))
                    .unwrap_or_default()
                {
                    gaps.push(gap(
                        "blocked_declaration",
                        format!("declaration:{path}"),
                        format!("{detail}；该声明被阻塞，不能作为该量的路径"),
                        "补上真正可执行的后端路径",
                    ));
                }
                let mut required: Vec<String> = target.required_surfaces.clone();
                for surface in &capability.surfaces {
                    if !required.iter().any(|item| item == surface) {
                        required.push(surface.clone());
                    }
                }
                for surface in &required {
                    let usable = index
                        .get(surface)
                        .map(|entries| entries.iter().any(|entry| entry.usable()))
                        .unwrap_or(false);
                    if !usable {
                        gaps.push(gap(
                            "missing_surface",
                            format!("surface:{surface}(ready)"),
                            format!("路由 `{}` → `{}` 需要可用的 `{surface}`", provider.id, capability.quantity),
                            format!("提供 `{surface}` 的可用声明"),
                        ));
                    }
                }
                let mut cost: BTreeMap<String, f64> = capability.cost.clone();
                for dimension in request.budget.keys() {
                    if !cost.contains_key(dimension) {
                        gaps.push(gap(
                            "cost_unknown",
                            format!("cost:{}.{}", provider.id, dimension),
                            format!("预算维度 `{dimension}` 在该能力上没有成本声明；不猜"),
                            "在能力声明里补 cost",
                        ));
                    }
                }
                for surface in &required {
                    if let Some(entries) = index.get(surface) {
                        for entry in entries {
                            for (dimension, value) in &entry.cost {
                                *cost.entry(dimension.clone()).or_insert(0.0) += *value;
                            }
                        }
                    }
                }
                let blocking = gaps
                    .iter()
                    .filter(|item| item.kind != "cost_unknown")
                    .count();
                let status = if blocking == 0 {
                    "answerable"
                } else if gaps.iter().any(|item| item.kind == "missing_surface")
                    && !gaps.iter().any(|item| item.kind == "blocked_declaration")
                {
                    "needs_backend"
                } else {
                    "partial"
                };
                candidates.push(RouteItem {
                    quantity: target.quantity.clone(),
                    provider: provider.id.clone(),
                    capability: capability.quantity.clone(),
                    required_surfaces: required,
                    gaps,
                    cost,
                    status: status.into(),
                });
            }
        }
        if !matched_any {
            no_route.push(target.quantity.clone());
            candidates.push(RouteItem {
                quantity: target.quantity.clone(),
                provider: "（无）".into(),
                capability: "（无）".into(),
                required_surfaces: target.required_surfaces.clone(),
                gaps: vec![gap(
                    "no_producer",
                    format!("producer:{}", target.quantity),
                    format!("没有 provider 声明 `{}`；点名缺生产者", target.quantity),
                    format!("声明一个能产出 `{}` 的 provider", target.quantity),
                )],
                cost: BTreeMap::new(),
                status: "needs_backend".into(),
            });
        }
        // 确定性排序：阻塞少 → provider id → 能力名。顺序不是质量结论。
        candidates.sort_by(|a, b| {
            let blocking_of = |item: &RouteItem| {
                item.gaps
                    .iter()
                    .filter(|entry| entry.kind != "cost_unknown")
                    .count()
            };
            blocking_of(a)
                .cmp(&blocking_of(b))
                .then_with(|| a.provider.cmp(&b.provider))
                .then_with(|| a.capability.cmp(&b.capability))
        });
        routes.extend(candidates);
    }

    CapabilityRoute {
        schema: SCHEMA_ROUTE.into(),
        id: request.id.clone(),
        routes,
        no_route,
        ordering: "候选按「具名缺口少 → provider id → 能力名」排序；缺口数是声明计数的比较，不是质量或可信度结论".into(),
    }
}
