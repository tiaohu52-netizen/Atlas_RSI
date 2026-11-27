use super::*;

pub(super) fn route_violations(route: &CouplingRoute) -> Vec<String> {
    let mut out = Vec::new();
    for (name, value) in [("model", &route.model), ("corpus", &route.corpus)] {
        if value.trim().is_empty() {
            out.push(format!(
                "{name} 为空：路由必须引用解里的同一标识，不能丢引用"
            ));
        }
    }
    if let Some(ceiling) = route.displacement_ceiling {
        if !(ceiling.is_finite() && ceiling > 0.0) {
            out.push(format!(
                "displacement_ceiling={ceiling} 不是有限正数：注入幅度上限必须 > 0"
            ));
        }
    }

    let layer_set: BTreeSet<usize> = route
        .primary
        .layers
        .iter()
        .map(|row| row.small_layer)
        .collect();
    check_plan(&route.primary, &layer_set, &mut out);
    for alternative in &route.alternatives {
        check_plan(alternative, &layer_set, &mut out);
        if alternative.id == route.primary.id {
            out.push(format!("替代路的 id `{}` 与主路重复", alternative.id));
        }
        // monotone 家族只遍历可解 tap，深度可能比主路（测量覆盖深度）浅；
        // 但绝不能声称比主路的测量覆盖更深。
        if alternative.big_depth_available > route.primary.big_depth_available {
            out.push(format!(
                "替代路 `{}` 的 big_depth_available={} 超过主路测量覆盖的 {}",
                alternative.id, alternative.big_depth_available, route.primary.big_depth_available
            ));
        }
    }

    if route.primary.family == RouteFamily::UnconstrainedGain {
        out.push(
            "主路的 family=unconstrained_gain：不设门的上界路只能作对照，不能成为可执行主路"
                .to_string(),
        );
    }
    for alternative in &route.alternatives {
        if alternative.family != RouteFamily::UnconstrainedGain
            && alternative.total_gain_linearized > route.primary.total_gain_linearized
            && !close(
                alternative.total_gain_linearized,
                route.primary.total_gain_linearized,
            )
        {
            out.push(format!(
                "替代路 `{}` 的 total_gain_linearized={} 高于主路 {}：主路必须是可行路里最优的",
                alternative.id,
                alternative.total_gain_linearized,
                route.primary.total_gain_linearized
            ));
        }
    }

    let unconstrained: Vec<&RoutePlan> = route
        .alternatives
        .iter()
        .filter(|plan| plan.family == RouteFamily::UnconstrainedGain)
        .collect();
    if unconstrained.len() > 1 {
        out.push(format!(
            "有 {} 条 unconstrained_gain 替代路：最多只能有一条上界对照",
            unconstrained.len()
        ));
    }
    if !unconstrained.is_empty()
        && (route.displacement_ceiling.is_none() || route.excluded_by_amplitude == 0)
    {
        out.push(
            "出现 unconstrained_gain 替代路，但没有幅度上限或没有被挡格点：上界路只在显式设门且确实挡掉格点时给出"
                .to_string(),
        );
    }

    let expected_kind = if route.primary.covered_layers > 0 {
        RouteCertificateKind::Feasible
    } else if route.excluded_by_amplitude > 0 {
        RouteCertificateKind::AmplitudeInfeasible
    } else {
        RouteCertificateKind::NoSolvedSite
    };
    if route.certificate.kind != expected_kind {
        out.push(format!(
            "certificate.kind={:?} 与主路 covered_layers={} / excluded_by_amplitude={} 推出的 {:?} 不一致",
            route.certificate.kind,
            route.primary.covered_layers,
            route.excluded_by_amplitude,
            expected_kind
        ));
    }

    match route.certificate.kind {
        RouteCertificateKind::Feasible => match route.certificate.witness {
            None => {
                out.push("certificate.witness 为 null：可行证书必须给出可复核的交换点".to_string())
            }
            Some((layer, tap)) => {
                let found = route
                    .primary
                    .exchanges
                    .iter()
                    .any(|exchange| exchange.small_layer == layer && exchange.big_tap == tap);
                if !found {
                    out.push(format!(
                        "certificate.witness=({layer},{tap}) 不在主路 exchanges 里"
                    ));
                }
            }
        },
        RouteCertificateKind::NoSolvedSite => {
            if route.excluded_by_amplitude != 0 {
                out.push(format!(
                    "certificate=no_solved_site 但 excluded_by_amplitude={}：没有 solved 格点就不可能挡掉格点",
                    route.excluded_by_amplitude
                ));
            }
            if route.certificate.witness.is_some() {
                out.push(
                    "certificate=no_solved_site 但 witness 非空：没有 solved 格点就没有见证"
                        .to_string(),
                );
            }
            for plan in std::iter::once(&route.primary).chain(route.alternatives.iter()) {
                if plan.covered_layers > 0 {
                    out.push(format!(
                        "certificate=no_solved_site 但路 `{}` 覆盖了 {} 层",
                        plan.id, plan.covered_layers
                    ));
                }
            }
        }
        RouteCertificateKind::AmplitudeInfeasible => {
            if route.excluded_by_amplitude == 0 {
                out.push(
                    "certificate=amplitude_infeasible 但 excluded_by_amplitude=0：必须说明挡掉了多少个 solved 格点"
                        .to_string(),
                );
            }
            for plan in std::iter::once(&route.primary).chain(route.alternatives.iter()) {
                if plan.family != RouteFamily::UnconstrainedGain && plan.covered_layers > 0 {
                    out.push(format!(
                        "certificate=amplitude_infeasible 但可执行路 `{}` 覆盖了 {} 层",
                        plan.id, plan.covered_layers
                    ));
                }
            }
            if route.displacement_ceiling.is_some()
                && !unconstrained.iter().any(|plan| plan.covered_layers > 0)
            {
                out.push(
                    "certificate=amplitude_infeasible 且设了幅度上限，但没有给出不设门的上界对照路"
                        .to_string(),
                );
            }
            match route.certificate.witness {
                None => out.push(
                    "certificate=amplitude_infeasible 但 witness 为 null：必须给出最接近可执行的格点"
                        .to_string(),
                ),
                Some((layer, tap)) => {
                    let found = route.primary.layers.iter().any(|row| {
                        row.small_layer == layer
                            && row
                                .best_rejected
                                .as_ref()
                                .map(|rejected| rejected.big_tap == tap)
                                .unwrap_or(false)
                    });
                    if !found {
                        out.push(format!(
                            "certificate.witness=({layer},{tap}) 不在主路的 best_rejected 里"
                        ));
                    }
                }
            }
        }
    }

    out
}

fn check_plan(plan: &RoutePlan, expected_layers: &BTreeSet<usize>, out: &mut Vec<String>) {
    let at = format!("route.{}", plan.id);
    if plan.id.trim().is_empty() {
        out.push("路 id 为空：主路与替代路都必须可定位".to_string());
    }
    if plan.small_layers_total != plan.layers.len() {
        out.push(format!(
            "{at}.small_layers_total={} 与 layers 行数 {} 不一致",
            plan.small_layers_total,
            plan.layers.len()
        ));
    }
    let actual_layers: BTreeSet<usize> = plan.layers.iter().map(|row| row.small_layer).collect();
    if &actual_layers != expected_layers {
        out.push(format!(
            "{at} 覆盖的层 {:?} 与测量层 {:?} 不一致：逐层行必须覆盖同一批生成层",
            actual_layers, expected_layers
        ));
    }
    for pair in plan.layers.windows(2) {
        if pair[0].small_layer >= pair[1].small_layer {
            out.push(format!(
                "{at}.layers 未按 small_layer 严格升序：{} 之后是 {}",
                pair[0].small_layer, pair[1].small_layer
            ));
            break;
        }
    }

    if plan.exchanges.len() != plan.covered_layers {
        out.push(format!(
            "{at}.covered_layers={} 与 exchanges 条数 {} 不一致",
            plan.covered_layers,
            plan.exchanges.len()
        ));
    }
    if plan.weight_update_layers.len() != plan.weight_layers {
        out.push(format!(
            "{at}.weight_layers={} 与 weight_update_layers 条数 {} 不一致",
            plan.weight_layers,
            plan.weight_update_layers.len()
        ));
    }
    let weight_rows: Vec<usize> = plan
        .layers
        .iter()
        .filter(|row| row.weight_update)
        .map(|row| row.small_layer)
        .collect();
    if weight_rows != plan.weight_update_layers {
        out.push(format!(
            "{at}.weight_update_layers={:?} 与 weight_update=true 的层 {:?} 不一致",
            plan.weight_update_layers, weight_rows
        ));
    }

    let mut exchange_keys = BTreeSet::new();
    for exchange in &plan.exchanges {
        if !exchange_keys.insert((exchange.small_layer, exchange.big_tap)) {
            out.push(format!(
                "{at}.exchanges 的格点 ({},{}) 重复：每层至多一个交换点",
                exchange.small_layer, exchange.big_tap
            ));
        }
        if !finite(exchange.gain)
            || !finite(exchange.capture)
            || !finite(exchange.displacement_ratio)
            || exchange.displacement_ratio < 0.0
        {
            out.push(format!(
                "{at} 的交换点 ({},{}) 读数非法：gain/capture 有限、位移比非负",
                exchange.small_layer, exchange.big_tap
            ));
        }
        if exchange.amplitude_risk != (exchange.displacement_ratio > 1.0) {
            out.push(format!(
                "{at} 的交换点 ({},{}) amplitude_risk={} 与 displacement_ratio={} 不一致",
                exchange.small_layer,
                exchange.big_tap,
                exchange.amplitude_risk,
                exchange.displacement_ratio
            ));
        }
        match plan.layers.iter().find(|row| {
            row.small_layer == exchange.small_layer && row.big_tap == Some(exchange.big_tap)
        }) {
            None => out.push(format!(
                "{at}.exchanges 的格点 ({},{}) 没有对应的 selected 行",
                exchange.small_layer, exchange.big_tap
            )),
            Some(row) => {
                if !close(row.gain, exchange.gain) || !close(row.capture, exchange.capture) {
                    out.push(format!(
                        "{at} 的格点 ({},{}) 行读数 (gain={}, capture={}) 与 exchange ({}, {}) 不一致",
                        exchange.small_layer,
                        exchange.big_tap,
                        row.gain,
                        row.capture,
                        exchange.gain,
                        exchange.capture
                    ));
                }
            }
        }
    }
    for pair in plan.exchanges.windows(2) {
        if pair[0].small_layer >= pair[1].small_layer {
            out.push(format!(
                "{at}.exchanges 未按 small_layer 严格升序：{} 之后是 {}",
                pair[0].small_layer, pair[1].small_layer
            ));
            break;
        }
    }
    let selected_keys: BTreeSet<(usize, usize)> = plan
        .layers
        .iter()
        .filter_map(|row| row.big_tap.map(|tap| (row.small_layer, tap)))
        .collect();
    if exchange_keys != selected_keys {
        out.push(format!(
            "{at} 的 selected 行与 exchanges 不是一一对应：selected={selected_keys:?} exchanges={exchange_keys:?}"
        ));
    }
    if plan.family == RouteFamily::Monotone {
        for pair in plan.exchanges.windows(2) {
            if pair[0].big_tap > pair[1].big_tap {
                out.push(format!(
                    "{at} 是 monotone 路但 tap 回退：({},{}) 之后读 ({},{})",
                    pair[0].small_layer, pair[0].big_tap, pair[1].small_layer, pair[1].big_tap
                ));
                break;
            }
        }
    }

    for row in &plan.layers {
        if !finite(row.gain)
            || !finite(row.capture)
            || !finite(row.null_z)
            || !finite(row.residual_share)
        {
            out.push(format!("{at}.layers[{}] 含非有限读数", row.small_layer));
        }
        if row.big_tap.is_some() {
            if row.weight_update {
                out.push(format!(
                    "{at}.layers[{}] 有交换点却标了 weight_update=true",
                    row.small_layer
                ));
            }
            let expected_residual = (1.0 - row.capture).clamp(0.0, 1.0);
            if !close(row.residual_share, expected_residual) {
                out.push(format!(
                    "{at}.layers[{}].residual_share={} 应为 1−capture={}",
                    row.small_layer, row.residual_share, expected_residual
                ));
            }
        } else {
            if !row.weight_update {
                out.push(format!(
                    "{at}.layers[{}] 没有交换点却没标 weight_update=true",
                    row.small_layer
                ));
            }
            if !close(row.gain, 0.0)
                || !close(row.capture, 0.0)
                || !close(row.null_z, 0.0)
                || !close(row.residual_share, 1.0)
            {
                out.push(format!(
                    "{at}.layers[{}] 是 weight-only 行，gain/capture/null_z/residual_share 必须为 0/0/0/1",
                    row.small_layer
                ));
            }
        }
        if let Some(rejected) = &row.best_rejected {
            if !finite(rejected.gain)
                || !finite(rejected.effective_gain)
                || !finite(rejected.null_z)
                || !finite(rejected.displacement_ratio)
            {
                out.push(format!(
                    "{at}.layers[{}].best_rejected 含非有限读数",
                    row.small_layer
                ));
            }
        }
    }

    let total: f64 = plan.exchanges.iter().map(|exchange| exchange.gain).sum();
    if !close(plan.total_gain_linearized, total) {
        out.push(format!(
            "{at}.total_gain_linearized={} 与 exchanges 求和 {total} 不一致",
            plan.total_gain_linearized
        ));
    }
    let max_displacement = plan
        .exchanges
        .iter()
        .map(|exchange| exchange.displacement_ratio)
        .fold(0.0_f64, f64::max);
    if !close(plan.max_displacement_ratio, max_displacement) {
        out.push(format!(
            "{at}.max_displacement_ratio={} 与 exchanges 最大值 {max_displacement} 不一致",
            plan.max_displacement_ratio
        ));
    }
    if plan.amplitude_risk != (max_displacement > 1.0) {
        out.push(format!(
            "{at}.amplitude_risk={} 与 max_displacement_ratio={} 不一致",
            plan.amplitude_risk, plan.max_displacement_ratio
        ));
    }
    let depth_used = plan
        .exchanges
        .iter()
        .map(|exchange| exchange.big_tap + 1)
        .max()
        .unwrap_or(0);
    if plan.big_depth_used != depth_used {
        out.push(format!(
            "{at}.big_depth_used={} 与最大 tap+1={depth_used} 不一致",
            plan.big_depth_used
        ));
    }
    if plan.big_depth_used > plan.big_depth_available {
        out.push(format!(
            "{at}.big_depth_used={} 超过测量覆盖的 big_depth_available={}",
            plan.big_depth_used, plan.big_depth_available
        ));
    }
    let expected_frac = if plan.big_depth_available == 0 {
        0.0
    } else {
        plan.big_depth_used as f64 / plan.big_depth_available as f64
    };
    if !close(plan.big_prefix_frac, expected_frac) {
        out.push(format!(
            "{at}.big_prefix_frac={} 与 used/available={} 不一致",
            plan.big_prefix_frac, expected_frac
        ));
    }
    let mean_residual = if plan.exchanges.is_empty() {
        0.0
    } else {
        plan.exchanges
            .iter()
            .map(|exchange| 1.0 - exchange.capture)
            .sum::<f64>()
            / plan.exchanges.len() as f64
    };
    if !close(plan.residual_share_mean, mean_residual) {
        out.push(format!(
            "{at}.residual_share_mean={} 与 exchanges 的 1−capture 均值 {mean_residual} 不一致",
            plan.residual_share_mean
        ));
    }

    check_segments(plan, &at, out);
}

fn check_segments(plan: &RoutePlan, at: &str, out: &mut Vec<String>) {
    let mut by_id: BTreeMap<&str, &atlas_prescribe::coupling::RouteSegment> = BTreeMap::new();
    for segment in &plan.segments {
        if by_id.insert(segment.id.as_str(), segment).is_some() {
            out.push(format!("{at}.segments 的 id `{}` 重复", segment.id));
        }
    }
    if plan.big_depth_used > 0 {
        for (id, tower, from, to) in [
            ("big_prefix", "big", 0, plan.big_depth_used),
            ("small_all", "small", 0, plan.small_layers_total),
        ] {
            match by_id.get(id) {
                None => out.push(format!(
                    "{at}.segments 缺 `{id}` 段：有交换点时必须描述谁在算"
                )),
                Some(segment) => {
                    if segment.tower != tower || segment.from != from || segment.to != to {
                        out.push(format!(
                            "{at}.segments `{id}` 的 (tower={}, [{},{})) 应为 ({tower}, [{from},{to}))",
                            segment.tower, segment.from, segment.to
                        ));
                    }
                }
            }
        }
        let (first, last) = match (plan.exchanges.first(), plan.exchanges.last()) {
            (Some(first), Some(last)) => (first.small_layer, last.small_layer + 1),
            _ => (0, 0),
        };
        match by_id.get("bridge") {
            None => out.push(format!("{at}.segments 缺 `bridge` 段")),
            Some(segment) => {
                if segment.tower != "bridge" || segment.from != first || segment.to != last {
                    out.push(format!(
                        "{at}.segments `bridge` 的 (tower={}, [{},{})) 应为 (bridge, [{first},{last}))",
                        segment.tower, segment.from, segment.to
                    ));
                }
            }
        }
    } else {
        for id in ["big_prefix", "small_all", "bridge"] {
            if by_id.contains_key(id) {
                out.push(format!(
                    "{at}.segments 有 `{id}` 段但没有交换点：大塔前缀没有被使用"
                ));
            }
        }
    }
    if let (Some(first), Some(last)) = (
        plan.weight_update_layers.first(),
        plan.weight_update_layers.last(),
    ) {
        match by_id.get("small_weights") {
            None => out.push(format!(
                "{at}.segments 缺 `small_weights` 段：有只能改权重的层"
            )),
            Some(segment) => {
                if segment.tower != "small_weights"
                    || segment.from != *first
                    || segment.to != *last + 1
                {
                    out.push(format!(
                        "{at}.segments `small_weights` 的 (tower={}, [{},{})) 应为 (small_weights, [{first},{}))",
                        segment.tower,
                        segment.from,
                        segment.to,
                        *last + 1
                    ));
                }
            }
        }
    } else if by_id.contains_key("small_weights") {
        out.push(format!(
            "{at}.segments 有 `small_weights` 段但没有 weight-only 层"
        ));
    }
}

// ---------------------------------------------------------------------------
// maps：算子长度必须等于导出时声明的 dim_b×dim_g
// ---------------------------------------------------------------------------

