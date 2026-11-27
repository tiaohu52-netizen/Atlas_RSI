use super::*;

pub(super) fn solution_violations(solution: &CouplingSolution) -> Vec<String> {
    let mut out = Vec::new();
    for (name, value) in [
        ("model", &solution.model),
        ("corpus", &solution.corpus),
        ("skeleton", &solution.skeleton),
    ] {
        if value.trim().is_empty() {
            out.push(format!(
                "{name} 为空：解必须引用 problem 里的同一标识，不能丢引用"
            ));
        }
    }

    let assumptions = &solution.assumptions;
    if assumptions.basis.trim().is_empty() {
        out.push("assumptions.basis 为空：没有口径就无法解释 capture / gain".to_string());
    }
    if assumptions.n_objectives == 0 {
        out.push("assumptions.n_objectives=0：至少有一个参与求解的目标".to_string());
    }
    if !(assumptions.lambda_rel.is_finite() && assumptions.lambda_rel > 0.0) {
        out.push(format!(
            "assumptions.lambda_rel={} 不是有限正数：岭参数必须 > 0",
            assumptions.lambda_rel
        ));
    }
    if assumptions.rank_budget == 0 {
        out.push("assumptions.rank_budget=0：秩预算必须 ≥ 1".to_string());
    }
    if !(assumptions.gain_rule.is_finite()
        && assumptions.gain_rule > 0.0
        && assumptions.gain_rule <= 1.0)
    {
        out.push(format!(
            "assumptions.gain_rule={} 不在 (0,1]：required_rank 的份额必须可定义",
            assumptions.gain_rule
        ));
    }
    if assumptions.null_permutations == 0 {
        out.push("assumptions.null_permutations=0：置换零分布不能为空".to_string());
    }

    let mut keys = BTreeSet::new();
    let mut n_identifiable = 0usize;
    let mut n_solved = 0usize;
    let mut max_gain = f64::NEG_INFINITY;
    for (index, site) in solution.sites.iter().enumerate() {
        let at = format!("sites[{index}]");
        if !keys.insert((site.small_layer, site.big_tap, site.block.clone())) {
            out.push(format!(
                "{at} 的 (small_layer={}, big_tap={}, block={:?}) 重复：逐格点解必须一一对应",
                site.small_layer, site.big_tap, site.block
            ));
        }
        check_site(site, &at, &mut out);
        if site.objective_capture.contains_key(&assumptions.objective) {
            out.push(format!(
                "{at}.objective_capture 又收录了主目标 {:?}：主目标读数在 gain/capture，不在附属方向表",
                assumptions.objective
            ));
        }
        if assumptions.n_objectives > 0
            && site.objective_capture.len() + 1 > assumptions.n_objectives
        {
            out.push(format!(
                "{at}.objective_capture 有 {} 个方向，加主目标超过 assumptions.n_objectives={}",
                site.objective_capture.len(),
                assumptions.n_objectives
            ));
        }

        if site.gain > site.null_gain_q95 {
            n_identifiable += 1;
        }
        if site.status == SiteStatus::Solved {
            n_solved += 1;
        }
        if site.gain > max_gain {
            max_gain = site.gain;
        }
    }

    // 契约写明 sites 按有效增益降序；顺序错了，best / 证书的“第一个”就换了人。
    for pair in solution.sites.windows(2) {
        if pair[0].effective_gain_at_budget
            + REL_TOL * pair[0].effective_gain_at_budget.abs().max(1.0)
            < pair[1].effective_gain_at_budget
        {
            out.push(format!(
                "sites 未按 effective_gain_at_budget 降序：({},{}) 排在 ({},{}) 之前但更小",
                pair[0].small_layer, pair[0].big_tap, pair[1].small_layer, pair[1].big_tap
            ));
            break;
        }
    }

    check_best(solution, &mut out);
    check_certificate(solution, n_identifiable, n_solved, max_gain, &mut out);
    check_region(solution, &mut out);
    out
}

fn check_site(site: &SiteSolution, at: &str, out: &mut Vec<String>) {
    let numbers = [
        ("gain", site.gain),
        ("capture", site.capture),
        ("null_gain_mean", site.null_gain_mean),
        ("null_gain_q95", site.null_gain_q95),
        ("null_gain_sd", site.null_gain_sd),
        ("null_z", site.null_z),
        ("capture_null_q95", site.capture_null_q95),
        ("capture_at_budget", site.capture_at_budget),
        ("displacement_ratio", site.displacement_ratio),
        ("map_fro", site.map_fro),
        ("effective_gain", site.effective_gain),
        ("effective_gain_at_budget", site.effective_gain_at_budget),
    ];
    for (name, value) in numbers {
        if !finite(value) {
            out.push(format!(
                "{at}.{name}={value} 不是有限数：读数不能是 NaN/Inf"
            ));
        }
    }
    if site.null_gain_sd < 0.0 {
        out.push(format!(
            "{at}.null_gain_sd={} < 0：标准差不能为负",
            site.null_gain_sd
        ));
    }
    if site.capture < -ABS_TOL || site.capture > 1.01 + ABS_TOL {
        out.push(format!(
            "{at}.capture={} 不在 [0,1.01]：捕获率不能超过目标范数",
            site.capture
        ));
    }
    if site.capture_at_budget < -ABS_TOL
        || (site.capture_at_budget > site.capture && !close(site.capture_at_budget, site.capture))
    {
        out.push(format!(
            "{at}.capture_at_budget={} 不在 [0, capture={}]：预算内捕获不能超过全秩捕获",
            site.capture_at_budget, site.capture
        ));
    }
    if site.effective_gain_at_budget < -ABS_TOL
        || (site.effective_gain_at_budget > site.effective_gain
            && !close(site.effective_gain_at_budget, site.effective_gain))
    {
        out.push(format!(
            "{at}.effective_gain_at_budget={} 不在 [0, effective_gain={}]：预算内增益不能超过有效增益",
            site.effective_gain_at_budget, site.effective_gain
        ));
    }
    if site.displacement_ratio < 0.0 || site.map_fro < 0.0 {
        out.push(format!(
            "{at} 的 displacement_ratio={} / map_fro={} 为负：范数与幅度比不能为负",
            site.displacement_ratio, site.map_fro
        ));
    }

    if site.spectrum.len() != site.spectrum_gain_share.len() {
        out.push(format!(
            "{at} 的 spectrum 长度 {} 与 spectrum_gain_share 长度 {} 不一致",
            site.spectrum.len(),
            site.spectrum_gain_share.len()
        ));
    }
    if site
        .spectrum
        .iter()
        .any(|value| !finite(*value) || *value < 0.0)
    {
        out.push(format!(
            "{at}.spectrum 含非有限值或负奇异值：谱必须是 σ ≥ 0"
        ));
    }
    let shares: f64 = site.spectrum_gain_share.iter().sum();
    if site.spectrum_gain_share.iter().any(|value| !finite(*value)) {
        out.push(format!("{at}.spectrum_gain_share 含非有限值"));
    } else if site.gain > 0.0 {
        if site.spectrum_gain_share.iter().any(|value| *value < 0.0) {
            out.push(format!("{at}.spectrum_gain_share 含负份额"));
        }
        if shares > 1.0 + 1e-6 {
            out.push(format!(
                "{at}.spectrum_gain_share 之和 {shares} > 1：前几阶份额不能超过全部增益"
            ));
        }
    } else if site.spectrum_gain_share.iter().any(|value| *value != 0.0) {
        out.push(format!(
            "{at}.gain ≤ 0 但 spectrum_gain_share 非零：没有增益就没有份额"
        ));
    }

    // null_z 的定义写在字段注释里：(gain − mean) / sd；sd=0 时为 0。
    let expected_z = if site.null_gain_sd > 0.0 {
        (site.gain - site.null_gain_mean) / site.null_gain_sd
    } else {
        0.0
    };
    if !close(site.null_z, expected_z) {
        out.push(format!(
            "{at}.null_z={} 与 (gain−mean)/sd={expected_z} 不一致",
            site.null_z
        ));
    }

    if site.gain > 0.0 {
        if site.required_rank == 0 {
            out.push(format!(
                "{at}.required_rank=0 但 gain={} > 0：有增益就必须至少需 1 阶",
                site.gain
            ));
        }
    } else if site.required_rank != 0 {
        out.push(format!(
            "{at}.required_rank={} 但 gain={} ≤ 0：无增益时秩需求必须是 0",
            site.required_rank, site.gain
        ));
    }

    // 判定只由四个读数决定，分支与求解器完全一致。
    let expected_status = if site.gain <= site.null_gain_q95 {
        SiteStatus::NotIdentifiable
    } else if site.effective_gain <= site.null_gain_q95 {
        SiteStatus::PathConflict
    } else if site.effective_gain_at_budget <= site.null_gain_q95 {
        SiteStatus::RankLimited
    } else {
        SiteStatus::Solved
    };
    if site.status != expected_status {
        out.push(format!(
            "{at}.status={:?} 与 gain={} / effective_gain={} / effective_gain_at_budget={} / q95={} 推出的 {:?} 不一致",
            site.status,
            site.gain,
            site.effective_gain,
            site.effective_gain_at_budget,
            site.null_gain_q95,
            expected_status
        ));
    }

    match &site.path {
        None => {
            if !close(site.effective_gain, site.gain) {
                out.push(format!(
                    "{at} 没有 path 但 effective_gain={} ≠ gain={}：无约束时有效增益就是原增益",
                    site.effective_gain, site.gain
                ));
            }
        }
        Some(path) => check_path(site, path, at, out),
    }

    for (name, value) in &site.objective_capture {
        if !finite(*value) {
            out.push(format!(
                "{at}.objective_capture[{name:?}]={value} 不是有限数：附属方向读数必须可复核"
            ));
        }
    }
}

fn check_path(site: &SiteSolution, path: &PathReport, at: &str, out: &mut Vec<String>) {
    let numbers = [
        ("margin", path.margin),
        ("null_margin_q05", path.null_margin_q05),
        ("margin_after", path.margin_after),
        ("gain_after", path.gain_after),
        ("capture_after", path.capture_after),
        ("displacement_ratio_after", path.displacement_ratio_after),
        ("cost_of_feasibility", path.cost_of_feasibility),
    ];
    for (name, value) in numbers {
        if !finite(value) {
            out.push(format!(
                "{at}.path.{name}={value} 不是有限数：约束读数不能是 NaN/Inf"
            ));
        }
    }
    if path.binding != (path.margin < 0.0 && path.margin < path.null_margin_q05) {
        out.push(format!(
            "{at}.path.binding={} 与 margin={} / null_margin_q05={} 的判定不一致",
            path.binding, path.margin, path.null_margin_q05
        ));
    }
    if !close(site.effective_gain, path.gain_after) {
        out.push(format!(
            "{at}.effective_gain={} 与 path.gain_after={} 不一致：有效增益必须取约束后的值",
            site.effective_gain, path.gain_after
        ));
    }

    if path.binding && path.controllable {
        if !close(path.margin_after, 0.0) {
            out.push(format!(
                "{at}.path.margin_after={}：约束生效且可控时投影后裕量必须是 0",
                path.margin_after
            ));
        }
        if !close(path.cost_of_feasibility, site.gain - path.gain_after) {
            out.push(format!(
                "{at}.path.cost_of_feasibility={} 与 gain−gain_after={} 不一致",
                path.cost_of_feasibility,
                site.gain - path.gain_after
            ));
        }
        if path.gain_after > site.gain && !close(path.gain_after, site.gain) {
            out.push(format!(
                "{at}.path.gain_after={} > gain={}：满足约束不能增加增益",
                path.gain_after, site.gain
            ));
        }
        if site.gain.abs() > ABS_TOL
            && !close(
                path.capture_after,
                site.capture * path.gain_after / site.gain,
            )
        {
            out.push(format!(
                "{at}.path.capture_after={} 与 capture×gain_after/gain={} 不一致",
                path.capture_after,
                site.capture * path.gain_after / site.gain
            ));
        }
        if path.cost_of_feasibility < -ABS_TOL || path.displacement_ratio_after < 0.0 {
            out.push(format!(
                "{at}.path 的 cost_of_feasibility={} / displacement_ratio_after={} 为负",
                path.cost_of_feasibility, path.displacement_ratio_after
            ));
        }
    } else if path.binding {
        // 约束生效但路径方向不可控：求解器保留原裕量，增益清零。
        if !close(path.margin_after, path.margin) {
            out.push(format!(
                "{at}.path.margin_after={}：不可控时裕量必须保持原值 {}",
                path.margin_after, path.margin
            ));
        }
        if !close(path.gain_after, 0.0) || !close(path.capture_after, 0.0) {
            out.push(format!(
                "{at}.path 不可控但 gain_after={} / capture_after={} 未清零",
                path.gain_after, path.capture_after
            ));
        }
        if !close(path.cost_of_feasibility, site.gain) {
            out.push(format!(
                "{at}.path.cost_of_feasibility={} 应为全部 gain={}",
                path.cost_of_feasibility, site.gain
            ));
        }
        if !close(path.displacement_ratio_after, 0.0) {
            out.push(format!(
                "{at}.path.displacement_ratio_after={}：不可控时无法给出约束后的位移",
                path.displacement_ratio_after
            ));
        }
    } else {
        if !close(path.margin_after, path.margin) {
            out.push(format!(
                "{at}.path.margin_after={} 与 margin={} 不一致：未生效时裕量不变",
                path.margin_after, path.margin
            ));
        }
        if !close(path.gain_after, site.gain) || !close(path.capture_after, site.capture) {
            out.push(format!(
                "{at}.path 未生效但 gain_after={} / capture_after={} 与 gain={} / capture={} 不一致",
                path.gain_after, path.capture_after, site.gain, site.capture
            ));
        }
        if !close(path.cost_of_feasibility, 0.0) {
            out.push(format!(
                "{at}.path.cost_of_feasibility={}：未生效时没有可行性代价",
                path.cost_of_feasibility
            ));
        }
        if !close(path.displacement_ratio_after, site.displacement_ratio) {
            out.push(format!(
                "{at}.path.displacement_ratio_after={} 与 displacement_ratio={} 不一致",
                path.displacement_ratio_after, site.displacement_ratio
            ));
        }
    }
}

fn check_best(solution: &CouplingSolution, out: &mut Vec<String>) {
    let max_solved = solution
        .sites
        .iter()
        .filter(|site| site.status == SiteStatus::Solved)
        .map(|site| site.effective_gain_at_budget)
        .fold(f64::NEG_INFINITY, f64::max);
    match (solution.best.as_ref(), max_solved) {
        (None, max) if max == f64::NEG_INFINITY => {}
        (None, _) => {
            out.push("有 status=solved 的格点但 best 为 null：必须给出最优可解格点".to_string())
        }
        (Some(_), max) if max == f64::NEG_INFINITY => {
            out.push("best 非空但没有 status=solved 的格点：最优解只能来自可解格点".to_string())
        }
        (Some(best), max) => {
            if best.status != SiteStatus::Solved {
                out.push(format!(
                    "best=({},{},{:?}) 的 status={:?} 不是 solved",
                    best.small_layer, best.big_tap, best.block, best.status
                ));
            }
            if !solution.sites.iter().any(|site| site == best) {
                out.push(format!(
                    "best=({},{},{:?}) 不是 sites 里的条目：最优解必须来自逐格点结果",
                    best.small_layer, best.big_tap, best.block
                ));
            }
            if !close(best.effective_gain_at_budget, max) {
                out.push(format!(
                    "best.effective_gain_at_budget={} 不是 solved 格点的最大值 {max}",
                    best.effective_gain_at_budget
                ));
            }
        }
    }
}

fn check_certificate(
    solution: &CouplingSolution,
    n_identifiable: usize,
    n_solved: usize,
    max_gain: f64,
    out: &mut Vec<String>,
) {
    let certificate = &solution.certificate;
    if certificate.n_sites != solution.sites.len() {
        out.push(format!(
            "certificate.n_sites={} 与 sites 实际条目数 {} 不一致",
            certificate.n_sites,
            solution.sites.len()
        ));
    }
    if certificate.n_identifiable != n_identifiable {
        out.push(format!(
            "certificate.n_identifiable={} 与 gain>q95 的格点数 {n_identifiable} 不一致",
            certificate.n_identifiable
        ));
    }
    if certificate.n_solved != n_solved {
        out.push(format!(
            "certificate.n_solved={} 与 status=solved 的格点数 {n_solved} 不一致",
            certificate.n_solved
        ));
    }

    let expected_kind = if solution.sites.is_empty() {
        CertificateKind::NoSites
    } else if n_solved > 0 {
        CertificateKind::Feasible
    } else if n_identifiable > 0 {
        if solution
            .sites
            .iter()
            .any(|site| site.status == SiteStatus::PathConflict)
        {
            CertificateKind::PathConflictAll
        } else {
            CertificateKind::RankLimitedAll
        }
    } else {
        CertificateKind::NotIdentifiable
    };
    if certificate.kind != expected_kind {
        out.push(format!(
            "certificate.kind={:?} 与逐格点计数 (n_sites={}, n_identifiable={}, n_solved={}) 推出的 {:?} 不一致",
            certificate.kind,
            certificate.n_sites,
            certificate.n_identifiable,
            certificate.n_solved,
            expected_kind
        ));
    }

    if solution.sites.is_empty() {
        if certificate.witness.is_some() {
            out.push("certificate.witness 非空但没有格点：证书不能指向不存在的解".to_string());
        }
        return;
    }
    match &certificate.witness {
        None => out.push(
            "certificate.witness 为 null：有格点时证书必须给出可复核的最大增益格点".to_string(),
        ),
        Some(witness) => {
            let found = solution.sites.iter().find(|site| {
                site.small_layer == witness.small_layer
                    && site.big_tap == witness.big_tap
                    && site.block == witness.block
            });
            match found {
                None => out.push(format!(
                    "certificate.witness=({},{},{:?}) 不在 sites 里：证书必须指向真实格点",
                    witness.small_layer, witness.big_tap, witness.block
                )),
                Some(site) => {
                    if !close(site.gain, max_gain) {
                        out.push(format!(
                            "certificate.witness 的 gain={} 不是全表最大 gain={max_gain}：见证必须是最大增益格点",
                            site.gain
                        ));
                    }
                }
            }
        }
    }
}

fn check_region(solution: &CouplingSolution, out: &mut Vec<String>) {
    let region = &solution.region;
    let mut layers: BTreeMap<usize, Vec<&SiteSolution>> = BTreeMap::new();
    let mut taps: BTreeMap<usize, Vec<&SiteSolution>> = BTreeMap::new();
    for site in &solution.sites {
        layers.entry(site.small_layer).or_default().push(site);
        taps.entry(site.big_tap).or_default().push(site);
    }

    if region.layers.len() != layers.len() {
        out.push(format!(
            "region.layers 有 {} 行，但 sites 覆盖 {} 个 small_layer：剖面必须逐层覆盖",
            region.layers.len(),
            layers.len()
        ));
    }
    let mut seen = BTreeSet::new();
    for row in &region.layers {
        if !seen.insert(row.small_layer) {
            out.push(format!(
                "region.layers 的 small_layer={} 重复",
                row.small_layer
            ));
            continue;
        }
        let group = match layers.get(&row.small_layer) {
            Some(group) => group,
            None => {
                out.push(format!(
                    "region.layers 的 small_layer={} 不在 sites 里",
                    row.small_layer
                ));
                continue;
            }
        };
        let best = group
            .iter()
            .map(|site| site.effective_gain_at_budget)
            .fold(f64::NEG_INFINITY, f64::max);
        if !close(row.best_gain, best) {
            out.push(format!(
                "region.layers[{}].best_gain={} 与该层最大 effective_gain_at_budget={best} 不一致",
                row.small_layer, row.best_gain
            ));
        }
        if !group.iter().any(|site| site.big_tap == row.best_big_tap) {
            out.push(format!(
                "region.layers[{}].best_big_tap={} 在该层 sites 里不存在",
                row.small_layer, row.best_big_tap
            ));
            continue;
        }
        match group.iter().find(|site| {
            site.big_tap == row.best_big_tap && close(site.effective_gain_at_budget, row.best_gain)
        }) {
            None => out.push(format!(
                "region.layers[{}].best_big_tap={} 没有 gain={} 的格点：剖面必须指向真实读数",
                row.small_layer, row.best_big_tap, row.best_gain
            )),
            Some(site) => {
                if !close(site.capture, row.best_capture) {
                    out.push(format!(
                        "region.layers[{}] 指向的 tap={} capture={} 与该行 best_capture={} 不一致",
                        row.small_layer, row.best_big_tap, site.capture, row.best_capture
                    ));
                }
            }
        }
    }
    for pair in region.layers.windows(2) {
        if pair[0].best_gain + REL_TOL * pair[0].best_gain.abs().max(1.0) < pair[1].best_gain {
            out.push("region.layers 未按 best_gain 降序：剖面行序也是读数的一部分".to_string());
            break;
        }
    }

    if region.taps.len() != taps.len() {
        out.push(format!(
            "region.taps 有 {} 行，但 sites 覆盖 {} 个 big_tap：剖面必须逐 tap 覆盖",
            region.taps.len(),
            taps.len()
        ));
    }
    let mut seen = BTreeSet::new();
    for row in &region.taps {
        if !seen.insert(row.big_tap) {
            out.push(format!("region.taps 的 big_tap={} 重复", row.big_tap));
            continue;
        }
        let group = match taps.get(&row.big_tap) {
            Some(group) => group,
            None => {
                out.push(format!(
                    "region.taps 的 big_tap={} 不在 sites 里",
                    row.big_tap
                ));
                continue;
            }
        };
        let best = group
            .iter()
            .map(|site| site.effective_gain_at_budget)
            .fold(f64::NEG_INFINITY, f64::max);
        if !close(row.best_gain, best) {
            out.push(format!(
                "region.taps[{}].best_gain={} 与该 tap 最大 effective_gain_at_budget={best} 不一致",
                row.big_tap, row.best_gain
            ));
        }
        if !group
            .iter()
            .any(|site| site.small_layer == row.best_small_layer)
        {
            out.push(format!(
                "region.taps[{}].best_small_layer={} 在该 tap 的 sites 里不存在",
                row.big_tap, row.best_small_layer
            ));
            continue;
        }
        match group.iter().find(|site| {
            site.small_layer == row.best_small_layer
                && close(site.effective_gain_at_budget, row.best_gain)
        }) {
            None => out.push(format!(
                "region.taps[{}].best_small_layer={} 没有 gain={} 的格点：剖面必须指向真实读数",
                row.big_tap, row.best_small_layer, row.best_gain
            )),
            Some(site) => {
                if !close(site.capture, row.best_capture) {
                    out.push(format!(
                        "region.taps[{}] 指向的 layer={} capture={} 与该行 best_capture={} 不一致",
                        row.big_tap, row.best_small_layer, site.capture, row.best_capture
                    ));
                }
            }
        }
    }
    for pair in region.taps.windows(2) {
        if pair[0].best_gain + REL_TOL * pair[0].best_gain.abs().max(1.0) < pair[1].best_gain {
            out.push("region.taps 未按 best_gain 降序：剖面行序也是读数的一部分".to_string());
            break;
        }
    }

    match (region.layers.first(), region.best_small_layer) {
        (None, None) => {}
        (None, Some(_)) => out.push("region.best_small_layer 非空但没有 layer 剖面".to_string()),
        (Some(row), None) => out.push(format!(
            "region.best_small_layer 为 null，但首行是 small_layer={}",
            row.small_layer
        )),
        (Some(row), Some(value)) if value != row.small_layer => out.push(format!(
            "region.best_small_layer={value} 与降序首行 small_layer={} 不一致",
            row.small_layer
        )),
        _ => {}
    }
    match (region.taps.first(), region.best_big_tap) {
        (None, None) => {}
        (None, Some(_)) => out.push("region.best_big_tap 非空但没有 tap 剖面".to_string()),
        (Some(row), None) => out.push(format!(
            "region.best_big_tap 为 null，但首行是 big_tap={}",
            row.big_tap
        )),
        (Some(row), Some(value)) if value != row.big_tap => out.push(format!(
            "region.best_big_tap={value} 与降序首行 big_tap={} 不一致",
            row.big_tap
        )),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// route：证书与主路 / 替代路必须互相说得通
// ---------------------------------------------------------------------------

