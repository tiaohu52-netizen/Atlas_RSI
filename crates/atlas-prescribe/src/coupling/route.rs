//! 耦合路：把 `atlas.coupling_solution/1` 的逐格点解拼成一条可执行的桥路。
//!
//! 求解器给的是「每个 (small_layer, big_tap) 格点各自的最优线性算子」；那里位置是
//! 求解域，不是候选表。这一层回答的是另一个问题：**同一条路里这些交换点怎么共存**。
//! 于是它是组合问题，不是再解一次算子：
//!
//! * 每个生成层（`small_layer`）至多一个交换点；
//! * 只允许 `status = solved` 的格点（可辨识 + 路径约束后仍可辨识 + 秩预算内）；
//! * `displacement_ratio` 是注入幅度与 residual RMS 的无量纲比。调用方可以给一个
//!   **显式**上限（典型值 1.0：注入不超过该层自身的 RMS），超限的格点不进入可行路；
//!   不给上限就不设门，所有 solved 格点都是候选，路会如实标 `amplitude_risk`；
//! * `monotone` 家族要求 tap 随层非递减，**只适用于流式丢弃浅层激活的接线**；
//!   若允许缓存浅层 tap，后面的层可以回头读更浅的 tap，`independent` 才是物理可实现的
//!   默认家族（实测最优路是非单调的）；
//! * 目标是一阶可省增益之和 `Σ effective_gain_at_budget`（nat/token，线性化），
//!   不是训练收益；组合校验必须另做，不能拿这个和替代。
//!
//! 设了上限而被挡掉的格点仍会给出 `unconstrained_gain` 替代路（标 `amplitude_risk`），
//! 让人能看到“愿意放大注入时能换到多少增益”，但这条不会成为主路。

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::types::{CouplingSolution, SiteSolution, SiteStatus};

mod table;

use table::*;

/// 输出契约的 schema 标识。
pub const SCHEMA_COUPLING_ROUTE: &str = "atlas.coupling_route/1";

/// 路由家族。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RouteFamily {
    /// 单遍流水线：tap 随生成层非递减，大塔前缀只算一次。
    Monotone,
    /// 逐层独立：每层各自取最优 tap，允许 tap 回退。
    Independent,
    /// 不设注入幅度门时的增益上界路（只作对照，不是可执行主路）。
    UnconstrainedGain,
}

/// 一层上的选择结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteLayer {
    /// 小塔生成层。
    pub small_layer: usize,
    /// 选中的大塔 tap；没有可解格点时为 null（该层只能靠改权重）。
    pub big_tap: Option<usize>,
    /// 选中格点的有效绝对增益（nat/token）。
    pub gain: f64,
    /// 捕获率 `gain / d_norm2`。
    pub capture: f64,
    /// 零分布 z 值。
    pub null_z: f64,
    /// 未被桥覆盖的方向份额 `1 − capture`（降维截断下 capture 是下界，
    /// 因此这是**上界**；跨层比较要同时读 `d` 的截断份额）。
    pub residual_share: f64,
    /// 该层没有任何可行格点，只能改权重。
    pub weight_update: bool,
    /// 该层若有被拒格点，给出最接近可执行的那个的读数。
    pub best_rejected: Option<RejectedSite>,
}

/// 一个被拒格点的读数：说明这一层为什么没有交换。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RejectedSite {
    /// 大塔 tap。
    pub big_tap: usize,
    /// 判定。
    pub status: SiteStatus,
    /// 未约束绝对增益。
    pub gain: f64,
    /// 有效绝对增益（路径约束生效时取约束后）。
    pub effective_gain: f64,
    /// 零分布 z 值。
    pub null_z: f64,
    /// 路径约束是否显著生效。
    pub path_binding: bool,
    /// 注入幅度与 residual 的比值。
    pub displacement_ratio: f64,
}

/// 一个交换点。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Exchange {
    /// 小塔层。
    pub small_layer: usize,
    /// 大塔 tap。
    pub big_tap: usize,
    /// 有效绝对增益。
    pub gain: f64,
    /// 捕获率。
    pub capture: f64,
    /// 达到 `gain_rule` 所需秩。
    pub required_rank: usize,
    /// 注入幅度与 residual 的比值。
    pub displacement_ratio: f64,
    /// 注入幅度超过该层 residual RMS（比值 > 1，无量纲参照 1）。
    pub amplitude_risk: bool,
    /// 路径约束后的裕量；无约束时为 null。
    pub path_margin_after: Option<f64>,
}

/// 路的一段（人读用；tower 与层区间都来自测量覆盖）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteSegment {
    /// 段 id。
    pub id: String,
    /// 谁来算：`big` / `small` / `bridge` / `small_weights`。
    pub tower: String,
    /// 起始层（含）。
    pub from: usize,
    /// 结束层（不含）。
    pub to: usize,
    /// 说明。
    pub note: String,
}

/// 一条路。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoutePlan {
    /// 路 id。
    pub id: String,
    /// 家族。
    pub family: RouteFamily,
    /// 逐层选择（按 `small_layer` 升序，覆盖测量到的全部生成层）。
    pub layers: Vec<RouteLayer>,
    /// 交换点。
    pub exchanges: Vec<Exchange>,
    /// 一阶可省增益之和（nat/token，按层相加；不是训练收益）。
    pub total_gain_linearized: f64,
    /// 有交换的层数。
    pub covered_layers: usize,
    /// 只能改权重的层数。
    pub weight_layers: usize,
    /// 只能改权重的层列表。
    pub weight_update_layers: Vec<usize>,
    /// 覆盖层上的残余份额均值（`1 − capture`，上界）。
    pub residual_share_mean: f64,
    /// 交换点的最大注入幅度比。
    pub max_displacement_ratio: f64,
    /// 是否有交换点注入幅度超过该层 RMS（比值 > 1）。
    pub amplitude_risk: bool,
    /// 大塔前缀深度（最大 tap + 1）；没有交换时为 0。
    pub big_depth_used: usize,
    /// 测量覆盖到的大塔深度（最大 tap + 1）。
    pub big_depth_available: usize,
    /// 前缀占测量深度的比例。
    pub big_prefix_frac: f64,
    /// 小塔层数（测量覆盖）。
    pub small_layers_total: usize,
    /// 段划分。
    pub segments: Vec<RouteSegment>,
}

/// 证书。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RouteCertificateKind {
    /// 至少一条路上有交换点。
    Feasible,
    /// 没有任何 `solved` 格点：桥路不可行，只能改权重。
    NoSolvedSite,
    /// 有 solved 格点，但全部被显式注入幅度上限挡掉。
    AmplitudeInfeasible,
}

/// 可行性证书。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteCertificate {
    /// 证书类型。
    pub kind: RouteCertificateKind,
    /// 人话结论。
    pub statement: String,
    /// 用于复核的格点（若有）。
    pub witness: Option<(usize, usize)>,
}

/// `atlas.coupling_route/1`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CouplingRoute {
    /// schema 标识。
    pub schema: String,
    /// run 标识，取输入解所在目录名。
    pub run: String,
    /// 联合模型 id。
    pub model: String,
    /// 语料 id。
    pub corpus: String,
    /// 主目标（来自解）。
    pub objective: String,
    /// 注入幅度上限；null 表示不设门。
    pub displacement_ceiling: Option<f64>,
    /// 因幅度上限被挡掉的 solved 格点数。
    pub excluded_by_amplitude: usize,
    /// 主路。
    pub primary: RoutePlan,
    /// 替代路（含另一家族与不设门的上界路）。
    pub alternatives: Vec<RoutePlan>,
    /// 证书。
    pub certificate: RouteCertificate,
    /// 未测项。
    pub missing_measurements: Vec<String>,
    /// 证据回执。
    pub evidence: Vec<String>,
    /// 人话理由。
    pub why: Vec<String>,
    /// 创建时间。
    pub created_at: String,
}

/// 求解上下文。
pub struct RouteContext<'a> {
    /// run 标识。
    pub run: &'a str,
    /// 创建时间。
    pub created_at: &'a str,
    /// 每族保留的替代路数（含主路）。
    pub keep: usize,
    /// 注入幅度上限（无量纲比）；None 表示不设门。
    pub displacement_ceiling: Option<f64>,
    /// 只允许这些格点（外部实测选出的子集）；None 表示全用可行格点。
    pub only: Option<BTreeSet<(usize, usize)>>,
}

struct Lookup<'a> {
    eligible: BTreeMap<(usize, usize), &'a SiteSolution>,
    all_solved: BTreeMap<(usize, usize), &'a SiteSolution>,
    unsolved_best: BTreeMap<usize, &'a SiteSolution>,
    excluded: usize,
}

/// 从逐格点解拼路。
/// `atlas.coupling_route_request/1` 的 schema 标识。
pub const SCHEMA_COUPLING_ROUTE_REQUEST: &str = "atlas.coupling_route_request/1";

/// 选路的调用方参数（`atlas.coupling_route_request/1`）。
///
/// 与 CLI 同口径：已解出的耦合解 + run + 保留路数 + 可选幅度上限与格点白名单。
/// `keep` 必须 > 0；`only` 为空表示全用可行格点。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CouplingRouteRequest {
    /// 已解出的耦合解。
    pub solution: CouplingSolution,
    /// run 标识。
    pub run: String,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
    /// 每族保留的替代路数（含主路）；> 0。
    pub keep: usize,
    /// 注入幅度上限（无量纲比）；`None` 表示不设门。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub displacement_ceiling: Option<f64>,
    /// 只允许这些格点 `(layer, tap)`；空表示全用可行格点。
    #[serde(default)]
    pub only: Vec<(usize, usize)>,
}

/// 选路参数校验（不含解本身），便于独立锁住口径。
pub fn validate_route_params(
    keep: usize,
    displacement_ceiling: Option<f64>,
) -> Result<(), String> {
    if keep == 0 {
        return Err("每族保留路数必须 > 0".to_string());
    }
    if let Some(ceiling) = displacement_ceiling {
        if !(ceiling > 0.0 && ceiling.is_finite()) {
            return Err("注入幅度上限必须是正的有限数".to_string());
        }
    }
    Ok(())
}

impl CouplingRouteRequest {
    /// 组装内核用的上下文。
    pub fn context(&self) -> Result<RouteContext<'_>, String> {
        validate_route_params(self.keep, self.displacement_ceiling)?;
        Ok(RouteContext {
            run: &self.run,
            created_at: &self.created_at,
            keep: self.keep,
            displacement_ceiling: self.displacement_ceiling,
            only: if self.only.is_empty() {
                None
            } else {
                Some(self.only.iter().copied().collect())
            },
        })
    }
}

pub fn route(solution: &CouplingSolution, ctx: &RouteContext) -> Result<CouplingRoute, String> {
    if solution.schema != super::types::SCHEMA_COUPLING_SOLUTION {
        return Err(format!(
            "输入的 schema 是 {:?}，不是 {}",
            solution.schema,
            super::types::SCHEMA_COUPLING_SOLUTION
        ));
    }
    if ctx.keep == 0 {
        return Err("keep 必须 >= 1".to_string());
    }
    if let Some(ceiling) = ctx.displacement_ceiling {
        if !(ceiling.is_finite() && ceiling > 0.0) {
            return Err(format!(
                "displacement_ceiling 必须是正有限数，收到 {ceiling}"
            ));
        }
    }
    let table = index(solution, ctx.displacement_ceiling, ctx.only.as_ref());
    let mut taps = BTreeMap::new();
    for (_, tap) in table.eligible.keys() {
        taps.insert(*tap, ());
    }
    // 即使没有可行格点，也要知道测量覆盖了哪些层/深度：用全部格点（含未解）。
    let mut covered_layers = BTreeMap::new();
    let mut covered_taps = BTreeMap::new();
    for site in &solution.sites {
        covered_layers.insert(site.small_layer, ());
        covered_taps.insert(site.big_tap, ());
    }
    if covered_layers.is_empty() || covered_taps.is_empty() {
        return Err("解里没有格点".to_string());
    }
    let layer_list: Vec<usize> = covered_layers.keys().copied().collect();
    let tap_list: Vec<usize> = covered_taps.keys().copied().collect();
    let depth_available = tap_list.last().copied().unwrap_or(0) + 1;

    let eligible_taps: Vec<usize> = taps.keys().copied().collect();
    let rejected_by_layer = rejections(&table);

    let mut plans = Vec::new();
    // 行必须覆盖**全部测量层**：只遍历可行层会把“只能改权重”的层漏掉，
    // 进而把 weight_layers 报成 0。缺口层在计划里是 rejected_row。
    let independent = independent_plan(
        &table.eligible,
        &layer_list,
        &rejected_by_layer,
        depth_available,
    )?;
    plans.push(independent);
    for mut plan in monotone_plans(&table.eligible, &layer_list, &eligible_taps, ctx.keep)? {
        for row in &mut plan.layers {
            if row.big_tap.is_none() {
                row.best_rejected = rejected_by_layer
                    .get(&row.small_layer)
                    .map(|s| to_rejected(s));
            }
        }
        plans.push(plan);
    }

    let mut candidates: Vec<RoutePlan> = plans;
    candidates.sort_by(|a, b| {
        b.total_gain_linearized
            .partial_cmp(&a.total_gain_linearized)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    let primary = candidates
        .first()
        .cloned()
        .ok_or_else(|| "没有可用的路".to_string())?;
    let mut alternatives: Vec<RoutePlan> = candidates
        .into_iter()
        .filter(|plan| plan.id != primary.id)
        .take(ctx.keep.saturating_sub(1).max(1))
        .collect();

    // 不设门的上界路：只在显式设门且确实挡掉了格点时给出，永远不进主路。
    if ctx.displacement_ceiling.is_some() && table.excluded > 0 {
        if let Ok(mut plan) = independent_plan(
            &table.all_solved,
            &layer_list,
            &BTreeMap::new(),
            depth_available,
        ) {
            plan.id = "unconstrained_gain".to_string();
            plan.family = RouteFamily::UnconstrainedGain;
            alternatives.push(plan);
        }
    }

    let witness = primary
        .exchanges
        .iter()
        .max_by(|a, b| a.gain.partial_cmp(&b.gain).unwrap_or(Ordering::Equal))
        .map(|e| (e.small_layer, e.big_tap));
    let certificate = if primary.covered_layers > 0 {
        RouteCertificate {
            kind: RouteCertificateKind::Feasible,
            statement: format!(
                "{} 层里有 {} 层可接桥；其余 {} 层没有可行格点，只能改权重。",
                primary.small_layers_total, primary.covered_layers, primary.weight_layers
            ),
            witness,
        }
    } else if table.all_solved.is_empty() {
        RouteCertificate {
            kind: RouteCertificateKind::NoSolvedSite,
            statement: "所有格点都不是 solved：桥路不可行，改权重是唯一可执行的动作。".to_string(),
            witness: None,
        }
    } else {
        let closest = table
            .all_solved
            .values()
            .min_by(|a, b| {
                a.displacement_ratio
                    .partial_cmp(&b.displacement_ratio)
                    .unwrap_or(Ordering::Equal)
            })
            .map(|s| (s.small_layer, s.big_tap));
        RouteCertificate {
            kind: RouteCertificateKind::AmplitudeInfeasible,
            statement: format!(
                "有 {} 个 solved 格点，但全部超过注入幅度上限 {}（{} 个被挡）；\
                 桥要么放大注入，要么改权重。",
                table.all_solved.len(),
                ctx.displacement_ceiling.unwrap_or(f64::NAN),
                table.excluded
            ),
            witness: closest,
        }
    };

    let mut evidence = vec![
        format!("solution:run={}", solution.run),
        format!("solution:sites={}", solution.sites.len()),
        format!("solution:solved={}", table.all_solved.len()),
        format!("eligible_sites={}", table.eligible.len()),
        format!("excluded_by_amplitude={}", table.excluded),
        format!(
            "displacement_ceiling={}",
            match ctx.displacement_ceiling {
                Some(value) => format!("{value}"),
                None => "none".to_string(),
            }
        ),
        format!("layers={} taps={}", layer_list.len(), tap_list.len()),
        format!(
            "primary:{} family={:?} covered={} total_gain={:.6} max_disp={:.4} big_depth={}/{}",
            primary.id,
            primary.family,
            primary.covered_layers,
            primary.total_gain_linearized,
            primary.max_displacement_ratio,
            primary.big_depth_used,
            primary.big_depth_available
        ),
        format!("alternatives={}", alternatives.len()),
    ];
    if let Some((l, t)) = witness {
        evidence.push(format!("witness:layer={l} tap={t}"));
    }

    let mut missing = vec![
        "combination_check: 一阶路没有做组合测量（同时接入多个交换点后的 ΔΔ 与支撑保持）；\
         不能把 total_gain_linearized 当训练收益"
            .to_string(),
        "operator_export: 路给出交换点与秩需求，没有把白化空间里的 W 还原成权重".to_string(),
        "cross_position: 跨位置读取（cross-attention）未测量，本路只含同位置静态线性映射"
            .to_string(),
    ];
    if solution
        .missing_measurements
        .iter()
        .any(|m| m.starts_with("truncation_bound"))
    {
        missing.push("truncation_bound: 解的 capture 是下界，residual_share 是上界".to_string());
    }

    Ok(CouplingRoute {
        schema: SCHEMA_COUPLING_ROUTE.to_string(),
        run: ctx.run.to_string(),
        model: solution.model.clone(),
        corpus: solution.corpus.clone(),
        objective: solution.assumptions.objective.clone(),
        displacement_ceiling: ctx.displacement_ceiling,
        excluded_by_amplitude: table.excluded,
        primary,
        alternatives,
        certificate,
        missing_measurements: missing,
        evidence,
        why: vec![
            "位置仍是求解域：路只消费已解出的格点，不新增候选表".to_string(),
            "monotone 家族 = 流式丢弃浅层激活时的约束（tap 随层非递减）；缓存浅层 tap 后 independent 可实现且实测更优"
                .to_string(),
            "只允许 solved 格点：可辨识、路径约束后仍可辨识、秩预算内三者同时成立".to_string(),
            "注入幅度上限是调用方显式给的、无量纲的 residual 比值；不给门就不筛，路会标 amplitude_risk"
                .to_string(),
            "路径约束已由求解器的闭式投影满足；这里只复读 margin_after，不重解 W".to_string(),
            "该层没有可行格点 = 只能改权重；这是证书，不是阈值".to_string(),
            "一阶和只用于在同一测量的格点之间排序，不跨口径比较".to_string(),
        ],
        created_at: ctx.created_at.to_string(),
    })
}

/// 逐层独立取最优 tap（同一层内先比增益，再比秩需求，再取更浅的 tap）。
fn independent_plan(
    lookup: &BTreeMap<(usize, usize), &SiteSolution>,
    layers: &[usize],
    rejected: &BTreeMap<usize, &SiteSolution>,
    depth_available: usize,
) -> Result<RoutePlan, String> {
    let mut rows = Vec::new();
    let mut exchanges = Vec::new();
    for &layer in layers {
        let mut best: Option<&&SiteSolution> = None;
        for (key, site) in lookup.iter() {
            if key.0 != layer {
                continue;
            }
            let better = match best {
                None => true,
                Some(current) => {
                    site.effective_gain_at_budget > current.effective_gain_at_budget
                        || (site.effective_gain_at_budget == current.effective_gain_at_budget
                            && (site.required_rank < current.required_rank
                                || (site.required_rank == current.required_rank
                                    && site.big_tap < current.big_tap)))
                }
            };
            if better {
                best = Some(site);
            }
        }
        match best {
            Some(site) => {
                exchanges.push(exchange_of(site));
                rows.push(selected_row(layer, site));
            }
            None => rows.push(rejected_row(layer, rejected.get(&layer))),
        }
    }
    Ok(finish_plan(
        "independent".to_string(),
        RouteFamily::Independent,
        rows,
        exchanges,
        depth_available,
    ))
}

#[derive(Clone)]
struct State {
    value: f64,
    picks: Vec<Option<usize>>,
}

fn merge_top(mut candidates: Vec<State>, keep: usize) -> Vec<State> {
    candidates.sort_by(|a, b| {
        b.value
            .partial_cmp(&a.value)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.picks.cmp(&b.picks))
    });
    let mut out: Vec<State> = Vec::new();
    for item in candidates {
        if out.iter().any(|seen| seen.picks == item.picks) {
            continue;
        }
        out.push(item);
        if out.len() >= keep {
            break;
        }
    }
    out
}

/// 单遍流水线的 k-best：tap 非递减，层可跳过。
fn monotone_plans(
    lookup: &BTreeMap<(usize, usize), &SiteSolution>,
    layers: &[usize],
    taps: &[usize],
    keep: usize,
) -> Result<Vec<RoutePlan>, String> {
    if layers.is_empty() || taps.is_empty() {
        return Ok(Vec::new());
    }
    let mut prev: Vec<Vec<State>> = vec![
        vec![State {
            value: 0.0,
            picks: Vec::new()
        }];
        taps.len()
    ];
    for &layer in layers {
        let mut cur: Vec<Vec<State>> = vec![Vec::new(); taps.len()];
        for (tj, &tap) in taps.iter().enumerate() {
            let mut candidates: Vec<State> = Vec::new();
            // 该层不接桥；以及“最大 tap 可以更浅”的状态。
            for state in &prev[tj] {
                let mut picks = state.picks.clone();
                picks.push(None);
                candidates.push(State {
                    value: state.value,
                    picks,
                });
            }
            if tj > 0 {
                for state in &cur[tj - 1] {
                    candidates.push(state.clone());
                }
            }
            // 该层接 tap。
            if let Some(site) = lookup.get(&(layer, tap)) {
                for state in &prev[tj] {
                    let mut picks = state.picks.clone();
                    picks.push(Some(tap));
                    candidates.push(State {
                        value: state.value + site.effective_gain_at_budget,
                        picks,
                    });
                }
            }
            cur[tj] = merge_top(candidates, keep);
        }
        prev = cur;
    }

    let finals = prev.last().cloned().ok_or_else(|| "没有 tap".to_string())?;
    let mut plans = Vec::new();
    for (rank, state) in finals.into_iter().enumerate() {
        let mut rows = Vec::new();
        let mut exchanges = Vec::new();
        for (layer, pick) in layers.iter().zip(state.picks.iter()) {
            match pick {
                Some(tap) => {
                    if let Some(site) = lookup.get(&(*layer, *tap)) {
                        exchanges.push(exchange_of(site));
                        rows.push(selected_row(*layer, site));
                    }
                }
                None => rows.push(rejected_row(*layer, None)),
            }
        }
        let id = if rank == 0 {
            "monotone".to_string()
        } else {
            format!("monotone_alt{rank}")
        };
        plans.push(finish_plan(
            id,
            RouteFamily::Monotone,
            rows,
            exchanges,
            taps.last().copied().unwrap_or(0) + 1,
        ));
    }
    Ok(plans)
}

fn finish_plan(
    id: String,
    family: RouteFamily,
    rows: Vec<RouteLayer>,
    exchanges: Vec<Exchange>,
    depth_available: usize,
) -> RoutePlan {
    let total: f64 = exchanges.iter().map(|e| e.gain).sum();
    let covered = exchanges.len();
    let weight_update_layers: Vec<usize> = rows
        .iter()
        .filter(|row| row.weight_update)
        .map(|row| row.small_layer)
        .collect();
    let residual_mean = if covered == 0 {
        0.0
    } else {
        exchanges.iter().map(|e| 1.0 - e.capture).sum::<f64>() / covered as f64
    };
    let max_disp = exchanges
        .iter()
        .map(|e| e.displacement_ratio)
        .fold(0.0_f64, f64::max);
    let big_depth_used = exchanges.iter().map(|e| e.big_tap + 1).max().unwrap_or(0);
    let small_layers_total = rows.len();
    let mut segments = Vec::new();
    if big_depth_used > 0 {
        segments.push(RouteSegment {
            id: "big_prefix".to_string(),
            tower: "big".to_string(),
            from: 0,
            to: big_depth_used,
            note: format!(
                "大塔前 {big_depth_used}/{depth_available} 层只算一次，作为全部交换点的条件特征"
            ),
        });
        segments.push(RouteSegment {
            id: "small_all".to_string(),
            tower: "small".to_string(),
            from: 0,
            to: small_layers_total,
            note: "小塔全部生成层；交换点逐层注入".to_string(),
        });
        segments.push(RouteSegment {
            id: "bridge".to_string(),
            tower: "bridge".to_string(),
            from: exchanges.first().map(|e| e.small_layer).unwrap_or(0),
            to: exchanges.last().map(|e| e.small_layer + 1).unwrap_or(0),
            note: {
                let gaps: Vec<usize> = weight_update_layers
                    .iter()
                    .copied()
                    .filter(|layer| {
                        *layer >= exchanges.first().map(|e| e.small_layer).unwrap_or(0)
                            && *layer <= exchanges.last().map(|e| e.small_layer).unwrap_or(0)
                    })
                    .collect();
                if gaps.is_empty() {
                    format!("{covered} 个同位置线性交换点，路径约束已由求解器投影满足")
                } else {
                    format!(
                        "{covered} 个同位置线性交换点；区间内 {gaps:?} 层无可行交换，只能改权重"
                    )
                }
            },
        });
    }
    if !weight_update_layers.is_empty() {
        segments.push(RouteSegment {
            id: "small_weights".to_string(),
            tower: "small_weights".to_string(),
            from: weight_update_layers[0],
            to: weight_update_layers[weight_update_layers.len() - 1] + 1,
            note: format!(
                "{} 层没有可行交换点，只能改权重：{:?}",
                weight_update_layers.len(),
                weight_update_layers
            ),
        });
    }
    RoutePlan {
        id,
        family,
        layers: rows,
        exchanges,
        total_gain_linearized: total,
        covered_layers: covered,
        weight_layers: weight_update_layers.len(),
        weight_update_layers,
        residual_share_mean: residual_mean,
        max_displacement_ratio: max_disp,
        amplitude_risk: max_disp > 1.0,
        big_depth_used,
        big_depth_available: depth_available,
        big_prefix_frac: if depth_available == 0 {
            0.0
        } else {
            big_depth_used as f64 / depth_available as f64
        },
        small_layers_total,
        segments,
    }
}
