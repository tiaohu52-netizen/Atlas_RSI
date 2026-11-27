//! 耦合求解：把测量到的充分统计量解成逐格点的线性连接算子。
//!
//! 对每个格点解 `W* = argmin_W E‖Wb − d‖² + λ‖W‖²`，等价于
//! `W* = Σ^{-1} cov_bd`（`Σ = cov_bb + λI`），并报告：
//! 增益、捕获率、白化谱、秩需求、位移幅度、路径约束投影与置换零分布对照。
//!
//! 判定参照全部来自测量（置换零分布），没有模型/语料专用阈值。

use std::cmp::Ordering;
use std::collections::BTreeMap;

use super::linalg::{matmul, singular_values, sym_eigen};
use super::types::{
    Certificate, CertificateKind, ConstraintSpec, ConstraintStats, CouplingAssumptions,
    CouplingMaps, CouplingProblem, CouplingSolution, LayerProfile, ObjectiveStats, PathReport,
    RegionProfile, SiteBlock, SiteKey, SiteMap, SiteProblem, SiteSolution, SiteStatus, TapProfile,
    SCHEMA_COUPLING_MAPS, SCHEMA_COUPLING_SOLUTION,
};

/// 求解上下文。
pub struct SolveContext<'a> {
    /// run 标识。
    pub run: &'a str,
    /// 创建时间（ISO 8601）。
    pub created_at: &'a str,
}

/// 一个格点 × 特征块的中间解。
struct BlockSolve {
    solution: SiteSolution,
    /// 是否超出置换零分布。
    identifiable: bool,
    /// 白化基坐标里的可执行算子（行主序 `dim_b × dim_g`）。
    operator: Vec<f64>,
}

/// 求解整个契约（只返回读数）。
pub fn solve(problem: &CouplingProblem, ctx: &SolveContext) -> Result<CouplingSolution, String> {
    solve_all(problem, ctx).map(|(solution, _)| solution)
}

/// 求解整个契约，并把每个格点的白化算子一起导出。
pub fn solve_all(
    problem: &CouplingProblem,
    ctx: &SolveContext,
) -> Result<(CouplingSolution, CouplingMaps), String> {
    problem.validate()?;
    let primary = problem.primary_objective().to_string();
    let mut solves = Vec::new();
    for site in &problem.sites {
        for block in &site.blocks {
            solves.push(solve_block(problem, site, block, &primary)?);
        }
    }
    solves.sort_by(|a, b| {
        b.solution
            .effective_gain_at_budget
            .partial_cmp(&a.solution.effective_gain_at_budget)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                b.solution
                    .capture
                    .partial_cmp(&a.solution.capture)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.solution.required_rank.cmp(&b.solution.required_rank))
            .then_with(|| a.solution.small_layer.cmp(&b.solution.small_layer))
            .then_with(|| a.solution.big_tap.cmp(&b.solution.big_tap))
    });

    let n_sites = solves.len();
    let n_identifiable = solves.iter().filter(|s| s.identifiable).count();
    let n_solved = solves
        .iter()
        .filter(|s| s.solution.status == SiteStatus::Solved)
        .count();
    let best = solves
        .iter()
        .find(|s| s.solution.status == SiteStatus::Solved)
        .map(|s| s.solution.clone());

    let region = region_profile(&solves);
    let certificate = certificate(&solves, n_identifiable, n_solved);
    let maps = CouplingMaps {
        schema: SCHEMA_COUPLING_MAPS.to_string(),
        run: ctx.run.to_string(),
        model: problem.model.id.clone(),
        objective: primary.clone(),
        basis: "row-major dim_b×dim_g in the whitened PCA basis; d_proj = b_proj @ W".to_string(),
        maps: solves
            .iter()
            .map(|solve| SiteMap {
                small_layer: solve.solution.small_layer,
                big_tap: solve.solution.big_tap,
                block: solve.solution.block.clone(),
                dim_b: problem.sites[0].blocks[0].dim_b,
                dim_g: problem.sites[0].blocks[0].dim_g,
                status: solve.solution.status,
                path_binding: solve
                    .solution
                    .path
                    .as_ref()
                    .map(|p| p.binding)
                    .unwrap_or(false),
                operator: solve.operator.clone(),
            })
            .collect(),
        evidence: vec![
            format!("solution:sites={n_sites}"),
            format!(
                "operator:basis=whitened_pca; dim_b={} dim_g={}",
                problem.sites[0].blocks[0].dim_b, problem.sites[0].blocks[0].dim_g
            ),
            "operator:requires Phi/Psi/mu_b from the measurement to restore weights".to_string(),
        ],
        created_at: ctx.created_at.to_string(),
    };
    let sites: Vec<SiteSolution> = solves.into_iter().map(|s| s.solution).collect();

    let mut evidence = vec![
        format!("problem:sites={n_sites}"),
        format!(
            "problem:positions_per_site={}",
            problem.sites[0].blocks[0].positions
        ),
        format!("null:permutations={}", problem.null.permutations),
        format!("ridge:lambda_rel={}", problem.ridge.lambda_rel),
        format!("rank:budget={}", problem.rank.budget),
        format!("primary_objective={primary}"),
        format!("identifiable={n_identifiable} solved={n_solved} sites={n_sites}"),
    ];
    if let Some(item) = &best {
        evidence.push(format!(
            "best:layer={} tap={} gain={:.6} capture={:.6} required_rank={} displacement_ratio={:.6}",
            item.small_layer,
            item.big_tap,
            item.effective_gain,
            item.capture,
            item.required_rank,
            item.displacement_ratio
        ));
    }
    evidence.push(format!("certificate:{}", certificate.statement));

    Ok((
        CouplingSolution {
            schema: SCHEMA_COUPLING_SOLUTION.to_string(),
            run: ctx.run.to_string(),
            model: problem.model.id.clone(),
            corpus: problem.corpus.id.clone(),
            skeleton: problem.model.skeleton.clone(),
            assumptions: CouplingAssumptions {
                objective: primary,
                n_objectives: problem.objectives.len(),
                lambda_rel: problem.ridge.lambda_rel,
                rank_budget: problem.rank.budget,
                gain_rule: problem.rank.gain_rule,
                null_permutations: problem.null.permutations,
                null_seed: problem.null.seed,
                basis: "same-position static linear map; centered; ridge-whitened; truncated PCA"
                    .to_string(),
            },
            sites,
            best,
            region,
            certificate,
            missing_measurements: missing_measurements(problem),
            evidence,
            why: why(problem),
            created_at: ctx.created_at.to_string(),
        },
        maps,
    ))
}

fn missing_measurements(problem: &CouplingProblem) -> Vec<String> {
    let mut out = vec![
        "query_conditioned_selectivity: 本契约只解同位置静态线性映射；跨位置读取与内容选择需第二级测量"
            .to_string(),
        "operator_export: W 在降维基内求解，还原成权重需导出 Φ/Ψ 与 W 本体".to_string(),
    ];
    let truncated = problem.sites.iter().any(|site| {
        site.blocks.iter().any(|block| {
            block.b_energy_frac < 0.9 || block.objectives.iter().any(|obj| obj.d_energy_frac < 0.9)
        })
    });
    if truncated {
        out.push(
            "truncation_bound: 有降维基保留能量 < 0.9，capture/gain 是下界而不是精确值".to_string(),
        );
    }
    if problem.corpus.split == "train" {
        out.push("holdout_replication: 只在 train 位置测量，未在 holdout 复算".to_string());
    }
    out
}

fn why(problem: &CouplingProblem) -> Vec<String> {
    vec![
        "位置不是候选表：每个 (small_layer,big_tap) 格点都解出各自的最优线性算子，剖面是计算结果"
            .to_string(),
        format!(
            "增益 E[dᵀW*b] 由岭正规方程 W*=(cov_bb+λI)⁻¹cov_bd 解出；λ=λ_rel·tr(cov_bb)/dim_b，λ_rel={}",
            problem.ridge.lambda_rel
        ),
        "判定全部对照置换零分布（5% 分位），没有写死容量/路径阈值".to_string(),
        "路径约束用闭式投影满足：W_c=W*+μΣ⁻¹cov_bp，代价直接报为 gain−gain_c".to_string(),
        "降维截断只会低估捕获率；未测项写进 missing_measurements，不冒充结论".to_string(),
    ]
}

fn solve_block(
    problem: &CouplingProblem,
    site: &SiteProblem,
    block: &SiteBlock,
    primary: &str,
) -> Result<BlockSolve, String> {
    let kb = block.dim_b;
    let kg = block.dim_g;
    let cov_bb = flatten(&block.cov_bb);
    let trace: f64 = (0..kb).map(|i| cov_bb[i * kb + i]).sum();
    if !(trace.is_finite() && trace > 0.0) {
        return Err(format!(
            "格点 ({},{}) 的 cov_bb 迹非正：{}",
            site.small_layer, site.big_tap, trace
        ));
    }
    let lambda = problem.ridge.lambda_rel * trace / kb as f64;
    let mut sigma = cov_bb.clone();
    for i in 0..kb {
        sigma[i * kb + i] += lambda;
    }
    let (eigvals, eigvecs) = sym_eigen(&sigma, kb)?;
    if let Some(bad) = eigvals.iter().find(|v| !v.is_finite() || **v <= 0.0) {
        return Err(format!(
            "格点 ({},{}) 的 Σ 非正定（最小特征值 {}）",
            site.small_layer, site.big_tap, bad
        ));
    }
    let mut inv_sqrt = vec![0.0; kb * kb];
    let mut inv = vec![0.0; kb * kb];
    for k in 0..kb {
        let lam = eigvals[k];
        for i in 0..kb {
            let vi = eigvecs[i * kb + k];
            for j in 0..kb {
                let outer = vi * eigvecs[j * kb + k];
                inv_sqrt[i * kb + j] += outer / lam.sqrt();
                inv[i * kb + j] += outer / lam;
            }
        }
    }

    let primary_stats = block
        .objectives
        .iter()
        .find(|item| item.id == primary)
        .ok_or_else(|| {
            format!(
                "格点 ({},{}) 缺主目标 {primary} 的统计量",
                site.small_layer, site.big_tap
            )
        })?;

    let mut objective_capture = BTreeMap::new();
    for item in &block.objectives {
        if item.id == primary {
            continue;
        }
        let gain = objective_gain(&inv_sqrt, item, kb, kg)?;
        objective_capture.insert(item.id.clone(), ratio(gain, item.d_norm2));
    }

    let (gain, m, sv, w_fro) = full_gain(&inv_sqrt, &inv, primary_stats, kb, kg)?;
    let match_tol = 1e-6 * gain.abs() + 1e-9;
    if (gain - primary_stats.gain_measured).abs() > match_tol {
        return Err(format!(
            "格点 ({},{}) 的增益复算 {gain:.9} 与测量侧 {} 不一致（容差 {match_tol:.3e}）",
            site.small_layer, site.big_tap, primary_stats.gain_measured
        ));
    }
    let capture = ratio(gain, primary_stats.d_norm2);
    if capture > 1.01 {
        return Err(format!(
            "格点 ({},{}) 的 capture={capture:.6} > 1：测量口径不一致",
            site.small_layer, site.big_tap
        ));
    }
    let null = NullBand::new(&primary_stats.null_gain)?;
    let q95 = null.q95;
    let spectrum: Vec<f64> = sv.iter().take(8).copied().collect();
    let spectrum_gain_share = if gain > 0.0 {
        sv.iter().take(8).map(|s| s * s / gain).collect()
    } else {
        vec![0.0; spectrum.len()]
    };
    let capture_at_budget = ratio(
        gain_at_budget(&sv, problem.rank.budget),
        primary_stats.d_norm2,
    );
    let required_rank = required_rank(&sv, gain, problem.rank.gain_rule);

    let displacement_sq = gain - lambda * w_fro * w_fro;
    if displacement_sq < -1e-6 * gain.abs().max(1e-9) {
        return Err(format!(
            "格点 ({},{}) 的位移平方为负（{displacement_sq:.3e}）：Σ 与增益不自洽",
            site.small_layer, site.big_tap
        ));
    }
    let displacement_ratio = relative_displacement(
        displacement_sq.max(0.0),
        block.h_rms,
        problem.model.small_hidden,
    );

    let path_work = match constraint_for(problem, block) {
        Some((_spec, stats)) => Some(solve_path(
            stats,
            &inv_sqrt,
            &inv,
            &m,
            gain,
            w_fro,
            lambda,
            primary_stats.d_norm2,
            block.h_rms,
            problem.model.small_hidden,
            kb,
            kg,
        )?),
        None => None,
    };

    // 可执行算子：约束生效时用投影后的白化算子，否则用 W* 的白化形式。
    // 两者都乘 Σ^{-1/2} 回到“投影坐标 → 投影坐标”的线性映射。
    let m_final = path_work
        .as_ref()
        .map(|work| work.m_after.as_slice())
        .unwrap_or(m.as_slice());
    let operator = matmul(&inv_sqrt, kb, kb, m_final, kg);

    let (effective_gain, effective_gain_at_budget) = match &path_work {
        Some(work) if work.report.binding => {
            // m_after 已在白化空间；再乘 Σ^{-1/2} 会把白化谱重复计入。
            let sv_after = singular_values(&work.m_after, kb, kg)?;
            (
                work.report.gain_after,
                gain_at_budget(&sv_after, problem.rank.budget),
            )
        }
        _ => (gain, gain_at_budget(&sv, problem.rank.budget)),
    };

    let status = if gain <= q95 {
        SiteStatus::NotIdentifiable
    } else if effective_gain <= q95 {
        SiteStatus::PathConflict
    } else if effective_gain_at_budget <= q95 {
        SiteStatus::RankLimited
    } else {
        SiteStatus::Solved
    };

    Ok(BlockSolve {
        solution: SiteSolution {
            small_layer: site.small_layer,
            big_tap: site.big_tap,
            block: block.block.clone(),
            gain,
            capture,
            null_gain_mean: null.mean,
            null_gain_q95: q95,
            null_gain_sd: null.sd,
            null_z: null.z(gain),
            capture_null_q95: ratio(q95, primary_stats.d_norm2),
            spectrum,
            spectrum_gain_share,
            capture_at_budget,
            required_rank,
            displacement_ratio,
            map_fro: w_fro,
            path: path_work.map(|work| work.report),
            objective_capture,
            effective_gain,
            effective_gain_at_budget,
            status,
        },
        identifiable: gain > q95,
        operator,
    })
}

struct PathWork {
    report: PathReport,
    /// 约束后的白化算子（供有效谱重算）。
    m_after: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn solve_path(
    stats: &ConstraintStats,
    inv_sqrt: &[f64],
    inv: &[f64],
    m: &[f64],
    gain: f64,
    w_fro: f64,
    lambda: f64,
    d_norm2: f64,
    h_rms: f64,
    small_hidden: usize,
    kb: usize,
    kg: usize,
) -> Result<PathWork, String> {
    let cov_bp = flatten(&stats.cov_bp);
    let m_p = matmul(inv_sqrt, kb, kb, &cov_bp, kg);
    let margin: f64 = m.iter().zip(m_p.iter()).map(|(a, b)| a * b).sum();
    let denom: f64 = m_p.iter().map(|v| v * v).sum();
    let null_q05 = quantile(&stats.null_margin, 0.05)?;
    let controllable = denom > 0.0;
    let binding = margin < 0.0 && margin < null_q05;

    if binding && controllable {
        let mu = -margin / denom;
        let gain_after = gain + mu * margin;
        let m_after: Vec<f64> = m
            .iter()
            .zip(m_p.iter())
            .map(|(base, p)| base + mu * p)
            .collect();
        // ‖W_c‖²_F = ‖W*‖² + 2μ⟨W*,Σ⁻¹C_bp⟩ + μ²‖Σ⁻¹C_bp‖²，⟨W*,Σ⁻¹C_bp⟩=margin。
        let w_p = matmul(inv, kb, kb, &cov_bp, kg);
        let w_p_fro_sq: f64 = w_p.iter().map(|v| v * v).sum();
        let w_after_sq = w_fro * w_fro + 2.0 * mu * margin + mu * mu * w_p_fro_sq;
        let disp_after = (gain_after - lambda * w_after_sq).max(0.0);
        Ok(PathWork {
            report: PathReport {
                constraint: stats.id.clone(),
                margin,
                null_margin_q05: null_q05,
                binding,
                controllable,
                margin_after: 0.0,
                gain_after,
                capture_after: ratio(gain_after, d_norm2),
                displacement_ratio_after: relative_displacement(disp_after, h_rms, small_hidden),
                cost_of_feasibility: gain - gain_after,
            },
            m_after,
        })
    } else {
        Ok(PathWork {
            report: PathReport {
                constraint: stats.id.clone(),
                margin,
                null_margin_q05: null_q05,
                binding,
                controllable,
                margin_after: margin,
                gain_after: if binding { 0.0 } else { gain },
                capture_after: if binding { 0.0 } else { ratio(gain, d_norm2) },
                displacement_ratio_after: if binding {
                    0.0
                } else {
                    relative_displacement(
                        (gain - lambda * w_fro * w_fro).max(0.0),
                        h_rms,
                        small_hidden,
                    )
                },
                cost_of_feasibility: if binding { gain } else { 0.0 },
            },
            m_after: m.to_vec(),
        })
    }
}

fn relative_displacement(displacement_sq: f64, h_rms: f64, small_hidden: usize) -> f64 {
    if h_rms > 0.0 && small_hidden > 0 {
        (displacement_sq / small_hidden as f64).sqrt() / h_rms
    } else {
        0.0
    }
}

/// 未约束增益：`gain=‖Σ^{-1/2}cov_bd‖²_F`，同时返回白化算子、奇异值与 `‖W*‖_F`。
fn full_gain(
    inv_sqrt: &[f64],
    inv: &[f64],
    stats: &ObjectiveStats,
    kb: usize,
    kg: usize,
) -> Result<(f64, Vec<f64>, Vec<f64>, f64), String> {
    let cov = flatten(&stats.cov_bd);
    let m = matmul(inv_sqrt, kb, kb, &cov, kg);
    let sv = singular_values(&m, kb, kg)?;
    let gain: f64 = sv.iter().map(|s| s * s).sum();
    let w = matmul(inv, kb, kb, &cov, kg);
    let fro = w.iter().map(|v| v * v).sum::<f64>().sqrt();
    Ok((gain, m, sv, fro))
}

fn objective_gain(
    inv_sqrt: &[f64],
    stats: &ObjectiveStats,
    kb: usize,
    kg: usize,
) -> Result<f64, String> {
    let cov = flatten(&stats.cov_bd);
    let m = matmul(inv_sqrt, kb, kb, &cov, kg);
    let sv = singular_values(&m, kb, kg)?;
    Ok(sv.iter().map(|s| s * s).sum())
}

fn gain_at_budget(sv: &[f64], budget: usize) -> f64 {
    sv.iter().take(budget.min(sv.len())).map(|s| s * s).sum()
}

fn required_rank(sv: &[f64], gain: f64, rule: f64) -> usize {
    if !gain.is_finite() || gain <= 0.0 {
        return 0;
    }
    let target = rule * gain;
    let mut acc = 0.0;
    for (i, s) in sv.iter().enumerate() {
        acc += s * s;
        if acc >= target {
            return i + 1;
        }
    }
    sv.len()
}

fn constraint_for<'a>(
    problem: &'a CouplingProblem,
    block: &'a SiteBlock,
) -> Option<(&'a ConstraintSpec, &'a ConstraintStats)> {
    problem.constraints.iter().find_map(|spec| {
        block
            .constraints
            .iter()
            .find(|stats| stats.id == spec.id)
            .map(|stats| (spec, stats))
    })
}

struct NullBand {
    mean: f64,
    sd: f64,
    q95: f64,
}

impl NullBand {
    fn new(samples: &[f64]) -> Result<Self, String> {
        if samples.is_empty() {
            return Err("置换零分布为空".to_string());
        }
        let n = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / n;
        let var = samples.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        Ok(Self {
            mean,
            sd: var.sqrt(),
            q95: quantile(samples, 0.95)?,
        })
    }

    fn z(&self, value: f64) -> f64 {
        if self.sd > 0.0 {
            (value - self.mean) / self.sd
        } else {
            0.0
        }
    }
}

/// 最近秩分位数：`idx = ceil(p·n) − 1`，夹在 `[0, n−1]`。
fn quantile(samples: &[f64], p: f64) -> Result<f64, String> {
    if samples.is_empty() || !samples.iter().all(|v| v.is_finite()) {
        return Err("分位数样本为空或含非有限值".to_string());
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let p = p.clamp(0.0, 1.0);
    let idx = ((p * sorted.len() as f64).ceil() as isize - 1).clamp(0, sorted.len() as isize - 1);
    Ok(sorted[idx as usize])
}

fn ratio(num: f64, den: f64) -> f64 {
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

fn flatten(rows: &[Vec<f64>]) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len() * rows.first().map_or(0, Vec::len));
    for row in rows {
        out.extend_from_slice(row);
    }
    out
}

fn region_profile(solves: &[BlockSolve]) -> RegionProfile {
    let mut layers: BTreeMap<usize, LayerProfile> = BTreeMap::new();
    let mut taps: BTreeMap<usize, TapProfile> = BTreeMap::new();
    for item in solves {
        let s = &item.solution;
        let entry = layers.entry(s.small_layer).or_insert(LayerProfile {
            small_layer: s.small_layer,
            best_gain: f64::NEG_INFINITY,
            best_big_tap: s.big_tap,
            best_capture: s.capture,
        });
        if s.effective_gain_at_budget > entry.best_gain {
            entry.best_gain = s.effective_gain_at_budget;
            entry.best_big_tap = s.big_tap;
            entry.best_capture = s.capture;
        }
        let entry = taps.entry(s.big_tap).or_insert(TapProfile {
            big_tap: s.big_tap,
            best_gain: f64::NEG_INFINITY,
            best_small_layer: s.small_layer,
            best_capture: s.capture,
        });
        if s.effective_gain_at_budget > entry.best_gain {
            entry.best_gain = s.effective_gain_at_budget;
            entry.best_small_layer = s.small_layer;
            entry.best_capture = s.capture;
        }
    }
    let mut layer_rows: Vec<LayerProfile> = layers.into_values().collect();
    layer_rows.sort_by(|a, b| {
        b.best_gain
            .partial_cmp(&a.best_gain)
            .unwrap_or(Ordering::Equal)
    });
    let mut tap_rows: Vec<TapProfile> = taps.into_values().collect();
    tap_rows.sort_by(|a, b| {
        b.best_gain
            .partial_cmp(&a.best_gain)
            .unwrap_or(Ordering::Equal)
    });
    RegionProfile {
        best_small_layer: layer_rows.first().map(|row| row.small_layer),
        best_big_tap: tap_rows.first().map(|row| row.big_tap),
        layers: layer_rows,
        taps: tap_rows,
    }
}

fn certificate(solves: &[BlockSolve], n_identifiable: usize, n_solved: usize) -> Certificate {
    let n_sites = solves.len();
    let witness = solves
        .iter()
        .max_by(|a, b| {
            a.solution
                .gain
                .partial_cmp(&b.solution.gain)
                .unwrap_or(Ordering::Equal)
        })
        .map(|item| SiteKey {
            small_layer: item.solution.small_layer,
            big_tap: item.solution.big_tap,
            block: item.solution.block.clone(),
        });
    let (kind, statement) = if n_sites == 0 {
        (
            CertificateKind::NoSites,
            "没有格点：输入没有求解域。".to_string(),
        )
    } else if n_solved > 0 {
        (
            CertificateKind::Feasible,
            format!(
                "{n_solved}/{n_sites} 个格点在置换零分布之外且路径可行；可解格点集合构成解，不是候选表命中。"
            ),
        )
    } else if n_identifiable > 0 {
        let n_path = solves
            .iter()
            .filter(|s| s.solution.status == SiteStatus::PathConflict)
            .count();
        if n_path > 0 {
            (
                CertificateKind::PathConflictAll,
                format!(
                    "{n_identifiable}/{n_sites} 个格点有超出零分布的目标增益，但 {n_path} 个满足路径约束后不再可辨识：目标与轨迹在该对象上不可同时满足。"
                ),
            )
        } else {
            (
                CertificateKind::RankLimitedAll,
                format!(
                    "{n_identifiable}/{n_sites} 个格点有超出零分布的目标增益，但在秩预算内达不到零分布之外：需要更高秩或不同的连接形态。"
                ),
            )
        }
    } else {
        (
            CertificateKind::NotIdentifiable,
            format!(
                "全部 {n_sites} 个格点的增益都落在置换零分布内：大塔 hidden 在该口径下不能预测目标下降方向。"
            ),
        )
    };
    Certificate {
        kind,
        statement,
        witness,
        n_sites,
        n_identifiable,
        n_solved,
    }
}
