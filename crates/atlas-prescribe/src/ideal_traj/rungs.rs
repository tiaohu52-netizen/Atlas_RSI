//! R0–R5 分档读数与判别力校准。
//!
//! 每个档位报一个**统计量**，不是一个分数的阈值：
//! - R0 token：观测 token 是否落在模型 top-k 候选集（集合值 C 的模型侧下界代理；
//!   缺 top-k 位时回退到 top-1，并显式记 `set_valued_topk_hit` 为缺测）；
//! - R1 support：观测 token 是否被训练集上下文支持（零训练，只读流）；
//! - R2 segment：逐章最长连续命中段占目标长度（需要 probe 命中位）；
//! - R3 semantic：缺嵌入测量，`missing`；
//! - R4 morphology：缺解码表面文本，`missing`；
//! - R5 factual：低频（训练集频次 = 1）位置的命中率（需要 probe 命中位）。
//!
//! 判别力 = `(理想值 − 基座值) / 基座章间标准差`；低于 manifest 阈值即 `dropped`。
//! 缺测量时 `base_value` / `distance` 为 null，不补默认值。
//!
//! 逐位置读数按「章均值再取均值」汇总；`audit` 复用同一套分组函数，
//! 保证 t=0 参照和训练后时间序列是同一个口径。

use std::collections::BTreeMap;

use crate::probe::ProbeArtifact;
use crate::stats::{bootstrap_mean_interval, mean, stddev};

use super::acceptable::PositionSupport;
use super::types::{TrajCalibration, TrajRung, TRAJ_BOOTSTRAP_SEED};

/// 档位计算输入。
pub(crate) struct RungInput<'a> {
    /// 逐位置支持信息。
    pub rows: &'a [PositionSupport],
    /// 留出章数。
    pub holdout_chapters: usize,
    /// 可选 probe；没有命中位时 R0/R2/R5 为 missing。
    pub probe: Option<&'a ProbeArtifact>,
    /// bootstrap 次数。
    pub bootstrap_resamples: usize,
    /// 最小效应量。
    pub min_separation: f64,
}

/// 计算全部分档与校准汇总。
pub(crate) fn build(input: &RungInput<'_>) -> (Vec<TrajRung>, TrajCalibration) {
    let hits = input
        .probe
        .and_then(|probe| parse_hits(probe, input.rows.len()).ok());
    // 集合值 top-k：取最宽的一档（k 最大）作为模型侧 C 下界；缺测为 None。
    let top_k = input.probe.and_then(|probe| {
        let rows = probe.eval.holdout_hits_at_k.as_ref()?;
        let bits = parse_bits(rows.last()?, input.rows.len(), "probe holdout_hits_at_k").ok()?;
        Some((rows.len(), bits))
    });
    let rungs = vec![
        r0(
            input,
            hits.as_deref(),
            top_k.as_ref().map(|(k, bits)| (*k, bits.as_slice())),
        ),
        r1(input),
        r2(input, hits.as_deref()),
        missing_rung(
            "R3",
            "semantic_cluster_hit",
            "semantic",
            "embedding_probe",
            "需要留出位置的嵌入簇/蕴含测量；当前产物不含模型激活嵌入",
        ),
        missing_rung(
            "R4",
            "morphology_alignment",
            "morphology",
            "decoded_surface_text",
            "需要解码后的表面文本做长度对齐；当前 token 流不含表面字符串",
        ),
        r5(input, hits.as_deref()),
    ];

    let calibration = summarize(&rungs, input.min_separation);
    (rungs, calibration)
}

/// 从任意一组逐位置命中位计算某档位的**逐章分组**。
///
/// `ideal_traj` 的 t=0 参照与 `audit` 的逐步读数必须共用同一口径：
/// 档位只改变分组方式（逐章命中率 / 最长连续段 / 低频子集），
/// 汇总一律是「章均值再取均值」（macro-by-chapter）。
/// `R1` 不看命中位，只读流侧支持；`R3`/`R4` 没有测量，返回 `None`。
pub(crate) fn chapter_groups(
    rung: &str,
    rows: &[PositionSupport],
    holdout_chapters: usize,
    hits: Option<&[u8]>,
) -> Option<Vec<Vec<f64>>> {
    match rung {
        "R0" => {
            let hits = hits?;
            Some(group_by_chapter(rows, holdout_chapters, |idx| {
                hits.get(idx).copied().unwrap_or(0) as f64
            }))
        }
        "R1" => Some(group_by_chapter(rows, holdout_chapters, |idx| {
            if rows[idx].context_supported {
                1.0
            } else {
                0.0
            }
        })),
        "R2" => per_chapter_longest_runs(rows, holdout_chapters, hits?),
        "R5" => {
            let hits = hits?;
            let groups = freq_one_groups(rows, hits);
            if groups.is_empty() {
                None
            } else {
                Some(groups)
            }
        }
        _ => None,
    }
}

/// 档位读数：先按章求均值，再对章均值取均值。
pub(crate) fn rung_reading(groups: &[Vec<f64>]) -> Option<f64> {
    let chapter_means: Vec<f64> = groups
        .iter()
        .filter(|values| !values.is_empty())
        .map(|values| mean(values))
        .collect();
    if chapter_means.is_empty() {
        None
    } else {
        Some(mean(&chapter_means))
    }
}

fn r0(input: &RungInput<'_>, hits: Option<&[u8]>, top_k: Option<(usize, &[u8])>) -> TrajRung {
    let (groups, statistic, source, missing, note) = match top_k {
        Some((k, bits)) => (
            chapter_groups("R0", input.rows, input.holdout_chapters, Some(bits)),
            "token_set_hit_at_k",
            "probe_holdout_hits_at_k",
            vec!["target_set_c_hit".to_string()],
            format!(
                "观测 token 是否落在模型 top-{k} 候选集；p(y*|x)>0 类集合值 C 的模型侧下界代理，不是 C 本身"
            ),
        ),
        None => (
            chapter_groups("R0", input.rows, input.holdout_chapters, hits),
            "token_top1_hit",
            "probe_holdout_hits",
            vec!["set_valued_topk_hit".to_string()],
            "probe 缺逐位置 top-k：只能用 top-1 是否等于观测 token 作为 C 命中的下界代理"
                .to_string(),
        ),
    };
    let Some(groups) = groups else {
        return missing_from_probe("R0", "token_top1_hit", "token");
    };
    let mut rung = measured_rung(
        "R0",
        statistic,
        "token",
        "proxy",
        source,
        input.rows.len() as u64,
        &groups,
        input.bootstrap_resamples,
        TRAJ_BOOTSTRAP_SEED + 1,
        input.min_separation,
    );
    rung.missing_measurements = missing;
    rung.note = note;
    rung
}

fn r1(input: &RungInput<'_>) -> TrajRung {
    let Some(groups) = chapter_groups("R1", input.rows, input.holdout_chapters, None) else {
        return missing_from_probe("R1", "context_supported_rate", "support");
    };
    let mut rung = measured_rung(
        "R1",
        "context_supported_rate",
        "support",
        "measured",
        "stream",
        input.rows.len() as u64,
        &groups,
        input.bootstrap_resamples,
        TRAJ_BOOTSTRAP_SEED + 2,
        input.min_separation,
    );
    rung.note =
        "零训练读数：观测 token 是否被最长可用训练集上下文支持；不含强制加入 C 的观测 token"
            .to_string();
    rung
}

fn r2(input: &RungInput<'_>, hits: Option<&[u8]>) -> TrajRung {
    let Some(groups) = chapter_groups("R2", input.rows, input.holdout_chapters, hits) else {
        return missing_from_probe("R2", "longest_hit_run_fraction", "segment");
    };
    let mut rung = measured_rung(
        "R2",
        "longest_hit_run_fraction",
        "segment",
        "proxy",
        "probe_holdout_hits",
        groups.len() as u64,
        &groups,
        input.bootstrap_resamples,
        TRAJ_BOOTSTRAP_SEED + 3,
        input.min_separation,
    );
    rung.missing_measurements = vec!["self_path_run_measurement".to_string()];
    rung.note = "从 R0 的 top-1 命中位算逐章最长连续段；理想轨迹的段覆盖整章。真自轨迹采样尚未测量"
        .to_string();
    rung
}

fn r5(input: &RungInput<'_>, hits: Option<&[u8]>) -> TrajRung {
    let Some(hits) = hits else {
        return missing_from_probe("R5", "freq_1_hit_rate", "factual");
    };
    let Some(groups) = chapter_groups("R5", input.rows, input.holdout_chapters, Some(hits)) else {
        return TrajRung {
            rung: "R5".to_string(),
            statistic: "freq_1_hit_rate".to_string(),
            axis: "factual".to_string(),
            status: "missing".to_string(),
            source: "probe_holdout_hits".to_string(),
            n_positions: 0,
            ideal_value: 1.0,
            base_value: None,
            distance: None,
            sd: None,
            separation: None,
            discriminates: None,
            bootstrap: None,
            missing_measurements: vec!["freq_1_positions".to_string()],
            note: "留出集没有训练集频次恰为 1 的目标 token：R5 无定义".to_string(),
        };
    };
    let n_positions = input.rows.iter().filter(|row| row.token_count == 1).count() as u64;
    let mut rung = measured_rung(
        "R5",
        "freq_1_hit_rate",
        "factual",
        "proxy",
        "probe_holdout_hits",
        n_positions,
        &groups,
        input.bootstrap_resamples,
        TRAJ_BOOTSTRAP_SEED + 5,
        input.min_separation,
    );
    rung.missing_measurements = vec!["set_valued_topk_hit".to_string()];
    rung.note =
        "低频事实轴：训练集频次 = 1 的位置上的 top-1 命中；仍是集合命中的下界代理".to_string();
    rung
}

#[allow(clippy::too_many_arguments)]
fn measured_rung(
    rung: &str,
    statistic: &str,
    axis: &str,
    status: &str,
    source: &str,
    n_positions: u64,
    groups: &[Vec<f64>],
    bootstrap_resamples: usize,
    seed: u64,
    min_separation: f64,
) -> TrajRung {
    let chapter_means: Vec<f64> = groups
        .iter()
        .filter(|values| !values.is_empty())
        .map(|values| mean(values))
        .collect();
    let base = mean(&chapter_means);
    let sd = stddev(&chapter_means);
    let distance = 1.0 - base;
    let separation = if sd > 1e-12 {
        Some(distance / sd)
    } else {
        None
    };
    let discriminates = Some(match separation {
        Some(value) => value >= min_separation,
        None => distance > 1e-12,
    });
    let status = if discriminates == Some(false) {
        "dropped".to_string()
    } else {
        status.to_string()
    };
    TrajRung {
        rung: rung.to_string(),
        statistic: statistic.to_string(),
        axis: axis.to_string(),
        status,
        source: source.to_string(),
        n_positions,
        ideal_value: 1.0,
        base_value: Some(base),
        distance: Some(distance),
        sd: Some(sd),
        separation,
        discriminates,
        bootstrap: Some(bootstrap_mean_interval(
            &chapter_means,
            bootstrap_resamples,
            seed,
        )),
        missing_measurements: Vec::new(),
        note: String::new(),
    }
}

fn missing_rung(rung: &str, statistic: &str, axis: &str, missing: &str, note: &str) -> TrajRung {
    TrajRung {
        rung: rung.to_string(),
        statistic: statistic.to_string(),
        axis: axis.to_string(),
        status: "missing".to_string(),
        source: "none".to_string(),
        n_positions: 0,
        ideal_value: 1.0,
        base_value: None,
        distance: None,
        sd: None,
        separation: None,
        discriminates: None,
        bootstrap: None,
        missing_measurements: vec![missing.to_string()],
        note: note.to_string(),
    }
}

fn missing_from_probe(rung: &str, statistic: &str, axis: &str) -> TrajRung {
    missing_rung(
        rung,
        statistic,
        axis,
        "probe_holdout_hits",
        "没有 atlas.probe/1 的逐 token 命中位：该档无法读数",
    )
}

fn summarize(rungs: &[TrajRung], min_separation: f64) -> TrajCalibration {
    let count = |status: &str| rungs.iter().filter(|rung| rung.status == status).count();
    TrajCalibration {
        method: "effect_size_vs_ideal".to_string(),
        min_separation,
        measured: count("measured"),
        proxy: count("proxy"),
        dropped: count("dropped"),
        missing: count("missing"),
        note: "判别力 = (1 − base) / 基座章间标准差；低于阈值或方差为 0 且距离为 0 的档被删掉"
            .to_string(),
    }
}

/// 解析命中位；长度必须与目标位置数一致。
pub(crate) fn parse_hits(probe: &ProbeArtifact, expected: usize) -> Result<Vec<u8>, String> {
    parse_bits(&probe.eval.holdout_hits, expected, "probe holdout_hits")
}

/// 解析任意 0/1 位串；长度必须与目标位置数一致。
pub(crate) fn parse_bits(raw: &str, expected: usize, label: &str) -> Result<Vec<u8>, String> {
    if raw.len() != expected {
        return Err(format!(
            "{label} 长度 {} != 目标位置数 {expected}",
            raw.len()
        ));
    }
    raw.as_bytes()
        .iter()
        .map(|byte| match byte {
            b'0' => Ok(0),
            b'1' => Ok(1),
            other => Err(format!("{label} 含非法字节 {}", *other as char)),
        })
        .collect()
}

/// 逐章最长连续命中段 / 该章目标数；行顺序必须按章连续。
fn per_chapter_longest_runs(
    rows: &[PositionSupport],
    holdout_chapters: usize,
    hits: &[u8],
) -> Option<Vec<Vec<f64>>> {
    let mut groups = Vec::new();
    let mut offset = 0usize;
    for chapter in 0..holdout_chapters {
        let n = rows.iter().filter(|row| row.chapter == chapter).count();
        if n == 0 {
            continue;
        }
        let slice = hits.get(offset..offset + n)?;
        offset += n;
        groups.push(vec![longest_run(slice) as f64 / n as f64]);
    }
    Some(groups)
}

/// R5 的低频子集：只保留训练集 unigram 频次恰为 1 的位置，按章分组。
fn freq_one_groups(rows: &[PositionSupport], hits: &[u8]) -> Vec<Vec<f64>> {
    let mut by_chapter: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for (idx, row) in rows.iter().enumerate() {
        if row.token_count == 1 {
            by_chapter
                .entry(row.chapter)
                .or_default()
                .push(hits.get(idx).copied().unwrap_or(0) as f64);
        }
    }
    by_chapter.into_values().collect()
}

/// 按章分组；`value(idx)` 返回该位置的值。
fn group_by_chapter<F>(rows: &[PositionSupport], holdout_chapters: usize, value: F) -> Vec<Vec<f64>>
where
    F: Fn(usize) -> f64,
{
    let mut groups: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for chapter in 0..holdout_chapters {
        groups.entry(chapter).or_default();
    }
    for (idx, row) in rows.iter().enumerate() {
        groups.entry(row.chapter).or_default().push(value(idx));
    }
    groups.into_values().collect()
}

/// 最长连续 1 的长度。
fn longest_run(bits: &[u8]) -> usize {
    let mut best = 0usize;
    let mut current = 0usize;
    for &bit in bits {
        if bit == 1 {
            current += 1;
            best = best.max(current);
        } else {
            current = 0;
        }
    }
    best
}
