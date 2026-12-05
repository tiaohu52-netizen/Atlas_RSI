//! 分档需求与覆盖缺口。
//!
//! 需求向量只来自探针命中位与语料画像：它描述「任务在每一档上要求什么」，
//! 不是某个方法预计能改变多少。把需求和方法效应混在一张表里，
//! 会让 profile 对齐变成自证。

use std::collections::BTreeMap;

use crate::plan::Objective;
use crate::probe::{ChapterEval, ProbeArtifact};
use crate::profile::CorpusProfile;

use super::MEASURED_RUNGS;

/// 分档需求（0–1），全部来自探针/画像。
#[derive(Debug, Clone)]
pub struct RungNeeds {
    /// R0：集合值（最宽 top-k）错 token 比例；缺 top-k 时回退 top-1。
    pub r0: f64,
    /// R1：留出 4-gram 未见比例；画像缺 4-gram 覆盖率时为 None。
    pub r1: Option<f64>,
    /// R2：连续命中段过短。
    pub r2: f64,
    /// R5：训练集未覆盖 token 比例；画像缺 1-gram 覆盖率时为 None。
    pub r5: Option<f64>,
}

impl RungNeeds {
    /// 从探针 + 画像计算。
    pub fn compute(probe: &ProbeArtifact, profile: &CorpusProfile) -> Self {
        let r0 = set_need(
            probe.eval.holdout_hits_at_k.as_ref(),
            &probe.eval.per_chapter,
        )
        .unwrap_or_else(|| (1.0 - probe.eval.baseline_hit).clamp(0.0, 1.0));
        let cov4 = coverage(profile, "4");
        let cov1 = coverage(profile, "1");
        // 连续命中段的平均长度除以 8：8 个 token 是预注册的「一段」长度。
        let mean_run = mean_hit_run(&probe.eval.holdout_hits, &probe.eval.per_chapter);
        let r2 = (1.0 - mean_run / 8.0).clamp(0.0, 1.0);
        RungNeeds {
            r0,
            r1: cov4.map(|value| 1.0 - value),
            r2,
            r5: cov1.map(|value| 1.0 - value),
        }
    }

    /// 按档位名取值；未测档位返回 None。
    pub fn get(&self, rung: &str) -> Option<f64> {
        match rung {
            "R0" => Some(self.r0),
            "R1" => self.r1,
            "R2" => Some(self.r2),
            "R5" => self.r5,
            _ => None,
        }
    }

    /// 已测档位的向量。
    pub fn measured_map(&self) -> BTreeMap<String, f64> {
        MEASURED_RUNGS
            .iter()
            .filter_map(|r| self.get(r).map(|value| (r.to_string(), value)))
            .collect()
    }
}

/// R0 的集合值需求：1 − 最宽 top-k 的按章命中率。
///
/// top-k 是模型候选集，不是任务的可接受集合 C；用它算需求比 top-1 更接近
/// 「模型是否至少把正确 token 放进候选」，缺测时调用方必须显式回退 top-1。
fn set_need(rows: Option<&Vec<String>>, chapters: &[ChapterEval]) -> Option<f64> {
    let bits = rows?.last()?;
    let mut offset = 0usize;
    let mut means = Vec::new();
    for chapter in chapters {
        let n = chapter.n_tokens as usize;
        let slice = bits.get(offset..offset + n)?;
        if n > 0 {
            let ones = slice.bytes().filter(|byte| *byte == b'1').count();
            means.push(ones as f64 / n as f64);
        }
        offset += n;
    }
    if means.is_empty() {
        return None;
    }
    let mean = means.iter().sum::<f64>() / means.len() as f64;
    Some((1.0 - mean).clamp(0.0, 1.0))
}

fn coverage(profile: &CorpusProfile, order: &str) -> Option<f64> {
    profile
        .ngram
        .coverage
        .get(order)
        .copied()
        .map(|value| value.clamp(0.0, 1.0))
}

/// 逐 token 命中位里连续 `1` 的平均段长；按 `per_chapter.n_tokens` 切章。
pub(crate) fn mean_hit_run(hits: &str, chapters: &[ChapterEval]) -> f64 {
    let bytes = hits.as_bytes();
    let mut pos = 0usize;
    let mut total = 0.0;
    let mut count = 0usize;
    for ch in chapters {
        let n = ch.n_tokens as usize;
        let end = (pos + n).min(bytes.len());
        let mut run = 0usize;
        for &b in &bytes[pos..end] {
            if b == b'1' {
                run += 1;
            } else if run > 0 {
                total += run as f64;
                count += 1;
                run = 0;
            }
        }
        if run > 0 {
            total += run as f64;
            count += 1;
        }
        pos = end;
    }
    if count > 0 {
        total / count as f64
    } else {
        0.0
    }
}

/// 目标档位中未测档位的比例。
pub(crate) fn coverage_gap(objective: &Objective) -> f64 {
    if objective.target_rungs.is_empty() {
        return 0.0;
    }
    let missing = objective
        .target_rungs
        .iter()
        .filter(|r| !MEASURED_RUNGS.contains(&r.as_str()))
        .count();
    missing as f64 / objective.target_rungs.len() as f64
}

#[cfg(test)]
mod tests;
