//! 留一语料交叉验证（LOCO）。
//!
//! 每次留出一整个语料，用其余语料拟合，再在留出语料内算 Spearman。
//! 这样同一语料内的模型排序才是样本外预测，不会被「同一批数据既拟合又评分」
//! 抬高。逐语料中位数是 M1 的验收指标。
//!
//! 共线性剪枝在每一折内只用训练折的特征矩阵完成，留出语料不参与选列。

use std::collections::BTreeMap;

use crate::calibrate::{CalibrateError, CorpusLoco, LocoReport, Observation};
use crate::stats;

use super::ridge::{active_columns, predict_with, ridge};

pub(crate) fn evaluate(
    observations: &[Observation],
    x: &[Vec<f64>],
    y: &[f64],
    lambda: f64,
) -> Result<(LocoReport, Vec<f64>), CalibrateError> {
    let mut by_corpus: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, o) in observations.iter().enumerate() {
        by_corpus.entry(o.corpus.as_str()).or_default().push(i);
    }
    if by_corpus.len() < 3 {
        return Err(CalibrateError::NotEnough(observations.len()));
    }

    let mut per_corpus = BTreeMap::new();
    let mut all_pred = Vec::new();
    let mut all_true = Vec::new();
    let mut residuals = Vec::new();
    for (corpus, idx) in &by_corpus {
        let train: Vec<usize> = (0..observations.len())
            .filter(|i| !idx.contains(i))
            .collect();
        let xt: Vec<Vec<f64>> = train.iter().map(|&i| x[i].clone()).collect();
        let yt: Vec<f64> = train.iter().map(|&i| y[i]).collect();
        // 选列只看本折特征、不看目标；留出语料的信息不参与。
        let active = active_columns(&xt);
        let (means, stds, intercept, weights) = ridge(&xt, &yt, &active, lambda)?;
        let mut preds = Vec::new();
        let mut truths = Vec::new();
        for &i in idx {
            let pred = predict_with(
                &active,
                &means,
                &stds,
                intercept,
                &weights,
                &observations[i].features,
            )?;
            preds.push(pred);
            truths.push(y[i]);
            residuals.push(y[i] - pred);
            all_pred.push(pred);
            all_true.push(y[i]);
        }
        let mae = truths
            .iter()
            .zip(&preds)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / truths.len() as f64;
        per_corpus.insert(
            corpus.to_string(),
            CorpusLoco {
                n: truths.len(),
                spearman: if truths.len() >= 3 {
                    stats::spearman(&preds, &truths)
                } else {
                    f64::NAN
                },
                mae,
            },
        );
    }

    let mut spearmans: Vec<f64> = per_corpus
        .values()
        .map(|v| v.spearman)
        .filter(|v| v.is_finite())
        .collect();
    spearmans.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = if spearmans.is_empty() {
        f64::NAN
    } else if spearmans.len() % 2 == 1 {
        spearmans[spearmans.len() / 2]
    } else {
        (spearmans[spearmans.len() / 2 - 1] + spearmans[spearmans.len() / 2]) / 2.0
    };
    let mean = if spearmans.is_empty() {
        f64::NAN
    } else {
        spearmans.iter().sum::<f64>() / spearmans.len() as f64
    };
    let report = LocoReport {
        per_corpus,
        overall_spearman: stats::spearman(&all_pred, &all_true),
        median_spearman: median,
        mean_spearman: mean,
    };
    Ok((report, residuals))
}
