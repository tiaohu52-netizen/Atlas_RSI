//! llama.cpp `kl_divergence` / `perplexity` 逐 chunk 表的解析。
//!
//! 只解析**表本身**，不解析前置告警、不推导 bpw、不猜基线：
//! - 表头必须出现 `chunk` 与 `PPL`；没有表行 → `MissingChunkTable`；
//! - 必需列是序号、PPL、`ln(PPL(Q)/PPL(base))`；KL（第 7 列）、Δp RMS（第 10 列）、
//!   Same top p（第一个 `%` 之后的值）存在就保留，缺失就是 `None`，不补 0；
//! - 解析失败的行带行号报错，不做「跳过坏行」的静默降级。
//!
//! 口径：`ln(PPL(Q)/PPL(base)) = ΔNLL per token`（同一 token 数下 PPL 的对数差），
//! 因此逐 chunk 的该列均值就是 `mean_dnll_per_token`。

use crate::schema::{EvalChunk, EvalExtract, SCHEMA_EVAL_EXTRACT};
use crate::CurveError;

fn parse_field<T: std::str::FromStr>(fields: &[&str], index: usize, line: usize, what: &str) -> Result<T, CurveError> {
    fields
        .get(index)
        .ok_or_else(|| CurveError::MalformedChunkRow {
            line,
            detail: format!("缺第 {index} 列（{what}）"),
        })?
        .parse::<T>()
        .map_err(|_| CurveError::MalformedChunkRow {
            line,
            detail: format!("第 {index} 列（{what}）不是合法数值：{:?}", fields[index]),
        })
}

fn optional(fields: &[&str], index: usize) -> Option<f64> {
    fields.get(index).and_then(|token| token.parse::<f64>().ok())
}

/// 从一份 eval 日志文本里抽取逐 chunk 表。
///
/// `bits_per_weight` 由调用方给出：日志本身不携带压缩档的 bpw，
/// 组件不按档名猜。
pub fn extract_eval_log(
    text: &str,
    source: &str,
    bits_per_weight: f64,
) -> Result<EvalExtract, CurveError> {
    if !bits_per_weight.is_finite() || bits_per_weight <= 0.0 {
        return Err(CurveError::NonPositiveBpw {
            index: 0,
            value: bits_per_weight,
        });
    }

    let mut chunks: Vec<EvalChunk> = Vec::new();
    let mut in_table = false;
    for (offset, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if !in_table {
            if line.starts_with("chunk") && line.contains("PPL") {
                in_table = true;
            }
            continue;
        }
        let first = line.chars().next().unwrap_or(' ');
        if !first.is_ascii_digit() {
            in_table = false;
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 7 {
            return Err(CurveError::MalformedChunkRow {
                line: offset + 1,
                detail: format!("列数 {} < 7：{line}", fields.len()),
            });
        }
        let index: usize = parse_field(&fields, 0, offset + 1, "chunk 序号")?;
        let ppl: f64 = parse_field(&fields, 1, offset + 1, "PPL")?;
        let ln_ppl_ratio: f64 = parse_field(&fields, 4, offset + 1, "ln(PPL(Q)/PPL(base))")?;
        if !ppl.is_finite() || !ln_ppl_ratio.is_finite() {
            return Err(CurveError::MalformedChunkRow {
                line: offset + 1,
                detail: "PPL 或 ln 比非有限".to_string(),
            });
        }
        chunks.push(EvalChunk {
            index,
            ppl,
            ln_ppl_ratio,
            kl: optional(&fields, 7),
            dp_rms: optional(&fields, 10),
            same_top_p: optional(&fields, 14),
        });
    }

    if chunks.is_empty() {
        return Err(CurveError::MissingChunkTable(source.to_string()));
    }

    let n = chunks.len();
    let mean = chunks.iter().map(|chunk| chunk.ln_ppl_ratio).sum::<f64>() / n as f64;
    let sd = if n < 2 {
        None
    } else {
        let variance = chunks
            .iter()
            .map(|chunk| {
                let diff = chunk.ln_ppl_ratio - mean;
                diff * diff
            })
            .sum::<f64>()
            / (n - 1) as f64;
        Some(variance.max(0.0).sqrt())
    };

    Ok(EvalExtract {
        schema: SCHEMA_EVAL_EXTRACT.to_string(),
        source: source.to_string(),
        bits_per_weight,
        n_chunks: n,
        mean_dnll_per_token: mean,
        sd_dnll_per_token: sd,
        chunks,
    })
}

#[cfg(test)]
mod tests;
