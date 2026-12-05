//! top-k 组合与负载统计（熵 / 有效专家 / CV / 死专家）。
//!
//! 组合与统计是**未登记项**（公式语言没有 top-k 组合与直方图统计），
//! 由本模块单一实现；可登记的标量闭式仍经公式求值器取值。

use super::contracts::LoadStats;
use super::errors::MoeError;
use super::{eval_scalar, eval_vector, ENTROPY_FLOOR};
/// top-k 负载：每行取最大的 `k` 个分量，按**指标升序**打破并列（确定性，不随机）。
pub fn top_k_loads(logits: &[Vec<f64>], k: usize) -> Result<Vec<f64>, MoeError> {
    if logits.is_empty() {
        return Err(MoeError::missing("logits: 空矩阵"));
    }
    let n_experts = logits[0].len();
    if n_experts == 0 {
        return Err(MoeError::undetermined("n_experts_zero: 专家数为 0"));
    }
    if k == 0 || k > n_experts {
        return Err(MoeError::undetermined(format!(
            "top_k_exceeds_experts: k={k} 不在 [1,{n_experts}]"
        )));
    }
    let mut loads = vec![0.0f64; n_experts];
    let mut order: Vec<usize> = (0..n_experts).collect();
    for row in logits {
        if row.len() != n_experts {
            return Err(MoeError::undetermined(format!(
                "ragged_logits: 某行宽度 {} ≠ {n_experts}",
                row.len()
            )));
        }
        order.sort_by(|&a, &b| {
            row[b]
                .partial_cmp(&row[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        for &index in order.iter().take(k) {
            loads[index] += 1.0;
        }
    }
    Ok(loads)
}

/// 由负载向量与总分配数算负载统计。
///
/// 全部闭式读数经公式求值器取值（公式单一实现，绑定表见模块文档）；
/// 输入域校验（长度、`E = 0`、`T·k ≤ 0`）仍由本 crate 产出 `undetermined`。
pub fn load_stats(
    loads: &[f64],
    n_experts: usize,
    total_assignments: f64,
) -> Result<LoadStats, MoeError> {
    if loads.len() != n_experts {
        return Err(MoeError::undetermined(format!(
            "loads_length_mismatch: loads 长度 {} ≠ n_experts {n_experts}",
            loads.len()
        )));
    }
    if n_experts == 0 {
        return Err(MoeError::undetermined("n_experts_zero: 专家数为 0"));
    }
    if total_assignments <= 0.0 {
        return Err(MoeError::undetermined("total_assignments_zero: T·k ≤ 0"));
    }
    let e = n_experts as f64;
    let shares = eval_vector(
        "moe_load_share",
        &[
            atlas_formula::Value::Vector(loads.to_vec()),
            atlas_formula::Value::Scalar(total_assignments),
        ],
    )?;
    let entropy_nats = eval_scalar(
        "moe_entropy_nats",
        &[
            atlas_formula::Value::Vector(shares.clone()),
            atlas_formula::Value::Scalar(ENTROPY_FLOOR),
        ],
    )?;
    // E = 1 的域约定：ln E = 0 使 H/ln E 无定义，本 crate 约定 ln_e := 1 ⇒ H_norm = H。
    // 这是域分支不是第二份算式；E > 1 一律经公式取值。
    let entropy_norm = if n_experts > 1 {
        eval_scalar(
            "moe_entropy_norm",
            &[
                atlas_formula::Value::Vector(shares.clone()),
                atlas_formula::Value::Scalar(e),
                atlas_formula::Value::Scalar(ENTROPY_FLOOR),
            ],
        )?
    } else {
        entropy_nats
    };
    let effective_experts = eval_scalar(
        "moe_effective_experts",
        &[
            atlas_formula::Value::Vector(shares.clone()),
            atlas_formula::Value::Scalar(ENTROPY_FLOOR),
        ],
    )?;
    let dead = eval_scalar(
        "moe_dead_experts",
        &[atlas_formula::Value::Vector(loads.to_vec())],
    )?;
    // 整数端口校验：计数读数必须有限、非负、整值（端口校验，不是第二份算式）。
    if !dead.is_finite() || dead < 0.0 || dead.fract() != 0.0 || dead > u32::MAX as f64 {
        return Err(MoeError::undetermined(format!(
            "formula_moe_dead_experts_not_count: 死专家数必须有限非负整值，得到 {dead}"
        )));
    }
    let dead_fraction = eval_scalar(
        "moe_dead_fraction",
        &[atlas_formula::Value::Vector(loads.to_vec())],
    )?;
    let load_cv = eval_scalar(
        "moe_load_cv_clamped",
        &[
            atlas_formula::Value::Vector(shares.clone()),
            atlas_formula::Value::Scalar(e),
        ],
    )?;
    let max_share = eval_scalar(
        "moe_max_share",
        &[atlas_formula::Value::Vector(loads.to_vec())],
    )?;
    let min_share = eval_scalar(
        "moe_min_share",
        &[atlas_formula::Value::Vector(loads.to_vec())],
    )?;
    Ok(LoadStats {
        shares,
        entropy_nats,
        entropy_norm,
        effective_experts,
        dead_experts: dead as u32,
        dead_fraction,
        load_cv,
        max_share,
        min_share,
    })
}
