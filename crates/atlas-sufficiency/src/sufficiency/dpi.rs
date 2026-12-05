//! DPI 求值：熵、分布 / 信道校验、互信息与数据处理不等式判定。

use serde_json::json;

use atlas_formula::{library, Value};

use super::types::*;
use crate::SCHEMA_SUFFICIENCY_DPI;

/// 香农熵（nat）的定义只有一份：`crates/atlas-formula/formulas/model_math.atlas` 的
/// `entropy(p, floor) = 0.0 - sum(p .* log(clamp(p, floor, 1.0)), vocab)`。
///
/// `floor` 取最小正次正规数 `2^-1074`：clamp 对任何正概率是恒等，零项按 `0 ln 0 = 0`
/// 归零（公式在 H = 0 给规范正零）。
pub(super) fn entropy(p: &[f64]) -> f64 {
    match library().eval(
        "entropy",
        &[Value::Vector(p.to_vec()), Value::Scalar(f64::from_bits(1))],
    ) {
        Some(Ok(Value::Scalar(value))) => value,
        // 公式对非有限载荷报错；以 NaN 传播，不折成 0。
        _ => f64::NAN,
    }
}

pub(super) fn validate_distribution(p: &[f64], sum_tol: f64, what: &str) -> Result<(), SufficiencyError> {
    if p.is_empty() {
        return Err(SufficiencyError::undetermined(format!(
            "{what}_empty: 分布长度为 0"
        )));
    }
    for (index, value) in p.iter().enumerate() {
        if !value.is_finite() {
            return Err(SufficiencyError::undetermined(format!(
                "{what}_non_finite: 第 {index} 项不是有限值"
            )));
        }
        if *value < 0.0 {
            return Err(SufficiencyError::undetermined(format!(
                "{what}_negative: 第 {index} 项质量为负（{value}）；不钳位"
            )));
        }
    }
    let sum: f64 = p.iter().sum();
    if (sum - 1.0).abs() > sum_tol {
        return Err(SufficiencyError::undetermined(format!(
            "{what}_normalization: 质量总和偏离 1 达 {:.3e}，超过声明容差 {:.3e}；不重归一",
            (sum - 1.0).abs(),
            sum_tol
        )));
    }
    Ok(())
}

pub(super) fn validate_channel(channel: &ChannelDecl, sum_tol: f64, what: &str) -> Result<(usize, usize), SufficiencyError> {
    let ny = channel.inputs.len();
    let nx = channel.outputs.len();
    if ny == 0 || nx == 0 {
        return Err(SufficiencyError::undetermined(format!(
            "{what}_empty: 输入或输出字母表为空"
        )));
    }
    if channel.matrix.len() != ny * nx {
        return Err(SufficiencyError::undetermined(format!(
            "{what}_shape: 矩阵长度 {} 与 {}×{} 不一致",
            channel.matrix.len(),
            ny,
            nx
        )));
    }
    for value in &channel.matrix {
        if !value.is_finite() {
            return Err(SufficiencyError::undetermined(format!(
                "{what}_non_finite: 信道含非有限值"
            )));
        }
        if *value < 0.0 {
            return Err(SufficiencyError::undetermined(format!(
                "{what}_negative: 信道含负概率；不钳位"
            )));
        }
    }
    for y in 0..ny {
        let row = &channel.matrix[y * nx..(y + 1) * nx];
        let sum: f64 = row.iter().sum();
        if (sum - 1.0).abs() > sum_tol {
            return Err(SufficiencyError::undetermined(format!(
                "{what}_row_normalization: 第 {y} 行和偏离 1 达 {:.3e}，超过容差 {:.3e}",
                (sum - 1.0).abs(),
                sum_tol
            )));
        }
    }
    Ok((ny, nx))
}

pub(super) fn joint_mi(joint: &[f64], na: usize, nb: usize) -> f64 {
    let mut marginal_a = vec![0.0f64; na];
    let mut marginal_b = vec![0.0f64; nb];
    for a in 0..na {
        for b in 0..nb {
            let p = joint[a * nb + b];
            marginal_a[a] += p;
            marginal_b[b] += p;
        }
    }
    let mut acc = 0.0;
    for a in 0..na {
        for b in 0..nb {
            let p = joint[a * nb + b];
            if p > 0.0 && marginal_a[a] > 0.0 && marginal_b[b] > 0.0 {
                acc += p * (p / (marginal_a[a] * marginal_b[b])).ln();
            }
        }
    }
    acc
}

/// 由请求产出 DPI 读数。
pub fn evaluate_dpi(request: &SufficiencyRequest) -> Result<DpiReading, SufficiencyError> {
    let joint3 = request
        .joint3
        .as_ref()
        .ok_or_else(|| SufficiencyError::missing("joint3_missing: DPI 需要显式三元联合分布"))?;
    let sum_tol = request
        .sum_tol
        .ok_or_else(|| SufficiencyError::missing("sum_tol_missing: 未声明归一 / 恒等式容差"))?;
    let ny = joint3.y_labels.len();
    let nx = joint3.x_labels.len();
    let nr = joint3.r_labels.len();
    if ny == 0 || nx == 0 || nr == 0 {
        return Err(SufficiencyError::undetermined(
            "joint3_empty: 三元联合的某个字母表为空",
        ));
    }
    if joint3.p.len() != ny * nx * nr {
        return Err(SufficiencyError::undetermined(format!(
            "joint3_shape: 长度 {} 与 {}×{}×{} 不一致",
            joint3.p.len(),
            ny,
            nx,
            nr
        )));
    }
    validate_distribution(&joint3.p, sum_tol, "joint3")?;
    let get = |y: usize, x: usize, r: usize| joint3.p[y * nx * nr + x * nr + r];

    // 边际熵。
    let mut marginal_y = vec![0.0f64; ny];
    let mut marginal_x = vec![0.0f64; nx];
    let mut marginal_r = vec![0.0f64; nr];
    for y in 0..ny {
        for x in 0..nx {
            for r in 0..nr {
                let p = get(y, x, r);
                marginal_y[y] += p;
                marginal_x[x] += p;
                marginal_r[r] += p;
            }
        }
    }
    let hy = entropy(&marginal_y);
    let hx = entropy(&marginal_x);
    let hr = entropy(&marginal_r);
    let mut joint_yx = vec![0.0f64; ny * nx];
    let mut joint_yr = vec![0.0f64; ny * nr];
    let mut joint_xr = vec![0.0f64; nx * nr];
    for y in 0..ny {
        for x in 0..nx {
            for r in 0..nr {
                let p = get(y, x, r);
                joint_yx[y * nx + x] += p;
                joint_yr[y * nr + r] += p;
                joint_xr[x * nr + r] += p;
            }
        }
    }
    let hyx = entropy(&joint_yx);
    let hyr = entropy(&joint_yr);
    let hxr = entropy(&joint_xr);
    let hyxr = entropy(&joint3.p);

    let mi_source = hy + hx - hyx;
    let mi_readout = hy + hr - hyr;
    let loss_as_conditional_mi = hyr + hxr - hr - hyxr;
    let markov_gap = hyx + hxr - hx - hyxr;
    let loss = mi_source - mi_readout;
    let identity_residual = (loss - (loss_as_conditional_mi - markov_gap)).abs();
    let quantities = DpiQuantities {
        mi_source,
        mi_readout,
        loss_as_conditional_mi,
        markov_gap,
    };

    // 马尔可夫见证：链 Y→X→R 要求 Y ⊥ R | X，即 p(y,r|x) = p(y|x)p(r|x)。
    let mut witness: Option<MarkovWitness> = None;
    for x in 0..nx {
        if marginal_x[x] <= 0.0 {
            continue;
        }
        for y in 0..ny {
            let p_y_given_x = joint_yx[y * nx + x] / marginal_x[x];
            for r in 0..nr {
                let p_r_given_x = joint_xr[x * nr + r] / marginal_x[x];
                let joint_conditional = get(y, x, r) / marginal_x[x];
                let product = p_y_given_x * p_r_given_x;
                let residual = (joint_conditional - product).abs();
                if witness
                    .as_ref()
                    .map_or(true, |current| residual > current.residual)
                {
                    witness = Some(MarkovWitness {
                        residual,
                        cell: (
                            joint3.y_labels[y].clone(),
                            joint3.x_labels[x].clone(),
                            joint3.r_labels[r].clone(),
                        ),
                        joint_conditional,
                        product,
                    });
                }
            }
        }
    }

    let Some(decision_tol) = request.decision_tol else {
        return Ok(DpiReading {
            schema: SCHEMA_SUFFICIENCY_DPI.into(),
            status: "undetermined".into(),
            reason: Some("decision_tol_missing: 判定容差未声明；四个量已算出并保留，不发明阈值".into()),
            verdict: "undetermined".into(),
            quantities,
            loss,
            identity_residual,
            witness,
            gaps: Vec::new(),
            provenance: json!({"estimator": "dpi_check", "source": "declared_inputs"}),
        });
    };
    if identity_residual > sum_tol {
        return Ok(DpiReading {
            schema: SCHEMA_SUFFICIENCY_DPI.into(),
            status: "undetermined".into(),
            reason: Some(format!(
                "identity_residual: 恒等式校验和 {identity_residual:.3e} 超阈；声明的联合或熵口径不自洽"
            )),
            verdict: "undetermined".into(),
            quantities,
            loss,
            identity_residual,
            witness,
            gaps: Vec::new(),
            provenance: json!({"estimator": "dpi_check", "source": "declared_inputs"}),
        });
    }
    if markov_gap > decision_tol {
        return Ok(DpiReading {
            schema: SCHEMA_SUFFICIENCY_DPI.into(),
            status: "ready".into(),
            reason: None,
            verdict: "chain_contradicted".into(),
            quantities,
            loss,
            identity_residual,
            witness,
            gaps: Vec::new(),
            provenance: json!({"estimator": "dpi_check", "source": "declared_inputs"}),
        });
    }
    if loss < -decision_tol {
        return Ok(DpiReading {
            schema: SCHEMA_SUFFICIENCY_DPI.into(),
            status: "undetermined".into(),
            reason: Some(format!(
                "dpi_violation: 链在容差内成立（gap {markov_gap:.3e}）却出现损失 {loss:.3e} < −容差；\
                 同一份联合里 DPI 是定理，只可能是算术/口径不一致"
            )),
            verdict: "undetermined".into(),
            quantities,
            loss,
            identity_residual,
            witness,
            gaps: Vec::new(),
            provenance: json!({"estimator": "dpi_check", "source": "declared_inputs"}),
        });
    }
    Ok(DpiReading {
        schema: SCHEMA_SUFFICIENCY_DPI.into(),
        status: "ready".into(),
        reason: None,
        verdict: "holds".into(),
        quantities,
        loss,
        identity_residual,
        witness,
        gaps: Vec::new(),
        provenance: json!({"estimator": "dpi_check", "source": "declared_inputs"}),
    })
}
