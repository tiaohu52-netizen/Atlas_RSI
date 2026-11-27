//! 三个 operation 的求值器：拉普拉斯读数、Fiedler 读数与 Cheeger 双向界。

use std::collections::BTreeSet;

use serde_json::json;

use super::family::{closed_form_family, normalize_fiedler};
use super::graph::{build_weighted, laplacian_matrix, unit_of};
use super::power::estimate_fiedler;
use super::types::*;
use crate::{
    SCHEMA_SPECTRUM_CHEEGER, SCHEMA_SPECTRUM_FIEDLER, SCHEMA_SPECTRUM_LAPLACIAN,
    SCHEMA_SPECTRUM_REQUEST,
};

/// 请求端口的载荷标识。
pub fn spectrum_request_schema() -> &'static str {
    SCHEMA_SPECTRUM_REQUEST
}

/// 由请求构建拉普拉斯并产出读数。
pub fn evaluate_laplacian(request: &SpectrumRequest) -> Result<LaplacianReading, SpectrumError> {
    let weighted = build_weighted(&request.graph, request.symmetrization.as_deref())?;
    let (matrix, zero_degree_nodes) =
        laplacian_matrix(&weighted, &request.laplacian)?;
    Ok(LaplacianReading {
        schema: SCHEMA_SPECTRUM_LAPLACIAN.into(),
        status: "ready".into(),
        reason: None,
        convention: request.laplacian.clone(),
        unit: unit_of(&request.laplacian, request.graph.weight_unit.as_deref()),
        node_ids: weighted.node_ids.clone(),
        degrees: weighted.degrees.clone(),
        total_volume: weighted.total_volume,
        components: weighted.components,
        matrix,
        zero_degree_nodes,
        gaps: Vec::new(),
        provenance: json!({
            "estimator": "graph_laplacian",
            "source": "declared_inputs",
            "synthetic_only": true,
            "zero_model": true,
            "convention": request.laplacian,
            "symmetrization": request.symmetrization,
        }),
    })
}

/// 由请求产出 Fiedler 读数。
pub fn evaluate_fiedler(request: &SpectrumRequest) -> Result<FiedlerReading, SpectrumError> {
    let weighted = build_weighted(&request.graph, request.symmetrization.as_deref())?;
    let n = weighted.node_ids.len();
    let components = weighted.components;
    let mut gaps: Vec<String> = Vec::new();
    let mut null_reference: Option<NullReference> = None;

    if components > 1 {
        return Ok(FiedlerReading {
            schema: SCHEMA_SPECTRUM_FIEDLER.into(),
            status: "undetermined".into(),
            reason: Some(format!(
                "disconnected: 图有 {components} 个连通分量 ⇒ λ₂=0 是精确事实，但 Fiedler 向量在维数 >1 的核空间里不唯一"
            )),
            convention: request.laplacian.clone(),
            lambda2: Some(0.0),
            fiedler: None,
            fiedler_sign_note: "disconnected：核空间维数 >1，Fiedler 向量不唯一".into(),
            zero_multiplicity: Some(components),
            components,
            estimator: "graph_components".into(),
            residual: None,
            iterations: None,
            family: request.family.as_ref().map(|f| f.kind.clone()),
            null_reference: None,
            gaps,
            provenance: json!({
                "estimator": "graph_components",
                "source": "declared_inputs",
                "synthetic_only": true,
                "zero_model": true,
            }),
        });
    }

    let (lambda2, vector, estimator, iterations, residual, family_kind, sign_note) =
        if let Some(family) = &request.family {
            let (lambda2, vector, kind) = closed_form_family(&weighted, family, &request.laplacian)?;
            let (vector, sign_note) = match vector {
                Some(raw) => {
                    let (canon, note) = normalize_fiedler(&raw, &weighted.degrees);
                    (Some(canon), note)
                }
                None => (
                    None,
                    "lambda2_multiplicity_gt_1：λ₂ 重数 >1，Fiedler 向量不唯一",
                ),
            };
            (
                lambda2,
                vector,
                "closed_form".to_string(),
                None,
                None,
                Some(kind),
                sign_note.to_string(),
            )
        } else {
            let numerics = request
                .numerics
                .as_ref()
                .ok_or_else(|| SpectrumError::missing("numerics_missing: 未声明闭式族，也没有数值口径"))?;
            let (lambda2, vector, iterations, residual) =
                estimate_fiedler(&weighted, &request.laplacian, numerics, request.seed)?;
            let (canon, sign_note) = normalize_fiedler(&vector, &weighted.degrees);
            (
                lambda2,
                Some(canon),
                "power_deflated".to_string(),
                Some(iterations),
                Some(residual),
                None,
                sign_note.to_string(),
            )
        };

    if let Some(null_model) = &request.null_model {
        let delta = lambda2 - null_model.lambda2;
        let significant = match (null_model.sd, null_model.k) {
            (Some(sd), Some(k)) if sd >= 0.0 && k >= 0.0 => Some(delta.abs() > k * sd),
            _ => None,
        };
        null_reference = Some(NullReference {
            lambda2_reference: null_model.lambda2,
            delta,
            significant,
            basis: null_model.basis.clone(),
        });
    }

    let zero_multiplicity = 1usize;
    Ok(FiedlerReading {
        schema: SCHEMA_SPECTRUM_FIEDLER.into(),
        status: "ready".into(),
        reason: None,
        convention: request.laplacian.clone(),
        lambda2: Some(lambda2),
        fiedler: vector,
        fiedler_sign_note: sign_note,
        zero_multiplicity: Some(zero_multiplicity),
        components,
        estimator: estimator.clone(),
        residual,
        iterations,
        family: family_kind.clone(),
        null_reference,
        gaps,
        provenance: json!({
            "estimator": estimator,
            "source": "declared_inputs",
            "synthetic_only": true,
            "zero_model": true,
            "convention": request.laplacian,
            "family": family_kind,
            "null_model_declared": request.null_model.is_some(),
        }),
    })
}

/// 由请求产出 Cheeger 读数。
pub fn evaluate_cheeger(request: &SpectrumRequest) -> Result<CheegerReading, SpectrumError> {
    let bracket = request
        .bracket
        .as_deref()
        .ok_or_else(|| SpectrumError::missing("bracket_missing: 未声明 Cheeger 界种类"))?;
    if bracket != "chung_normalized" && bracket != "mohar_combinatorial" {
        return Err(SpectrumError::undetermined(format!(
            "bracket_unknown: Cheeger 界种类 `{bracket}` 未登记（chung_normalized / mohar_combinatorial）"
        )));
    }
    let required_convention = match bracket {
        "chung_normalized" => "normalized_sym",
        _ => "combinatorial",
    };
    if request.laplacian != required_convention {
        return Err(SpectrumError::undetermined(format!(
            "convention_mismatch: 界 {bracket} 需要 {required_convention} 约定，当前是 {}",
            request.laplacian
        )));
    }
    if bracket == "mohar_combinatorial" {
        let unit = request.graph.weight_unit.as_deref();
        let all_unit = request
            .graph
            .edges
            .iter()
            .all(|edge| (edge.weight - 1.0).abs() <= 1e-12);
        if !all_unit || unit.is_none() {
            return Err(SpectrumError::undetermined(
                "mohar_precondition: Mohar 界要求简单单位权图（当前权重或单位声明不满足）",
            ));
        }
    }
    let max_search_n = request
        .max_search_n
        .ok_or_else(|| SpectrumError::missing("max_search_n_missing: 未声明 Cheeger 子集枚举预算"))?;
    let weighted = build_weighted(&request.graph, request.symmetrization.as_deref())?;
    let n = weighted.node_ids.len();
    if n < 2 {
        return Err(SpectrumError::undetermined(format!(
            "degenerate_size: n={n} ⇒ 连通率无定义"
        )));
    }
    if (n as u32) > max_search_n {
        return Err(SpectrumError::needs_backend(format!(
            "search_budget: 精确最小化 h 要枚举 2^(n-1) 个子集，n={n} 超出声明预算 max_search_n={max_search_n}"
        )));
    }

    // λ₂：闭式族优先，否则幂迭代。
    let lambda2 = if let Some(family) = &request.family {
        closed_form_family(&weighted, family, &request.laplacian)?.0
    } else {
        let numerics = request
            .numerics
            .as_ref()
            .ok_or_else(|| SpectrumError::missing("numerics_missing: 未声明闭式族，也没有数值口径"))?;
        estimate_fiedler(&weighted, &request.laplacian, numerics, request.seed)?.0
    };

    // 子集枚举：顶点 0 恒在 S 内，每对 {S, S̄} 只枚举一次。
    let mut best: Option<(f64, Vec<usize>)> = None;
    let mut subsets_examined = 0usize;
    let total = 1u64 << (n - 1);
    for bits in 0..total {
        let mut side: Vec<usize> = vec![0];
        for i in 1..n {
            if bits & (1u64 << (i - 1)) != 0 {
                side.push(i);
            }
        }
        if bracket == "mohar_combinatorial" && side.len() * 2 > n {
            continue;
        }
        subsets_examined += 1;
        let in_side: BTreeSet<usize> = side.iter().copied().collect();
        let mut cut = 0.0;
        for &i in &side {
            for j in 0..n {
                if !in_side.contains(&j) {
                    cut += weighted.w[i][j];
                }
            }
        }
        let volume_side: f64 = side.iter().map(|i| weighted.degrees[*i]).sum();
        let volume_complement = weighted.total_volume - volume_side;
        let denominator = match bracket {
            "chung_normalized" => volume_side.min(volume_complement),
            _ => side.len() as f64,
        };
        if denominator <= 0.0 {
            continue;
        }
        let value = cut / denominator;
        if best.as_ref().map_or(true, |(current, _)| value < *current) {
            best = Some((value, side));
        }
    }
    let Some((h, partition)) = best else {
        return Err(SpectrumError::undetermined(
            "cheeger_degenerate: 没有可定义的非空真子集（图退化）",
        ));
    };
    let lower = h * h / 2.0;
    let upper = 2.0 * h;
    let tol = request
        .numerics
        .as_ref()
        .map(|n| n.tol)
        .unwrap_or(1e-12);
    let holds = lambda2 >= lower - tol && lambda2 <= upper + tol;
    Ok(CheegerReading {
        schema: SCHEMA_SPECTRUM_CHEEGER.into(),
        status: "ready".into(),
        reason: None,
        bracket_kind: bracket.into(),
        convention: request.laplacian.clone(),
        lambda2: Some(lambda2),
        h: Some(h),
        lower_bound: Some(lower),
        upper_bound: Some(upper),
        holds: Some(holds),
        partition: partition
            .iter()
            .map(|i| weighted.node_ids[*i].clone())
            .collect(),
        subsets_examined,
        exhaustive: true,
        gaps: Vec::new(),
        provenance: json!({
            "estimator": "cheeger_brute_force",
            "source": "declared_inputs",
            "synthetic_only": true,
            "zero_model": true,
            "bracket": bracket,
            "max_search_n": max_search_n,
        }),
    })
}
