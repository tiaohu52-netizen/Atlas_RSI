use crate::contract::{canonical, sha256_text};
use crate::rsi::env::RsiError;

use super::contract::{
    TopologyReal, TopologyRealRequest, LOSS_RELEVANCE_NONE, MAX_PLANT_ENTRIES,
    PARAMS_FICTIONAL, PARAMS_REAL_OBSERVED, SCHEMA_TOPOLOGY_REAL,
};
use super::planting::{certificate, plant_layer0};
use super::readouts::{readout, structural_readouts};
use super::topology_import::import_topology;
use super::topology_meta::unmodeled_gaps;

/// 跑一次拓扑真实构造：导入拓扑 → 结构读数 → 虚构种植 → 证书。
pub fn run_topology_real(request: &TopologyRealRequest) -> Result<TopologyReal, RsiError> {
    if request.source.trim().is_empty() {
        return Err(RsiError::Invalid("source 不能为空（拓扑须有来源）".into()));
    }
    let (architecture, meta) = import_topology(&request.config, request.bytes_per_element)?;
    let readouts = structural_readouts(&architecture, &meta);
    let (planted_weights, truth_rows, total_shapes) = plant_layer0(&architecture, &meta, request.seed);
    let planting_note = format!(
        "layer-0 共 {total_shapes} 个代表张量，种植 {} 个（单张量 ≤ {MAX_PLANT_ENTRIES} 元素内存界，超限跳过）；架构结构读数按全拓扑精确计，不受种植界影响",
        planted_weights.len(),
    );
    let certificate = certificate(request, &architecture, &meta);
    // 未建模模块（KDA 线性 / 稀疏索引器 / engram / dspark / ngram / PLE）→ total/active 标 undetermined。
    let gaps = unmodeled_gaps(&meta);
    let undetermined = if gaps.is_empty() {
        Vec::new()
    } else {
        let mut u = vec!["total_params".to_string(), "active_params".to_string()];
        u.extend(gaps);
        u
    };
    let mut report = TopologyReal {
        schema: SCHEMA_TOPOLOGY_REAL.into(),
        request: request.clone(),
        architecture,
        meta,
        readouts,
        planted_weights,
        truth_rows,
        planting_note,
        certificate,
        undetermined,
        topology_real_digest: String::new(),
    };
    report.topology_real_digest = sha256_text(&canonical(&report));
    Ok(report)
}

/// 形状驱动的精确拓扑：给定模型**实际张量形状**（safetensors 头部级，无 payload），
/// 用通用引擎 `atlas-weights` 直接算出精确 total / active / 按角色分解，覆盖 config 公式估计，
/// 并把「某机制未建模」这类**参数假墙**清空——形状已给出精确值，不再 undetermined（不是补 0，
/// 是有了权威源）。config 仍负责架构拓扑 / 虚构种植 / 证书；只有参数读数改由形状权威。
pub fn run_topology_real_with_weights(
    request: &TopologyRealRequest,
    tensors: &std::collections::BTreeMap<String, Vec<i64>>,
    top_k: i64,
) -> Result<TopologyReal, RsiError> {
    let mut report = run_topology_real(request)?;
    let index = atlas_weights::WeightIndex {
        schema: atlas_weights::schema::SCHEMA_WEIGHT_INDEX.to_string(),
        origin: request.source.clone(),
        kind: "safetensors".to_string(),
        metadata: Default::default(),
        tensors: tensors.clone(),
    };
    let structure = atlas_weights::resolve_weight_structure(&index);
    let total = structure.n_params;
    let active = atlas_weights::active_params(&structure, top_k);
    report.readouts.retain(|r| !matches!(
        r.quantity.as_str(),
        "total_params" | "active_params" | "computable_params_subset" | "computable_active_subset"
    ));
    report.readouts.push(readout("total_params", total as f64, "精确：atlas-weights 解析结构（Σ张量形状）"));
    report.readouts.push(readout("active_params", active as f64, "精确：active_params(structure, top_k) 路由折算"));
    for (role, p) in atlas_weights::params_by_role(&structure) {
        report.readouts.push(readout(&format!("params_role.{role}"), p as f64, "按角色分解（atlas-weights params_by_role）"));
    }
    report.undetermined.clear();
    // 形状已给精确参数：证书不再把「未建模模块」列为排除项（它们已由真实张量计入），否则自相矛盾。
    let resolved_gaps = unmodeled_gaps(&report.meta);
    report.certificate.excluded_claims.retain(|c| !resolved_gaps.contains(c));
    // 来源诚实：总量/专家数来自真实容器形状（观测），不是虚构种植；种植权重「值」仍虚构。
    report.certificate.params_mode = PARAMS_REAL_OBSERVED.to_string();
    report.certificate.real_axes.push("container_tensor_shapes".into());
    report.certificate.valid_claims = vec![
        "observed_container_structure".into(),
        "weight_level_constructed_truth".into(),
    ];
    report.topology_real_digest.clear();
    report.topology_real_digest = sha256_text(&canonical(&report));
    Ok(report)
}

/// `run_topology_real_with_weights` 的自洽复算：同输入重算并逐项比对（含三态一致性与摘要）。
pub fn topology_real_weight_violations(
    report: &TopologyReal,
    tensors: &std::collections::BTreeMap<String, Vec<i64>>,
    top_k: i64,
) -> Vec<String> {
    let mut violations = Vec::new();
    if report.certificate.params_mode != PARAMS_REAL_OBSERVED {
        violations.push(format!(
            "形状路径证书 params_mode 必须是 {PARAMS_REAL_OBSERVED}（真实容器观测），得到 {}",
            report.certificate.params_mode
        ));
    }
    let recomputed = match run_topology_real_with_weights(&report.request, tensors, top_k) {
        Ok(recomputed) => recomputed,
        Err(error) => {
            violations.push(format!("形状重算失败：{}", error.reason()));
            return violations;
        }
    };
    if report.readouts != recomputed.readouts {
        violations.push("形状参数读数与复算结果不一致".into());
    }
    if report.undetermined != recomputed.undetermined {
        violations.push("形状路径 undetermined 与复算结果不一致".into());
    }
    if report.undetermined.is_empty() && !report.readouts.iter().any(|r| r.quantity == "total_params") {
        violations.push("无 undetermined 却缺 total_params".into());
    }
    let mut claimed = report.clone();
    let digest = std::mem::take(&mut claimed.topology_real_digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("形状报告摘要与内容不一致".into());
    }
    violations
}

/// 复算拓扑真实报告并逐字段比对；返回所有违规项。
pub fn topology_real_violations(report: &TopologyReal) -> Vec<String> {
    let mut violations = Vec::new();
    if report.schema != SCHEMA_TOPOLOGY_REAL {
        violations.push(format!("契约 id 不是 {SCHEMA_TOPOLOGY_REAL}：{}", report.schema));
    }
    if report.certificate.params_mode != PARAMS_FICTIONAL {
        violations.push(format!(
            "证书 params_mode 必须是 {PARAMS_FICTIONAL}（虚构种植），得到 {}",
            report.certificate.params_mode
        ));
    }
    if report.certificate.loss_relevance != LOSS_RELEVANCE_NONE {
        violations.push(format!(
            "证书 loss_relevance 必须是 {LOSS_RELEVANCE_NONE}（测结构非性能），得到 {}",
            report.certificate.loss_relevance
        ));
    }
    if report.planted_weights.len() != report.truth_rows.len() {
        violations.push("种植权重数与真值行数不一致".into());
    }
    for (weight, truth) in report.planted_weights.iter().zip(&report.truth_rows) {
        if weight.name != truth.location {
            violations.push(format!("权重 {} 与真值位置 {} 不对应", weight.name, truth.location));
        }
        if (weight.mean_abs_truth - truth.expected_value).abs() > 1e-12 {
            violations.push(format!("权重 {} 构造真值与真值行不一致", weight.name));
        }
        if truth.tolerance <= 0.0 {
            violations.push(format!("权重 {} 真值容差必须 > 0", weight.name));
        }
    }
    let recomputed = match run_topology_real(&report.request) {
        Ok(recomputed) => recomputed,
        Err(error) => {
            violations.push(format!("重算失败：{}", error.reason()));
            return violations;
        }
    };
    if report.architecture != recomputed.architecture {
        violations.push("架构拓扑与复算结果不一致".into());
    }
    if report.meta != recomputed.meta {
        violations.push("拓扑元数据与复算结果不一致".into());
    }
    if report.readouts != recomputed.readouts {
        violations.push("架构结构读数与复算结果不一致".into());
    }
    if report.planted_weights != recomputed.planted_weights {
        violations.push("种植权重与复算结果不一致".into());
    }
    if report.truth_rows != recomputed.truth_rows {
        violations.push("构造真值与复算结果不一致".into());
    }
    if report.planting_note != recomputed.planting_note {
        violations.push("种植披露与复算结果不一致".into());
    }
    if report.certificate != recomputed.certificate {
        violations.push("拓扑真实证书与复算结果不一致".into());
    }
    if report.undetermined != recomputed.undetermined {
        violations.push("未确定量清单与复算结果不一致".into());
    }
    // 三态一致性：标了 undetermined 就不能同时给 total_params 定值（不补 0 冒充）；反之亦然。
    let has_total = report.readouts.iter().any(|r| r.quantity == "total_params");
    if report.undetermined.iter().any(|q| q == "total_params") && has_total {
        violations.push("total_params 标 undetermined 却仍给定值（违反三态纪律）".into());
    }
    if report.undetermined.is_empty() && !has_total {
        violations.push("无未确定量却缺 total_params 读数".into());
    }
    let mut claimed = report.clone();
    let digest = std::mem::take(&mut claimed.topology_real_digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("报告摘要与内容不一致".into());
    }
    violations
}
