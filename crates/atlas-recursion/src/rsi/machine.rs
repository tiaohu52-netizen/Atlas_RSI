//! 在同一次实验中运行存储选择、尺度公式发现和标本共进化。
//!
//! 存储比较字节数和重构误差。尺度公式在开发数据上选择，并在封存尺度上比较。
//! 共进化报告保存挑战表现和旧任务的比较结果。

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::coevolution::{
    coevolution_violations, run_coevolution, CoevolutionReport, CoevolutionRequest,
};
use crate::rsi::emergence::{
    run_emergence, synthetic_matrix, EmergenceFamily, EmergenceReport, EmergenceRequest,
    SCHEMA_EMERGENCE_REQUEST,
};
use crate::rsi::env::RsiError;
use crate::rsi::storage::{
    run_storage, BaseCodec, CompressionPlan, ResidualCodec, StorageReport, StorageRequest,
    StorageTensor, SCHEMA_STORAGE_REQUEST,
};

/// 整机请求契约。
pub const SCHEMA_MACHINE_REQUEST: &str = "atlas.machine_request/1";
/// 整机报告契约。
pub const SCHEMA_MACHINE_REPORT: &str = "atlas.machine_report/1";

/// 一份可复现的整机请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MachineRequest {
    /// 契约 id。
    pub schema: String,
    /// 真实存储候选。
    pub storage: StorageRequest,
    /// 跨规模统计实验。
    pub emergence: EmergenceRequest,
    /// 既有虚构模型 ↔ Atlas 共进化。
    pub coevolution: CoevolutionRequest,
    /// dev 选择和 sealed 裁决共用的总 bits/param 上限，包含元数据。
    pub storage_budget_bits_per_parameter: f64,
    /// dev 选择和 sealed 裁决共用的最大相对 Frobenius 误差。
    pub storage_max_relative_error: f64,
}

impl MachineRequest {
    /// 小规模、可复算的整机标准配置；所有实验常数都显式进入请求。
    pub fn standard(seed: u64) -> Self {
        let families = vec![
            EmergenceFamily {
                name: "iid".into(),
                kind: "iid_gaussian".into(),
                planted_rank: 1,
                noise_scale: 0.0,
                density: 1.0,
            },
            EmergenceFamily {
                name: "rank2".into(),
                kind: "low_rank_plus_noise".into(),
                planted_rank: 2,
                noise_scale: 0.05,
                density: 1.0,
            },
        ];
        let probe_plan = CompressionPlan {
            id: "affine4_g16".into(),
            base: BaseCodec::GroupAffine {
                bits: 4,
                group_size: 16,
            },
            residual: ResidualCodec::None,
        };
        let plans = vec![
            CompressionPlan {
                id: "bf16".into(),
                base: BaseCodec::Bf16,
                residual: ResidualCodec::None,
            },
            CompressionPlan {
                id: "affine8_g16".into(),
                base: BaseCodec::GroupAffine {
                    bits: 8,
                    group_size: 16,
                },
                residual: ResidualCodec::None,
            },
            probe_plan.clone(),
            CompressionPlan {
                id: "affine4_sparse1_g16".into(),
                base: BaseCodec::GroupAffine {
                    bits: 4,
                    group_size: 16,
                },
                residual: ResidualCodec::SparseBf16 {
                    group_size: 16,
                    per_group: 1,
                },
            },
            CompressionPlan {
                id: "codebook8_sparse1_g16".into(),
                base: BaseCodec::Codebook {
                    clusters: 8,
                    iterations: 6,
                },
                residual: ResidualCodec::SparseBf16 {
                    group_size: 16,
                    per_group: 1,
                },
            },
            CompressionPlan {
                id: "affine4_ternary_g16".into(),
                base: BaseCodec::GroupAffine {
                    bits: 4,
                    group_size: 16,
                },
                residual: ResidualCodec::GroupTernary { group_size: 16 },
            },
        ];
        let mut tensors = Vec::new();
        for family in &families {
            for split in ["dev", "sealed"] {
                for replicate in 0..2usize {
                    let tensor_seed = seed
                        .wrapping_add(if split == "dev" { 0x5100 } else { 0x7100 })
                        .wrapping_add(replicate as u64 * 97);
                    tensors.push(StorageTensor {
                        id: format!("{}-{split}-{replicate}", family.name),
                        family: family.name.clone(),
                        split: split.into(),
                        rows: 12,
                        cols: 24,
                        values: synthetic_matrix(family, 12, 24, tensor_seed)
                            .expect("标准整机矩阵声明有效"),
                    });
                }
            }
        }
        Self {
            schema: SCHEMA_MACHINE_REQUEST.into(),
            storage: StorageRequest {
                schema: SCHEMA_STORAGE_REQUEST.into(),
                tensors,
                plans,
            },
            emergence: EmergenceRequest {
                schema: SCHEMA_EMERGENCE_REQUEST.into(),
                seed,
                families,
                calibration_widths: vec![4, 6, 8],
                dev_widths: vec![10, 12],
                sealed_widths: vec![16, 24, 32, 48, 64],
                aspect_ratio: 4,
                replicates: 2,
                targets: vec![
                    "parameter_kurtosis".into(),
                    "spectral_participation_ratio".into(),
                    "spectral_stable_rank".into(),
                    "spectral_entropy".into(),
                    "quantization_relative_mse".into(),
                ],
                probe_plan,
                min_sealed_gain: 0.05,
                spectral_relative_tolerance: 1e-10,
                spectral_entropy_floor: 1e-12,
                spectral_top_k: 4,
                // 标准整机不声明二阶扫描：既有三条证据链字节不变；扫描轮经
                // 显式 request.json 声明（参数外置）。
                aspect_scans: Vec::new(),
                bootstrap_ci: false,
            },
            coevolution: CoevolutionRequest::standard(seed),
            storage_budget_bits_per_parameter: 13.0,
            storage_max_relative_error: 0.75,
        }
    }
}

/// 一个计划在某个族 × split 上的真实聚合读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StorageAggregate {
    /// 计划 id。
    pub plan_id: String,
    /// 聚合参数数与字节数。
    pub parameters: usize,
    /// 总字节。
    pub total_bytes: u64,
    /// 实际总 bits/param。
    pub bits_per_parameter: f64,
    /// 跨张量 RMSE。
    pub rmse: f64,
    /// 跨张量相对 Frobenius 误差。
    pub relative_frobenius_error: Option<f64>,
}

/// 一个结构族的存储方案换代结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StorageSelection {
    /// 族 id。
    pub family: String,
    /// dev 满足字节与误差约束的计划。
    pub eligible_plan_ids: Vec<String>,
    /// dev 选出的计划；没有可行项时为 None。
    pub selected_plan_id: Option<String>,
    /// dev 选择依据。
    pub dev: Option<StorageAggregate>,
    /// sealed 最终读数。
    pub sealed: Option<StorageAggregate>,
    /// BF16 incumbent 的 sealed 读数。
    pub bf16_sealed: Option<StorageAggregate>,
    /// 是否满足 sealed 预算、误差并严格减少字节。
    pub accepted: bool,
    /// accepted / rejected_on_sealed / no_feasible_plan / incumbent_retained。
    pub status: String,
    /// 证据化陈述。
    pub statement: String,
}

/// 一条整机级结论，状态与证据范围随结论保存。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MachineConclusion {
    /// storage / scaling / coevolution。
    pub domain: String,
    /// 结论定位 id。
    pub id: String,
    /// 与来源阶段一致的状态。
    pub status: String,
    /// 限定范围内的结论。
    pub statement: String,
}

/// 不跨单位相加的机器成本账。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MachineCost {
    /// 真实 tensor × plan 编码次数。
    pub storage_encodings: usize,
    /// 精确谱分解次数。
    pub spectral_evaluations: u64,
    /// 真实量化探针次数。
    pub compression_probes: u64,
    /// 拟合的族 × 指标 × 候选公式数。
    pub formula_fits: usize,
    /// RSI 候选评估数。
    pub rsi_candidate_evaluations: usize,
    /// 投影似然评估数。
    pub projection_likelihood_evaluations: usize,
}

/// 整机报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MachineReport {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: MachineRequest,
    /// 存储原始证据。
    pub storage: StorageReport,
    /// dev 选择与 sealed 裁决。
    pub storage_selections: Vec<StorageSelection>,
    /// 规模统计原始证据与公式结论。
    pub emergence: EmergenceReport,
    /// 双向共进化原始证据。
    pub coevolution: CoevolutionReport,
    /// 分类成本。
    pub cost: MachineCost,
    /// 各轴独立计数，不合成总分。
    pub accepted_storage_families: usize,
    /// sealed 泛化公式数。
    pub accepted_scaling_formulas: usize,
    /// Atlas 改进数。
    pub accepted_atlas_improvements: usize,
    /// 未闭合构造缺口数。
    pub open_gaps: usize,
    /// 机器结论索引。
    pub conclusions: Vec<MachineConclusion>,
    /// 动作边界。
    pub action_boundary: String,
    /// 整机摘要。
    pub machine_digest: String,
}

fn aggregate(
    report: &StorageReport,
    family: &str,
    split: &str,
    plan_id: &str,
) -> Option<StorageAggregate> {
    let mut parameters = 0usize;
    let mut total_bytes = 0u64;
    let mut squared_error = 0.0;
    let mut original_energy = 0.0;
    let mut found = false;
    for tensor in &report.tensors {
        if tensor.family != family || tensor.split != split {
            continue;
        }
        let measurement = tensor
            .measurements
            .iter()
            .find(|measurement| measurement.plan_id == plan_id)?;
        found = true;
        parameters += tensor.parameters;
        total_bytes += measurement.total_bytes;
        squared_error += measurement.squared_error;
        original_energy += measurement.original_energy;
    }
    if !found || parameters == 0 {
        return None;
    }
    Some(StorageAggregate {
        plan_id: plan_id.into(),
        parameters,
        total_bytes,
        bits_per_parameter: total_bytes as f64 * 8.0 / parameters as f64,
        rmse: (squared_error / parameters as f64).sqrt(),
        relative_frobenius_error: (original_energy > 0.0)
            .then_some((squared_error / original_energy).sqrt()),
    })
}

fn select_storage(request: &MachineRequest, report: &StorageReport) -> Vec<StorageSelection> {
    let families: BTreeSet<String> = report
        .tensors
        .iter()
        .map(|tensor| tensor.family.clone())
        .collect();
    let bf16_id = request
        .storage
        .plans
        .iter()
        .find(|plan| matches!(plan.base, BaseCodec::Bf16))
        .map(|plan| plan.id.clone());
    let mut selections = Vec::new();
    for family in families {
        let mut eligible: Vec<StorageAggregate> = request
            .storage
            .plans
            .iter()
            .filter_map(|plan| aggregate(report, &family, "dev", &plan.id))
            .filter(|candidate| {
                candidate.bits_per_parameter <= request.storage_budget_bits_per_parameter
                    && candidate.relative_frobenius_error.is_some_and(|error| {
                        error <= request.storage_max_relative_error
                    })
            })
            .collect();
        eligible.sort_by(|left, right| {
            left.relative_frobenius_error
                .unwrap_or(f64::INFINITY)
                .total_cmp(&right.relative_frobenius_error.unwrap_or(f64::INFINITY))
                .then(
                    left.bits_per_parameter
                        .total_cmp(&right.bits_per_parameter),
                )
                .then(left.plan_id.cmp(&right.plan_id))
        });
        let eligible_plan_ids = eligible.iter().map(|item| item.plan_id.clone()).collect();
        let dev = eligible.first().cloned();
        let selected_plan_id = dev.as_ref().map(|item| item.plan_id.clone());
        let sealed = dev
            .as_ref()
            .and_then(|item| aggregate(report, &family, "sealed", &item.plan_id));
        let bf16_sealed = bf16_id
            .as_deref()
            .and_then(|id| aggregate(report, &family, "sealed", id));
        let within_sealed = sealed.as_ref().is_some_and(|candidate| {
            candidate.bits_per_parameter <= request.storage_budget_bits_per_parameter
                && candidate.relative_frobenius_error.is_some_and(|error| {
                    error <= request.storage_max_relative_error
                })
        });
        let smaller = match (&sealed, &bf16_sealed) {
            (Some(candidate), Some(baseline)) => candidate.total_bytes < baseline.total_bytes,
            _ => false,
        };
        let is_bf16 = selected_plan_id.as_ref() == bf16_id.as_ref();
        let accepted = within_sealed && smaller && !is_bf16;
        let status = if dev.is_none() {
            "no_feasible_plan"
        } else if is_bf16 {
            "incumbent_retained"
        } else if accepted {
            "accepted"
        } else {
            "rejected_on_sealed"
        };
        let statement = match (&selected_plan_id, &sealed, &bf16_sealed) {
            (Some(id), Some(sealed), Some(baseline)) => format!(
                "family={family}: dev-selected={id}; sealed={:.6} bits/param, relative_error={:?}, bytes={}; bf16 bytes={}; status={status}",
                sealed.bits_per_parameter,
                sealed.relative_frobenius_error,
                sealed.total_bytes,
                baseline.total_bytes
            ),
            _ => format!("family={family}: no feasible dev storage plan; status={status}"),
        };
        selections.push(StorageSelection {
            family,
            eligible_plan_ids,
            selected_plan_id,
            dev,
            sealed,
            bf16_sealed,
            accepted,
            status: status.into(),
            statement,
        });
    }
    selections
}

/// 一次运行完整 Atlas 机器。
pub fn run_machine(request: &MachineRequest) -> Result<MachineReport, RsiError> {
    if request.schema != SCHEMA_MACHINE_REQUEST
        || !request.storage_budget_bits_per_parameter.is_finite()
        || request.storage_budget_bits_per_parameter <= 0.0
        || !request.storage_max_relative_error.is_finite()
        || request.storage_max_relative_error < 0.0
    {
        return Err(RsiError::Invalid("machine schema 或存储裁决阈值无效".into()));
    }
    if !request
        .storage
        .plans
        .iter()
        .any(|plan| matches!(plan.base, BaseCodec::Bf16))
    {
        return Err(RsiError::Invalid(
            "machine 需要一个 BF16 incumbent 作为真实字节基线".into(),
        ));
    }
    let storage = run_storage(&request.storage)?;
    let storage_selections = select_storage(request, &storage);
    let emergence = run_emergence(&request.emergence)?;
    let coevolution = run_coevolution(&request.coevolution)?;
    let accepted_storage_families = storage_selections
        .iter()
        .filter(|selection| selection.accepted)
        .count();
    let accepted_scaling_formulas = emergence
        .conclusions
        .iter()
        .filter(|conclusion| conclusion.status == "accepted_held_out_scaling")
        .count();
    let accepted_atlas_improvements = coevolution.accepted_atlas_improvements;
    let open_gaps = coevolution.open_atlas_gaps;
    let mut conclusions = Vec::new();
    for selection in &storage_selections {
        conclusions.push(MachineConclusion {
            domain: "storage".into(),
            id: selection.family.clone(),
            status: selection.status.clone(),
            statement: selection.statement.clone(),
        });
    }
    for conclusion in &emergence.conclusions {
        conclusions.push(MachineConclusion {
            domain: "scaling".into(),
            id: format!("{}/{}", conclusion.family, conclusion.target),
            status: conclusion.status.clone(),
            statement: conclusion.statement.clone(),
        });
    }
    let champion_digest = coevolution
        .rounds
        .iter()
        .rev()
        .find_map(|round| round.atlas.as_ref())
        .map(|atlas| atlas.retained_champion.digest())
        .unwrap_or_else(|| "no_atlas_response".into());
    conclusions.push(MachineConclusion {
        domain: "coevolution".into(),
        id: "atlas-champion".into(),
        status: if accepted_atlas_improvements > 0 && open_gaps == 0 {
            "accepted"
        } else {
            "not_closed"
        }
        .into(),
        statement: format!(
            "accepted_atlas_improvements={accepted_atlas_improvements}; open_gaps={open_gaps}; champion_digest={champion_digest}"
        ),
    });
    let cost = MachineCost {
        storage_encodings: storage
            .tensors
            .iter()
            .map(|tensor| tensor.measurements.len())
            .sum(),
        spectral_evaluations: emergence.spectral_evaluations,
        compression_probes: emergence.compression_probes,
        formula_fits: emergence
            .conclusions
            .iter()
            .map(|conclusion| conclusion.candidates.len())
            .sum(),
        rsi_candidate_evaluations: coevolution
            .rounds
            .iter()
            .filter_map(|round| round.atlas.as_ref())
            .map(|atlas| atlas.rsi_report.meta_utility.candidates_evaluated)
            .sum(),
        projection_likelihood_evaluations: coevolution
            .constructor_projection
            .likelihood_evaluations
            + coevolution.atlas_projection.likelihood_evaluations,
    };
    let mut report = MachineReport {
        schema: SCHEMA_MACHINE_REPORT.into(),
        request: request.clone(),
        storage,
        storage_selections,
        emergence,
        coevolution,
        cost,
        accepted_storage_families,
        accepted_scaling_formulas,
        accepted_atlas_improvements,
        open_gaps,
        conclusions,
        action_boundary: "仅更新本次运行中的机器配置与实验内冠军；不改写 Atlas 仓库源码、外部模型或部署状态"
            .into(),
        machine_digest: String::new(),
    };
    report.machine_digest = sha256_text(&canonical(&report));
    Ok(report)
}

/// 从整机请求复算一次，并核对既有共进化内部契约。
pub fn machine_violations(report: &MachineReport) -> Vec<String> {
    let mut out = coevolution_violations(&report.coevolution);
    match run_machine(&report.request) {
        Ok(recomputed) => {
            if canonical(&recomputed) != canonical(report) {
                out.push("machine 报告与整机复算不一致".into());
            }
        }
        Err(error) => out.push(format!("machine 复算失败：{}", error.reason())),
    }
    out
}

#[cfg(test)]
mod tests;
