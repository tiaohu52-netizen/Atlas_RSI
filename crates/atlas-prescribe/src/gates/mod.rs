//! 五闸门筛选（TRAINING_PLAN §5）：reachability → tax → headroom → profile → 可辨识性。
//!
//! 这里的每个量都只来自 `atlas.probe/1`、`atlas.corpus_profile/1` 与零训练参照，
//! 不读训练结果，也不调用模型。**顺序是硬约束**：前一层硬失败的方法不进入后一层比较；
//! 缺测量时显式写 `coverage_gap`，不补默认值。
//!
//! M1 的边界：
//! - 低秩算子的 reachability 是「残差流可加」的结构事实（1.0），
//!   秩限制放在 tax/headroom 里，不冒充不可达；
//! - n-gram 的 reachability 是留出 token 覆盖（OOV 真的不可达）；
//! - 分档剖面只测 R0/R1/R2/R5，R3/R4 显式缺失；
//! - n-gram 没有随机表匹配 null，因此只报 headroom，不给 identifiable。

mod assemble;
mod estimate;
mod lora;
mod metrics;
mod needs;
mod ngram;
mod projection;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::calibrate::Calibration;
use crate::ideal::IdealArtifact;
use crate::ideal_traj::IdealTrajectoryArtifact;
use crate::plan::{Budget, Objective, TrainingPlan};
use crate::probe::{ProbeArtifact, SCHEMA_PROBE};
use crate::profile::{CorpusProfile, SCHEMA_CORPUS_PROFILE};
use crate::projection::ProjectionSolution;

pub use needs::RungNeeds;

/// M1 已测档位。
pub const MEASURED_RUNGS: [&str; 4] = ["R0", "R1", "R2", "R5"];
/// M1 未测档位。
pub const UNMEASURED_RUNGS: [&str; 2] = ["R3", "R4"];

/// 筛选错误。
#[derive(Debug, thiserror::Error)]
pub enum GateError {
    /// 探针自检失败。
    #[error("探针不合格：{0}")]
    Probe(String),
    /// 画像与探针不是同一格。
    #[error("探针/画像不是同一格：{0}")]
    Identity(String),
    /// 目标档位为空。
    #[error("目标档位为空：处方必须预注册 target_rungs")]
    NoTarget,
    /// 校准维度不对。
    #[error("校准不可用：{0}")]
    Calibration(String),
    /// 投影解与处方绑定不一致，或投影解不可消费。
    #[error("投影解不可消费：{0}")]
    Projection(String),
    /// 理想模型不可消费：自检或绑定失败。
    #[error("理想模型不可消费：{0}")]
    Ideal(String),
    /// 理想轨迹不可消费：自检、绑定或与理想模型不一致。
    #[error("理想轨迹不可消费：{0}")]
    IdealTraj(String),
    /// 缺测：输入里没有判定需要的读数。
    #[error("缺测：{0}")]
    Missing(String),
}

/// 筛选输入。
pub struct ScreenInput<'a> {
    /// 模型测量。
    pub probe: &'a ProbeArtifact,
    /// 语料画像。
    pub profile: &'a CorpusProfile,
    /// 可选校准。
    pub calibration: Option<&'a Calibration>,
    /// 可选零训练理想模型；提供时作为 n-gram 上限与可达性来源。
    pub ideal: Option<&'a IdealArtifact>,
    /// 可选理想轨迹；没有理想模型时作为 n-gram 支持率来源，并写入 References。
    pub ideal_traj: Option<&'a IdealTrajectoryArtifact>,
    /// 用户目标。
    pub objective: Objective,
    /// 可选的投影解；提供时作为结构前置门。
    pub projection: Option<&'a ProjectionSolution>,
    /// 创建时间。
    pub created_at: String,
    /// 输入回执。
    pub receipts: Vec<String>,
}

/// `atlas.screen_request/1` 的 schema 标识。
pub const SCHEMA_SCREEN_REQUEST: &str = "atlas.screen_request/1";

/// 组装处方的**目标与预算**参数（`atlas.screen_request/1`）。
///
/// 只装「用户阈值与预算」这一层：probe / profile / calibration / projection / ideal /
/// ideal_traj 都是别的步骤的产物，所以留成 operation 的独立端口，让组合能把它们
/// 用 step 输出绑进来（而不是塞进一个必须整体内联的请求包，那样中间产物就接不上了）。
///
/// 阈值与预算必须显式给出，不预设默认值。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ScreenRequest {
    /// 目标档位；必须非空（用户阈值，不预设）。
    pub target_rungs: Vec<String>,
    /// 不许退化的档位；可以为空。
    #[serde(default)]
    pub must_not_degrade: Vec<String>,
    /// 任务区域可达率下限；[0,1]。
    pub reachability_floor: f64,
    /// 显存预算（GiB）；正的有限数。
    pub vram_gib: f64,
    /// 时间预算（分钟）；正的有限数。
    pub minutes: f64,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
    /// 输入回执；组合里可留空，来源由 step 绑定提供。
    #[serde(default)]
    pub receipts: Vec<String>,
}

impl ScreenRequest {
    /// 校验阈值与预算，并组装 `Objective`；目标档位必须显式给出。
    pub fn validate(&self) -> Result<Objective, String> {
        if self.target_rungs.is_empty() {
            return Err("目标档位必须显式给出（真实参照不能预设）".to_string());
        }
        if !(0.0..=1.0).contains(&self.reachability_floor) {
            return Err("可达率下限必须在 [0,1]".to_string());
        }
        if !(self.vram_gib > 0.0 && self.vram_gib.is_finite()) {
            return Err("显存预算必须是正的有限数".to_string());
        }
        if !(self.minutes > 0.0 && self.minutes.is_finite()) {
            return Err("时间预算必须是正的有限数".to_string());
        }
        Ok(Objective {
            target_rungs: self.target_rungs.clone(),
            must_not_degrade: self.must_not_degrade.clone(),
            reachability_floor: self.reachability_floor,
            budget: Budget {
                vram_gib: self.vram_gib,
                minutes: self.minutes,
            },
            constraints: serde_json::json!({}),
        })
    }
}

/// 执行五闸门筛选并组装处方。
pub fn screen(input: ScreenInput<'_>) -> Result<TrainingPlan, GateError> {
    let probe = input.probe;
    let profile = input.profile;
    validate(input.probe, input.profile, &input.objective)?;
    if let Some(ideal) = input.ideal {
        crate::ideal::validate(ideal).map_err(GateError::Ideal)?;
        crate::ideal::validate_binding(ideal, probe, profile).map_err(GateError::Ideal)?;
    }
    if let Some(traj) = input.ideal_traj {
        crate::ideal_traj::validate(traj).map_err(GateError::IdealTraj)?;
        crate::ideal_traj::validate_binding(traj, probe).map_err(GateError::IdealTraj)?;
        if let Some(ideal) = input.ideal {
            crate::ideal_traj::validate_against_ideal(traj, ideal).map_err(GateError::IdealTraj)?;
        }
    }

    let needs = RungNeeds::compute(probe, profile);
    let st = metrics::low_rank_stats(probe);
    let coverage_gap = needs::coverage_gap(&input.objective);

    let lora = lora::candidate(
        probe,
        profile,
        &input.objective,
        input.calibration,
        &st,
        &needs,
    )?;
    let ngram = ngram::candidate(
        probe,
        profile,
        input.ideal,
        input.ideal_traj,
        &input.objective,
        &needs,
    )?;
    let projection = input
        .projection
        .map(|solution| {
            projection::check(
                solution,
                &projection::PlanBinding {
                    model_id: &input.probe.model.id,
                    weight_hash: &input.probe.model.weight_hash,
                    corpus_id: &input.probe.corpus.id,
                    corpus_path: &input.probe.corpus.path,
                    corpus_fingerprint: &input.probe.corpus.fingerprint,
                    target_rungs: &input.objective.target_rungs,
                },
            )
        })
        .transpose()?;

    Ok(assemble::plan(
        input,
        coverage_gap,
        vec![lora, ngram],
        projection,
    ))
}

fn validate(
    probe: &ProbeArtifact,
    profile: &CorpusProfile,
    objective: &Objective,
) -> Result<(), GateError> {
    probe.validate().map_err(GateError::Probe)?;
    if profile.schema != SCHEMA_CORPUS_PROFILE
        || probe.schema != SCHEMA_PROBE
        || profile.model_id != probe.model.id
        || profile.corpus_id != probe.corpus.id
    {
        return Err(GateError::Identity(format!(
            "profile(model={}, corpus={}) / probe(model={}, corpus={})",
            profile.model_id, profile.corpus_id, probe.model.id, probe.corpus.id
        )));
    }
    let stream_sha = probe.corpus.stream_sha256.trim_start_matches("sha256:");
    if profile.fingerprint.trim_start_matches("sha256:") != stream_sha {
        return Err(GateError::Identity(format!(
            "画像指纹 {} != 流哈希 {}",
            profile.fingerprint, probe.corpus.stream_sha256
        )));
    }
    if objective.target_rungs.is_empty() {
        return Err(GateError::NoTarget);
    }
    Ok(())
}
