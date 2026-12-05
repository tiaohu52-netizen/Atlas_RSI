//! 处方契约的 JSON Schema 生成。
//!
//! 唯一源头是 Rust 类型（`schemars`），CLI 只负责落盘；手写一份同名 schema
//! 就是制造漂移。`atlas schema` 管的是 PROTOCOL 的 bundle/snapshot/scene/protocol，
//! 这里只管训练处方的契约，入口分离，避免一个 `--kind` 同时接受两套互不相干的类型。

use schemars::schema_for;
use serde_json::Value;

use crate::activation::{ActivationComparison, ActivationComparisonInput, SCHEMA_ACTIVATION_COMPARISON, SCHEMA_ACTIVATION_COMPARISON_INPUT};
use crate::audit::trace::{TrajectoryTrace, SCHEMA_TRAJ_TRACE};
use crate::audit::types::{AuditArtifact, AuditMap, SCHEMA_AUDIT, SCHEMA_AUDIT_MAP};
use crate::calibrate::{Calibration, CalibrationRequest, SCHEMA_CALIBRATION, SCHEMA_CALIBRATION_REQUEST};
use crate::coupling::{
    CouplingMaps, CouplingProblem, CouplingRoute, CouplingRouteRequest, CouplingSolution,
    SCHEMA_COUPLING_MAPS, SCHEMA_COUPLING_PROBLEM, SCHEMA_COUPLING_ROUTE,
    SCHEMA_COUPLING_ROUTE_REQUEST, SCHEMA_COUPLING_SOLUTION,
};
use crate::fitness::{
    Fitness, FitnessMeasurement, FitnessThresholds, NullBandArtifact, SCHEMA_FITNESS,
    SCHEMA_FITNESS_TEST, SCHEMA_FITNESS_THRESHOLDS, SCHEMA_NULL_BAND,
};
use crate::fitness::{NullBandRequest, SCHEMA_NULL_BAND_REQUEST};
use crate::fusion::{FusionCka, FusionPlan, FusionThresholds, SCHEMA_FUSION_CKA, SCHEMA_FUSION_PLAN, SCHEMA_FUSION_THRESHOLDS};
use crate::gates::{ScreenRequest, SCHEMA_SCREEN_REQUEST};
use crate::ideal::{IdealArtifact, IdealRequest, SCHEMA_IDEAL, SCHEMA_IDEAL_REQUEST};
use crate::ideal_traj::{
    IdealTrajectoryArtifact, IdealTrajRequest, SCHEMA_IDEAL_TRAJ, SCHEMA_IDEAL_TRAJ_REQUEST,
};
use crate::merge::{
    MergeResult, MergeStatus, NamedTensorMap, TaskVector, TaskVectorMetrics, TensorMap,
};
use crate::ngram::{NgramEval, SCHEMA_NGRAM_EVALUATION};
use crate::plan::{TrainingPlan, SCHEMA_TRAINING_PLAN};
use crate::probe::{ProbeArtifact, SCHEMA_PROBE};
use crate::profile::{CorpusProfile, ProfileRequest, SCHEMA_CORPUS_PROFILE, SCHEMA_PROFILE_REQUEST};
use crate::stream::{TokenStreamArtifact, SCHEMA_TOKEN_STREAM};
use crate::projection::{
    ProjectionProblem, ProjectionSolution, ProjectionSolveRequest, SCHEMA_PROJECTION_PROBLEM,
    SCHEMA_PROJECTION_SOLUTION, SCHEMA_PROJECTION_SOLVE_REQUEST,
};
use crate::variance::{VarianceDecomposition, VarianceSet, SCHEMA_VARIANCE, SCHEMA_VARIANCE_SET};
use crate::verdict::{
    FieldProbeArtifact, OperatorRegistryFile, Verdict, SCHEMA_FIELD_PROBE,
    SCHEMA_OPERATOR_REGISTRY, SCHEMA_VERDICT,
};

/// 合并分析请求的 schema 标识；请求里给出基座与各任务张量。
pub const SCHEMA_MERGE_ANALYSIS_REQUEST: &str = "atlas.merge_analysis_request/1";
/// 合并分析结果的 schema 标识；产物按可选段给出各合并法的读数。
pub const SCHEMA_MERGE_ANALYSIS_RESULT: &str = "atlas.merge_analysis_result/1";

/// Caller-supplied tensors and parameters for merge analysis.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct MergeAnalysisRequest {
    /// 基座张量集合；任务向量由基座与任务张量逐元素相减得到。
    pub base: TensorMap,
    /// 每个任务一组命名张量，顺序决定合并顺序。
    pub tasks: Vec<NamedTensorMap>,
    /// 各任务的合并权重；须有限且非负，加权平均按总和归一。
    pub weights: Vec<f64>,
    /// TIES 的裁剪密度，取值 `[0,1]`，按每张量保留绝对值最大的这一比例。
    pub ties_density: f64,
    /// DARE 的丢弃概率，取值 `[0,1]`；1 表示整张量丢弃。
    pub dare_drop_probability: f64,
    /// DARE 随机掩码的种子；同一 seed 复跑得到同一掩码。
    pub seed: u64,
}

/// Optional outputs from merge analysis; unavailable computations remain absent.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct MergeAnalysisResult {
    /// 逐任务的向量读数；该段缺失表示没算出。
    pub task_vectors: Option<Vec<TaskVector>>,
    /// 加权平均合并的读数。
    pub weighted_soup: Option<MergeResult>,
    /// TIES 合并的读数。
    pub ties: Option<MergeResult>,
    /// 每个丢弃概率下的 DARE 读数序列。
    pub dare: Option<Vec<MergeResult>>,
    /// 任务向量指标（范数、余弦等）。
    pub metrics: Option<TaskVectorMetrics>,
    /// 整体状态词；空输入、全丢弃、零范数等终态由它区分。
    pub status: MergeStatus,
    /// 非 ready 时的原因。
    pub error: Option<String>,
}

/// 可导出的处方契约类型。
pub const SCHEMA_KINDS: [&str; 43] = [
    "cooperative_edit_recipe",
    "cooperative_edit_study",
    "corpus_profile",
    "probe",
    "ideal",
    "ideal_traj",
    "training_plan",
    "calibration",
    "verdict",
    "fitness",
    "projection_problem",
    "projection_solution",
    "operator_registry",
    "field_probe",
    "variance_set",
    "variance_decomposition",
    "traj_trace",
    "audit",
    "null_band",
    "fitness_test",
    "fusion_plan",
    "coupling_problem",
    "coupling_solution",
    "coupling_route",
    "coupling_maps",
    "audit_map",
    "fitness_thresholds",
    "ngram_evaluation",
    "projection_solve_request",
    "token_stream",
    "ideal_request",
    "ideal_traj_request",
    "profile_request",
    "screen_request",
    "null_band_request",
    "fusion_thresholds",
    "fusion_capture",
    "coupling_route_request",
    "calibration_request",
    "merge_analysis_request",
    "merge_analysis_result",
    "activation_comparison_input",
    "activation_comparison",
];

/// kind ↔ schema id 对照表。
///
/// `atlas check` 靠它从产物自带的 `schema` 字段反查种类；只抄一半的对照表
/// 会让产物被判成 `unknown` 并降级。表与 [`schema_of`] 的一致性由单元测试守住。
pub const SCHEMA_IDS: [(&str, &str); 43] = [
    ("cooperative_edit_recipe", crate::cooperative_edit::SCHEMA_COOPERATIVE_EDIT_RECIPE),
    ("cooperative_edit_study", atlas_core::cooperative_edit::SCHEMA_COOPERATIVE_EDIT_STUDY),
    ("corpus_profile", SCHEMA_CORPUS_PROFILE),
    ("probe", SCHEMA_PROBE),
    ("ideal", SCHEMA_IDEAL),
    ("ideal_traj", SCHEMA_IDEAL_TRAJ),
    ("training_plan", SCHEMA_TRAINING_PLAN),
    ("calibration", SCHEMA_CALIBRATION),
    ("verdict", SCHEMA_VERDICT),
    ("fitness", SCHEMA_FITNESS),
    ("projection_problem", SCHEMA_PROJECTION_PROBLEM),
    ("projection_solution", SCHEMA_PROJECTION_SOLUTION),
    ("operator_registry", SCHEMA_OPERATOR_REGISTRY),
    ("field_probe", SCHEMA_FIELD_PROBE),
    ("variance_set", SCHEMA_VARIANCE_SET),
    ("variance_decomposition", SCHEMA_VARIANCE),
    ("traj_trace", SCHEMA_TRAJ_TRACE),
    ("audit", SCHEMA_AUDIT),
    ("null_band", SCHEMA_NULL_BAND),
    ("fitness_test", SCHEMA_FITNESS_TEST),
    ("fusion_plan", SCHEMA_FUSION_PLAN),
    ("coupling_problem", SCHEMA_COUPLING_PROBLEM),
    ("coupling_solution", SCHEMA_COUPLING_SOLUTION),
    ("coupling_route", SCHEMA_COUPLING_ROUTE),
    ("coupling_maps", SCHEMA_COUPLING_MAPS),
    ("audit_map", SCHEMA_AUDIT_MAP),
    ("fitness_thresholds", SCHEMA_FITNESS_THRESHOLDS),
    ("ngram_evaluation", SCHEMA_NGRAM_EVALUATION),
    ("projection_solve_request", SCHEMA_PROJECTION_SOLVE_REQUEST),
    ("token_stream", SCHEMA_TOKEN_STREAM),
    ("ideal_request", SCHEMA_IDEAL_REQUEST),
    ("ideal_traj_request", SCHEMA_IDEAL_TRAJ_REQUEST),
    ("profile_request", SCHEMA_PROFILE_REQUEST),
    ("screen_request", SCHEMA_SCREEN_REQUEST),
    ("null_band_request", SCHEMA_NULL_BAND_REQUEST),
    ("fusion_thresholds", SCHEMA_FUSION_THRESHOLDS),
    ("fusion_capture", SCHEMA_FUSION_CKA),
    ("coupling_route_request", SCHEMA_COUPLING_ROUTE_REQUEST),
    ("calibration_request", SCHEMA_CALIBRATION_REQUEST),
    ("merge_analysis_request", SCHEMA_MERGE_ANALYSIS_REQUEST),
    ("merge_analysis_result", SCHEMA_MERGE_ANALYSIS_RESULT),
    ("activation_comparison_input", SCHEMA_ACTIVATION_COMPARISON_INPUT),
    ("activation_comparison", SCHEMA_ACTIVATION_COMPARISON),
];

/// 由产物里的 `schema` 标识反查产物 kind；未知标识返回 `None`。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 None。
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "corpus_profile" => serde_json::to_value(schema_for!(CorpusProfile)),
        "probe" => serde_json::to_value(schema_for!(ProbeArtifact)),
        "ideal" => serde_json::to_value(schema_for!(IdealArtifact)),
        "ideal_traj" => serde_json::to_value(schema_for!(IdealTrajectoryArtifact)),
        "training_plan" => serde_json::to_value(schema_for!(TrainingPlan)),
        "calibration" => serde_json::to_value(schema_for!(Calibration)),
        "verdict" => serde_json::to_value(schema_for!(Verdict)),
        "fitness" => serde_json::to_value(schema_for!(Fitness)),
        "projection_problem" => serde_json::to_value(schema_for!(ProjectionProblem)),
        "projection_solution" => serde_json::to_value(schema_for!(ProjectionSolution)),
        "operator_registry" => serde_json::to_value(schema_for!(OperatorRegistryFile)),
        "field_probe" => serde_json::to_value(schema_for!(FieldProbeArtifact)),
        "variance_set" => serde_json::to_value(schema_for!(VarianceSet)),
        "variance_decomposition" => serde_json::to_value(schema_for!(VarianceDecomposition)),
        "traj_trace" => serde_json::to_value(schema_for!(TrajectoryTrace)),
        "audit" => serde_json::to_value(schema_for!(AuditArtifact)),
        "null_band" => serde_json::to_value(schema_for!(NullBandArtifact)),
        "fitness_test" => serde_json::to_value(schema_for!(FitnessMeasurement)),
        "fusion_plan" => serde_json::to_value(schema_for!(FusionPlan)),
        "coupling_problem" => serde_json::to_value(schema_for!(CouplingProblem)),
        "coupling_solution" => serde_json::to_value(schema_for!(CouplingSolution)),
        "coupling_route" => serde_json::to_value(schema_for!(CouplingRoute)),
        "coupling_maps" => serde_json::to_value(schema_for!(CouplingMaps)),
        "audit_map" => serde_json::to_value(schema_for!(AuditMap)),
        "fitness_thresholds" => serde_json::to_value(schema_for!(FitnessThresholds)),
        "ngram_evaluation" => serde_json::to_value(schema_for!(NgramEval)),
        "projection_solve_request" => serde_json::to_value(schema_for!(ProjectionSolveRequest)),
        "token_stream" => serde_json::to_value(schema_for!(TokenStreamArtifact)),
        "ideal_request" => serde_json::to_value(schema_for!(IdealRequest)),
        "ideal_traj_request" => serde_json::to_value(schema_for!(IdealTrajRequest)),
        "cooperative_edit_recipe" => serde_json::to_value(schema_for!(crate::cooperative_edit::EditRecipe)),
        "cooperative_edit_study" => serde_json::to_value(schema_for!(atlas_core::cooperative_edit::CooperativeStudy)),
        "profile_request" => serde_json::to_value(schema_for!(ProfileRequest)),
        "screen_request" => serde_json::to_value(schema_for!(ScreenRequest)),
        "null_band_request" => serde_json::to_value(schema_for!(NullBandRequest)),
        "fusion_thresholds" => serde_json::to_value(schema_for!(FusionThresholds)),
        "fusion_capture" => serde_json::to_value(schema_for!(FusionCka)),
        "coupling_route_request" => serde_json::to_value(schema_for!(CouplingRouteRequest)),
        "calibration_request" => serde_json::to_value(schema_for!(CalibrationRequest)),
        "merge_analysis_request" => serde_json::to_value(schema_for!(MergeAnalysisRequest)),
        "merge_analysis_result" => serde_json::to_value(schema_for!(MergeAnalysisResult)),
        "activation_comparison_input" => serde_json::to_value(schema_for!(ActivationComparisonInput)),
        "activation_comparison" => serde_json::to_value(schema_for!(ActivationComparison)),
        _ => return None,
    };
    schema.ok()
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
