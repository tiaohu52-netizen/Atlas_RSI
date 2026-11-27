//! Downstream n-gram, projection, fitness, coupling and variance.
//! These solvers do not execute training or invent missing references.

use crate::adapters::adapter::{
    failed as failure, operation, operation_with_optional, parse, serialize, ComponentAdapter,
};
use crate::{Component, Operation, OperationResult, TypedValue};
use atlas_prescribe::audit::AuditMap;
use atlas_prescribe::variance::{decompose, VarianceSet};
use serde_json::Value;
use std::collections::BTreeMap;

/// Downstream prescription families behind one adapter.
pub struct PrescribeComponents;

impl ComponentAdapter for PrescribeComponents {
    fn component(&self) -> Component {
        Component {
            id: "prescribe".into(),
            version: "1".into(),
            operations: vec![
                operation("prescribe", "edit_study", &[
                    ("recipe", atlas_prescribe::cooperative_edit::SCHEMA_COOPERATIVE_EDIT_RECIPE, "writable regions, corpus positions, budgets and acceptance limits"),
                    ("stream", atlas_prescribe::stream::SCHEMA_TOKEN_STREAM, "the original fingerprinted token stream"),
                    ("ideal", atlas_prescribe::ideal::SCHEMA_IDEAL, "frozen empirical model reference"),
                    ("ideal_traj", atlas_prescribe::ideal_traj::SCHEMA_IDEAL_TRAJ, "frozen acceptable-event rule")
                ], ("study", atlas_core::cooperative_edit::SCHEMA_COOPERATIVE_EDIT_STUDY, "study with independent fit, validation and audit partitions, ready for a resident model"), true, None),
                operation("prescribe", "ngram_eval", &[("train", "atlas.token_streams/1", "training token chapters"), ("holdout", "atlas.token_streams/1", "held-out token chapters"), ("order", atlas_assembly_contract::SCHEMA_VALUE_COUNT, "n-gram order"), ("vocab_size", atlas_assembly_contract::SCHEMA_VALUE_COUNT, "vocabulary size")], ("evaluation", atlas_prescribe::SCHEMA_NGRAM_EVALUATION, "held-out NLL and per-chapter values"), true, None),
                operation("prescribe", "fitness", &[("measurement", atlas_prescribe::fitness::SCHEMA_FITNESS_TEST, "measured fitness arm"), ("mode", atlas_assembly_contract::SCHEMA_VALUE_STRING, "arm operator"), ("thresholds", atlas_prescribe::fitness::SCHEMA_FITNESS_THRESHOLDS, "explicit thresholds"), ("registry", "atlas.operator_registry/1", "operator registry"), ("run", atlas_assembly_contract::SCHEMA_VALUE_STRING, "run id"), ("created_at", atlas_assembly_contract::SCHEMA_VALUE_STRING, "creation timestamp")], ("fitness", atlas_prescribe::fitness::SCHEMA_FITNESS, "measured fitness verdict"), true, None),
                operation("prescribe", "coupling", &[("problem", atlas_prescribe::coupling::SCHEMA_COUPLING_PROBLEM, "measured sufficient statistics"), ("run", atlas_assembly_contract::SCHEMA_VALUE_STRING, "run id"), ("created_at", atlas_assembly_contract::SCHEMA_VALUE_STRING, "creation timestamp")], ("solution", atlas_prescribe::coupling::SCHEMA_COUPLING_SOLUTION, "coupling solution and references"), true, None),
                operation("prescribe", "projection", &[("request", atlas_prescribe::projection::SCHEMA_PROJECTION_SOLVE_REQUEST, "problem, field, profile, measurement, registry and thresholds")], ("solution", atlas_prescribe::projection::SCHEMA_PROJECTION_SOLUTION, "projection cover solution"), true, None),
                operation_with_optional(
                    "prescribe",
                    "verdict",
                    &[
                        ("field", atlas_prescribe::verdict::SCHEMA_FIELD_PROBE, "投影场逐模块能量读数"),
                        ("registry", "atlas.operator_registry/1", "算子注册表（内建 + 带证据的外部条目）"),
                        ("operator", atlas_assembly_contract::SCHEMA_VALUE_STRING, "要判定的算子 id"),
                        ("struct_floor", atlas_assembly_contract::SCHEMA_VALUE_NUMBER, "结构覆盖下限"),
                        ("role_floor", atlas_assembly_contract::SCHEMA_VALUE_NUMBER, "单角色未覆盖占比上限"),
                        ("capacity_floor", atlas_assembly_contract::SCHEMA_VALUE_NUMBER, "容量下限"),
                        ("capacity_null_gap", atlas_assembly_contract::SCHEMA_VALUE_NUMBER, "容量与随机 null 的最小间隔"),
                        ("path_conflict_floor", atlas_assembly_contract::SCHEMA_VALUE_NUMBER, "路径冲突 cos 下限"),
                        ("support_floor", atlas_assembly_contract::SCHEMA_VALUE_NUMBER, "支撑可达下限"),
                        ("run", atlas_assembly_contract::SCHEMA_VALUE_STRING, "run id"),
                        ("created_at", atlas_assembly_contract::SCHEMA_VALUE_STRING, "创建时间"),
                    ],
                    &[("profile", atlas_prescribe::profile::SCHEMA_CORPUS_PROFILE, "语料画像；缺它 n-gram 支撑只能 needs_probe")],
                    ("verdict", atlas_prescribe::verdict::SCHEMA_VERDICT, "单 run × 算子的判定"),
                    true,
                    None,
                ),
                operation_with_optional(
                    "prescribe",
                    "audit",
                    &[
                        ("ideal_traj", atlas_prescribe::ideal_traj::SCHEMA_IDEAL_TRAJ, "零训练理想轨迹参照"),
                        ("trace", atlas_prescribe::audit::trace::SCHEMA_TRAJ_TRACE, "训练侧逐步测量"),
                        ("probe", atlas_prescribe::probe::SCHEMA_PROBE, "t=0 探针：基线、切分与逐章 token 数"),
                        ("stream", atlas_prescribe::stream::SCHEMA_TOKEN_STREAM, "带指纹的 token 流（与 probe/参照核对）"),
                        ("probe_digest", atlas_assembly_contract::SCHEMA_VALUE_STRING, "probe 文件字节的 sha256（含 `sha256:` 前缀），与轨迹记录核对"),
                        ("bootstrap_resamples", atlas_assembly_contract::SCHEMA_VALUE_COUNT, "bootstrap 重采样次数"),
                        ("nll_tolerance", atlas_assembly_contract::SCHEMA_VALUE_NUMBER, "t=0 NLL 与 probe 基线的允许偏差"),
                        ("base_gap_tolerance", atlas_assembly_contract::SCHEMA_VALUE_NUMBER, "t=0 档位读数与参照的允许偏差"),
                        ("created_at", atlas_assembly_contract::SCHEMA_VALUE_STRING, "创建时间"),
                    ],
                    &[("ideal", atlas_prescribe::ideal::SCHEMA_IDEAL, "可选理想模型；提供时给出 L* 与归一化分母")],
                    ("audit", atlas_prescribe::audit::SCHEMA_AUDIT, "ρ/κ/符号/分叉/饱和/分层审计"),
                    true,
                    None,
                ),
                operation_with_optional(
                    "prescribe",
                    "ideal",
                    &[
                        ("request", atlas_prescribe::ideal::SCHEMA_IDEAL_REQUEST, "身份来源（probe 或 profile + 哈希）、阶数、bootstrap 次数与创建时间"),
                        ("stream", atlas_prescribe::stream::SCHEMA_TOKEN_STREAM, "带指纹的 token 流；与 probe/画像声明的指纹核对"),
                    ],
                    &[("ideal_traj", atlas_prescribe::ideal_traj::SCHEMA_IDEAL_TRAJ, "已有冻结轨迹的同一基座和原始语料身份，用于纯经验参照")],
                    ("ideal", atlas_prescribe::ideal::SCHEMA_IDEAL, "零训练理想模型：n-gram 绝对上限 + 可达性 + 类内上限"),
                    true,
                    None,
                ),
                operation(
                    "prescribe",
                    "ideal_traj",
                    &[
                        ("request", atlas_prescribe::ideal_traj::SCHEMA_IDEAL_TRAJ_REQUEST, "身份来源（probe 或手填）、阶数/阈值/容量/判别力、bootstrap 次数与创建时间"),
                        ("stream", atlas_prescribe::stream::SCHEMA_TOKEN_STREAM, "带指纹的 token 流；与 probe 声明的指纹核对"),
                    ],
                    ("ideal_traj", atlas_prescribe::ideal_traj::SCHEMA_IDEAL_TRAJ, "零训练可接受集合 + R0–R5 档位"),
                    true,
                    None,
                ),
                operation(
                    "prescribe",
                    "profile",
                    &[
                        ("request", atlas_prescribe::profile::SCHEMA_PROFILE_REQUEST, "探针 + n-gram 阶数 + bootstrap 次数（+ 可选章节总数）"),
                        ("stream", atlas_prescribe::stream::SCHEMA_TOKEN_STREAM, "带指纹的 token 流；与 probe 声明的指纹核对"),
                    ],
                    ("corpus_profile", atlas_prescribe::profile::SCHEMA_CORPUS_PROFILE, "语料画像：n-gram 覆盖、切分、token 级统计"),
                    true,
                    None,
                ),
                operation_with_optional(
                    "prescribe",
                    "screen",
                    &[
                        ("request", atlas_prescribe::gates::SCHEMA_SCREEN_REQUEST, "目标档位与预算（用户阈值，不预设）"),
                        ("probe", atlas_prescribe::probe::SCHEMA_PROBE, "五闸门的读数来源"),
                        ("profile", atlas_prescribe::profile::SCHEMA_CORPUS_PROFILE, "语料画像"),
                    ],
                    &[
                        ("calibration", atlas_prescribe::calibrate::SCHEMA_CALIBRATION, "可选校准；缺它可辨识性闸门按缺测处理"),
                        ("projection", atlas_prescribe::projection::SCHEMA_PROJECTION_SOLUTION, "可选投影解；提供时作为结构前置门"),
                        ("ideal", atlas_prescribe::ideal::SCHEMA_IDEAL, "可选零训练理想模型；提供时作为 n-gram 上限与可达性来源"),
                        ("ideal_traj", atlas_prescribe::ideal_traj::SCHEMA_IDEAL_TRAJ, "可选理想轨迹；缺理想模型时作为支持率来源"),
                    ],
                    ("training_plan", atlas_prescribe::plan::SCHEMA_TRAINING_PLAN, "五闸门筛选后的处方"),
                    true,
                    None,
                ),
                operation(
                    "prescribe",
                    "null_band",
                    &[("request", atlas_prescribe::fitness::SCHEMA_NULL_BAND_REQUEST,
                       "null 臂口径 + 至少两个 run 的逐臂测量 + 创建时间")],
                    ("null_band", atlas_prescribe::fitness::SCHEMA_NULL_BAND, "冻结的匹配 null band"),
                    true,
                    None,
                ),
                operation(
                    "prescribe",
                    "fusion",
                    &[
                        ("small", atlas_prescribe::verdict::SCHEMA_FIELD_PROBE, "small 侧投影场"),
                        ("big", atlas_prescribe::verdict::SCHEMA_FIELD_PROBE, "big 侧投影场"),
                        ("cka", atlas_prescribe::fusion::SCHEMA_FUSION_CKA, "跨模型几何测量"),
                        ("thresholds", atlas_prescribe::fusion::SCHEMA_FUSION_THRESHOLDS, "接桥阈值与预算（用户阈值，不预设）"),
                        ("created_at", atlas_assembly_contract::SCHEMA_VALUE_STRING, "创建时间"),
                    ],
                    ("fusion_plan", atlas_prescribe::fusion::SCHEMA_FUSION_PLAN, "联合模型接桥规划"),
                    true,
                    None,
                ),
                operation(
                    "prescribe",
                    "coupling_route",
                    &[("request", atlas_prescribe::coupling::SCHEMA_COUPLING_ROUTE_REQUEST,
                       "已解出的耦合解 + run + 保留路数 + 可选幅度上限与格点白名单")],
                    ("route", atlas_prescribe::coupling::SCHEMA_COUPLING_ROUTE, "把逐格点解拼成一条可执行的桥路"),
                    true,
                    None,
                ),
                operation(
                    "prescribe",
                    "calibrate",
                    &[("request", atlas_prescribe::calibrate::SCHEMA_CALIBRATION_REQUEST,
                       "逐 run 增益 + 逐格子 probe/profile + seed 散度 p90 + lambda")],
                    ("calibration", atlas_prescribe::calibrate::SCHEMA_CALIBRATION, "校准产物（含 LOCO 交叉验证）"),
                    true,
                    None,
                ),
                operation("prescribe", "variance", &[("set", atlas_prescribe::variance::SCHEMA_VARIANCE_SET, "variance arm manifest"), ("audits", atlas_prescribe::audit::SCHEMA_AUDIT_MAP, "externally loaded audits"), ("created_at", atlas_assembly_contract::SCHEMA_VALUE_STRING, "creation timestamp")], ("decomposition", atlas_prescribe::variance::SCHEMA_VARIANCE, "between/within arm variance"), true, None),
            ],
            non_authorities: vec!["training".into(), "optimizer updates".into(), "substituting missing null/reference bands".into()],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// Invoke a downstream prescription operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    let result: Result<Value, OperationResult> = match operation.id.as_str() {
        "prescribe.edit_study" => (|| {
            let study = atlas_prescribe::cooperative_edit::materialize(
                &parse(operation,inputs,"recipe")?, &parse(operation,inputs,"stream")?,
                &parse(operation,inputs,"ideal")?, &parse(operation,inputs,"ideal_traj")?)
                .map_err(|message| failure(operation,message))?;
            serialize(study)
        })(),
        "prescribe.ngram_eval" => (|| {
            let train = parse::<Vec<Vec<u32>>>(operation, inputs, "train")?;
            let holdout = parse::<Vec<Vec<u32>>>(operation, inputs, "holdout")?;
            let order = parse::<usize>(operation, inputs, "order")?;
            let vocab_size = parse::<usize>(operation, inputs, "vocab_size")?;
            let model = atlas_prescribe::build_model(&train, order);
            serialize(atlas_prescribe::evaluate(&model, &holdout, vocab_size))
        })(),
        "prescribe.fitness" => (|| {
            let measurement = parse::<atlas_prescribe::fitness::FitnessMeasurement>(operation, inputs, "measurement")?;
            let mode = parse::<String>(operation, inputs, "mode")?;
            let thresholds = parse::<atlas_prescribe::fitness::FitnessThresholds>(operation, inputs, "thresholds")?;
            let registry_file = parse::<atlas_prescribe::verdict::OperatorRegistryFile>(operation, inputs, "registry")?;
            let registry = atlas_prescribe::verdict::OperatorRegistry::with_external(&registry_file).map_err(|error| failure(operation, error.to_string()))?;
            let run = parse::<String>(operation, inputs, "run")?;
            let created_at = parse::<String>(operation, inputs, "created_at")?;
            serialize(atlas_prescribe::fitness::evaluate(&measurement, &mode, &thresholds, &registry, &run, &created_at)
                .map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "prescribe.coupling" => (|| {
            let problem = parse::<atlas_prescribe::coupling::CouplingProblem>(operation, inputs, "problem")?;
            let run = parse::<String>(operation, inputs, "run")?;
            let created_at = parse::<String>(operation, inputs, "created_at")?;
            let context = atlas_prescribe::coupling::SolveContext { run: &run, created_at: &created_at };
            serialize(atlas_prescribe::coupling::solve(&problem, &context)
                .map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "prescribe.projection" => (|| {
            let request = parse::<atlas_prescribe::projection::ProjectionSolveRequest>(operation, inputs, "request")?;
            let registry = atlas_prescribe::verdict::OperatorRegistry::with_external(&request.registry)
                .map_err(|error| failure(operation, error.to_string()))?;
            let context = atlas_prescribe::projection::SolveContext {
                run: &request.run,
                created_at: &request.created_at,
                evidence: request.evidence.clone(),
                thresholds: request.thresholds,
            };
            serialize(atlas_prescribe::projection::solve(&request.problem, &request.field, request.profile.as_ref(), request.measurement.as_ref(), &registry, &context)
                .map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "prescribe.calibrate" => (|| {
            let request =
                parse::<atlas_prescribe::calibrate::CalibrationRequest>(operation, inputs, "request")?;
            let observations = request.observations().map_err(|error| failure(operation, error))?;
            serialize(atlas_prescribe::calibrate::fit(
                &observations,
                request.seed_spread_p90_nll,
                &request.created_at,
                request.lambda,
            )
            .map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "prescribe.coupling_route" => (|| {
            let request =
                parse::<atlas_prescribe::coupling::CouplingRouteRequest>(operation, inputs, "request")?;
            let context = request.context().map_err(|error| failure(operation, error))?;
            serialize(atlas_prescribe::coupling::solve_route(&request.solution, &context)
                .map_err(|error| failure(operation, error))?)
        })(),
        "prescribe.fusion" => (|| {
            let small = parse::<atlas_prescribe::verdict::FieldArtifact>(operation, inputs, "small")?;
            let big = parse::<atlas_prescribe::verdict::FieldArtifact>(operation, inputs, "big")?;
            let cka = parse::<atlas_prescribe::fusion::FusionCka>(operation, inputs, "cka")?;
            let thresholds =
                parse::<atlas_prescribe::fusion::FusionThresholds>(operation, inputs, "thresholds")?;
            let created_at = parse::<String>(operation, inputs, "created_at")?;
            serialize(atlas_prescribe::fusion::plan_fusion(
                &small,
                &big,
                &cka,
                thresholds,
                &created_at,
            )
            .map_err(|error| failure(operation, error))?)
        })(),
        "prescribe.null_band" => (|| {
            let request =
                parse::<atlas_prescribe::fitness::NullBandRequest>(operation, inputs, "request")?;
            let runs: Vec<(String, atlas_prescribe::fitness::FitnessMeasurement)> = request
                .runs
                .iter()
                .map(|run| (run.run.clone(), run.measurement.clone()))
                .collect();
            serialize(atlas_prescribe::fitness::aggregate(
                &runs,
                &request.arm,
                &request.meta(),
                &request.created_at,
            )
            .map_err(|error| failure(operation, error))?)
        })(),
        "prescribe.screen" => (|| {
            let request = parse::<atlas_prescribe::gates::ScreenRequest>(operation, inputs, "request")?;
            let probe = parse::<atlas_prescribe::probe::ProbeArtifact>(operation, inputs, "probe")?;
            let profile =
                parse::<atlas_prescribe::profile::CorpusProfile>(operation, inputs, "profile")?;
            let objective = request.validate().map_err(|error| failure(operation, error))?;
            let mut calibration = None;
            let mut projection = None;
            let mut ideal = None;
            let mut ideal_traj = None;
            if inputs.contains_key("calibration") {
                calibration = Some(
                    parse::<atlas_prescribe::calibrate::Calibration>(operation, inputs, "calibration")?,
                );
            }
            if inputs.contains_key("projection") {
                projection = Some(
                    parse::<atlas_prescribe::projection::ProjectionSolution>(
                        operation,
                        inputs,
                        "projection",
                    )?,
                );
            }
            if inputs.contains_key("ideal") {
                ideal = Some(parse::<atlas_prescribe::ideal::IdealArtifact>(operation, inputs, "ideal")?);
            }
            if inputs.contains_key("ideal_traj") {
                ideal_traj = Some(
                    parse::<atlas_prescribe::ideal_traj::IdealTrajectoryArtifact>(
                        operation,
                        inputs,
                        "ideal_traj",
                    )?,
                );
            }
            let input = atlas_prescribe::gates::ScreenInput {
                probe: &probe,
                profile: &profile,
                calibration: calibration.as_ref(),
                projection: projection.as_ref(),
                ideal: ideal.as_ref(),
                ideal_traj: ideal_traj.as_ref(),
                objective,
                created_at: request.created_at.clone(),
                receipts: request.receipts.clone(),
            };
            serialize(atlas_prescribe::gates::screen(input)
                .map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "prescribe.profile" => (|| {
            let request =
                parse::<atlas_prescribe::profile::ProfileRequest>(operation, inputs, "request")?;
            let stream =
                parse::<atlas_prescribe::stream::TokenStreamArtifact>(operation, inputs, "stream")?;
            let binding = request.resolve().map_err(|error| failure(operation, error))?;
            let input = atlas_prescribe::profile::ProfileInput {
                corpus_id: &binding.corpus_id,
                model_id: &binding.model_id,
                tokenizer_id: &binding.tokenizer_id,
                source_path: &binding.source_path,
                source_fingerprint: &binding.source_fingerprint,
                n_chapters_total: binding.n_chapters_total,
                train_chapters: binding.train_chapters,
                holdout_chapters: binding.holdout_chapters,
                train_chars: binding.train_chars,
                holdout_chars: binding.holdout_chars,
                ngram_order: request.ngram_order,
                bootstrap_resamples: request.bootstrap_resamples,
            };
            let stream = stream.to_stream();
            serialize(atlas_prescribe::profile::build_profile(&stream, &input)
                .map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "prescribe.ideal_traj" => (|| {
            let request =
                parse::<atlas_prescribe::ideal_traj::IdealTrajRequest>(operation, inputs, "request")?;
            let stream =
                parse::<atlas_prescribe::stream::TokenStreamArtifact>(operation, inputs, "stream")?;
            let (binding, probe) = request.resolve().map_err(|error| failure(operation, error))?;
            let input = atlas_prescribe::ideal_traj::TrajInput {
                model_id: &binding.model_id,
                weight_hash: &binding.weight_hash,
                declaration_hash: &binding.declaration_hash,
                corpus_id: &binding.corpus_id,
                corpus_path: &binding.corpus_path,
                corpus_fingerprint: &binding.corpus_fingerprint,
                tokenizer_id: &binding.tokenizer_id,
                train_chapters: binding.train_chapters,
                holdout_chapters: binding.holdout_chapters,
                order: request.order,
                threshold: request.threshold,
                cap: request.cap,
                min_separation: request.min_separation,
                bootstrap_resamples: request.bootstrap_resamples,
                created_at: request.created_at.clone(),
                probe,
            };
            let stream = stream.to_stream();
            serialize(atlas_prescribe::ideal_traj::build(&input, &stream)
                .map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "prescribe.ideal" => (|| {
            let request = parse::<atlas_prescribe::ideal::IdealRequest>(operation, inputs, "request")?;
            let stream =
                parse::<atlas_prescribe::stream::TokenStreamArtifact>(operation, inputs, "stream")?;
            let (identity, probe) = if inputs.contains_key("ideal_traj") {
                let trajectory = parse(operation, inputs, "ideal_traj")?;
                (request.identity_from_trajectory(&trajectory, &stream).map_err(|error| failure(operation,error))?, None)
            } else {
                request.resolve().map_err(|error| failure(operation,error))?
            };
            let input = atlas_prescribe::ideal::IdealInput {
                model_id: &identity.model_id,
                weight_hash: &identity.weight_hash,
                declaration_hash: &identity.declaration_hash,
                corpus_id: &identity.corpus_id,
                corpus_path: &identity.corpus_path,
                corpus_fingerprint: &identity.corpus_fingerprint,
                tokenizer_id: &identity.tokenizer_id,
                train_chapters: identity.train_chapters,
                holdout_chapters: identity.holdout_chapters,
                tokens_per_char: identity.tokens_per_char,
                order: request.order,
                bootstrap_resamples: request.bootstrap_resamples,
                created_at: request.created_at.clone(),
                probe,
            };
            let stream = stream.to_stream();
            serialize(atlas_prescribe::ideal::build(&input, &stream)
                .map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "prescribe.audit" => (|| {
            let ideal_traj =
                parse::<atlas_prescribe::ideal_traj::IdealTrajectoryArtifact>(operation, inputs, "ideal_traj")?;
            let trace = parse::<atlas_prescribe::audit::trace::TrajectoryTrace>(operation, inputs, "trace")?;
            let probe = parse::<atlas_prescribe::probe::ProbeArtifact>(operation, inputs, "probe")?;
            let stream =
                parse::<atlas_prescribe::stream::TokenStreamArtifact>(operation, inputs, "stream")?;
            let probe_digest = parse::<String>(operation, inputs, "probe_digest")?;
            let bootstrap_resamples = parse::<usize>(operation, inputs, "bootstrap_resamples")?;
            let nll_tolerance = parse::<f64>(operation, inputs, "nll_tolerance")?;
            let base_gap_tolerance = parse::<f64>(operation, inputs, "base_gap_tolerance")?;
            let created_at = parse::<String>(operation, inputs, "created_at")?;
            let ideal = match inputs.get("ideal") {
                Some(_) => Some(parse::<atlas_prescribe::ideal::IdealArtifact>(operation, inputs, "ideal")?),
                None => None,
            };
            let stream = stream.to_stream();
            let input = atlas_prescribe::audit::AuditInput {
                ideal_traj: &ideal_traj,
                trace: &trace,
                probe: &probe,
                stream: &stream,
                ideal: ideal.as_ref(),
                probe_digest: &probe_digest,
                bootstrap_resamples,
                nll_tolerance,
                base_gap_tolerance,
                created_at: &created_at,
                atlas_version: env!("CARGO_PKG_VERSION"),
            };
            serialize(atlas_prescribe::audit::build(&input).map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "prescribe.verdict" => (|| {
            let field = parse::<atlas_prescribe::verdict::FieldArtifact>(operation, inputs, "field")?;
            let registry_file =
                parse::<atlas_prescribe::verdict::OperatorRegistryFile>(operation, inputs, "registry")?;
            let registry = atlas_prescribe::verdict::OperatorRegistry::with_external(&registry_file)
                .map_err(|error| failure(operation, error.to_string()))?;
            let operator = parse::<String>(operation, inputs, "operator")?;
            let spec = registry
                .get(&operator)
                .ok_or_else(|| failure(operation, format!("算子 `{operator}` 未注册")))?;
            let profile = match inputs.get("profile") {
                Some(_) => Some(
                    parse::<atlas_prescribe::profile::CorpusProfile>(operation, inputs, "profile")?,
                ),
                None => None,
            };
            let thresholds = atlas_prescribe::verdict::Thresholds {
                struct_floor: parse::<f64>(operation, inputs, "struct_floor")?,
                role_floor: parse::<f64>(operation, inputs, "role_floor")?,
                capacity_floor: parse::<f64>(operation, inputs, "capacity_floor")?,
                capacity_null_gap: parse::<f64>(operation, inputs, "capacity_null_gap")?,
                path_conflict_floor: parse::<f64>(operation, inputs, "path_conflict_floor")?,
                support_floor: parse::<f64>(operation, inputs, "support_floor")?,
            };
            let run = parse::<String>(operation, inputs, "run")?;
            let created_at = parse::<String>(operation, inputs, "created_at")?;
            serialize(atlas_prescribe::verdict::judge(
                &field,
                spec,
                profile.as_ref(),
                &thresholds,
                &run,
                &created_at,
                &[],
            )
            .map_err(|error| failure(operation, error))?)
        })(),
        "prescribe.variance" => (|| {
            let set = parse::<VarianceSet>(operation, inputs, "set")?;
            let audits = parse::<AuditMap>(operation, inputs, "audits")?;
            let created_at = parse::<String>(operation, inputs, "created_at")?;
            serialize(decompose(&set, &audits.0, &created_at).map_err(|error| failure(operation, error.to_string()))?)
        })(),
        _ => return failure(operation, "unknown prescribe operation"),
    };
    match result {
        Ok(value) => crate::adapters::adapter::ready(operation, value, inputs),
        Err(result) => result,
    }
}

