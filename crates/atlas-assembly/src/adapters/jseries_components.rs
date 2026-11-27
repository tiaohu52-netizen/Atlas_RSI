//! J-series research verdict adapters (J2–J8).
//!
//! Each adapter owns exactly one component with its own `non_authorities`.
//! The operations are pure arithmetic over caller-supplied facts: no model is
//! loaded, no forward pass is run, and no threshold is invented here. The
//! research line (`research/jseries_20261107/`) defined the estimators; this
//! module is their production wiring.
//!
//! Boundary: these components produce candidates, estimates and evidence
//! envelopes. They do not execute pruning/merging/quantization, do not decide
//! for the caller, and do not turn a storage statistic into a behavioral
//! claim. `ready` means the declared inputs were sufficient for the arithmetic;
//! it never means a model was observed.

use crate::adapters::adapter::{failure, operation, parse, serialize, ComponentAdapter, operation_with_optional
};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_representation_geometry::{
    evaluate_convergence, evaluate_intrinsic_dimension, evaluate_stitch,
    RepresentationGeometryRequest, SCHEMA_REPRESENTATION_GEOMETRY,
    SCHEMA_REPRESENTATION_GEOMETRY_REQUEST,
};
use serde_json::Value;
use std::collections::BTreeMap;

fn finish(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
    result: Result<Value, OperationResult>,
) -> OperationResult {
    match result {
        Ok(value) => crate::adapters::adapter::ready(operation, value, inputs),
        Err(result) => result,
    }
}

fn unknown(operation: &Operation, component: &str) -> OperationResult {
    failure(
        operation,
        ResultStatus::Error,
        "unknown_operation",
        "operation",
        format!("unknown {component} operation"),
        "use a declared operation",
    )
}

// ---------------------------------------------------------------------------
// J2 · quantization encoding & error analysis
// ---------------------------------------------------------------------------

/// `quantization.error_envelope`: code-grid bound, saturation and completeness.
pub struct QuantizationComponents;

impl ComponentAdapter for QuantizationComponents {
    fn component(&self) -> Component {
        Component {
            id: "quantization".into(),
            version: "1".into(),
            operations: vec![operation(
                "quantization",
                "error_envelope",
                &[(
                    "request",
                    atlas_weights::schema::SCHEMA_WEIGHT_QUANTIZATION_REQUEST,
                    "caller-supplied quantized codes, scale, code range, rounding and optional original values",
                )],
                (
                    "quantization",
                    atlas_weights::schema::SCHEMA_WEIGHT_QUANTIZATION,
                    "dequantized values, observed errors when original values exist, and explicit incomplete bound status",
                ),
                true,
                None,
            )],
            non_authorities: vec![
                "proving original floating-point weights or training history".into(),
                "proving model quality, task capability, safety or generalization".into(),
                "inferring activations, gradients or generation behavior".into(),
                "decoding a checkpoint format the caller did not declare".into(),
                "upgrading a local code-grid bound into a whole-tensor error guarantee when any code saturates".into(),
                "choosing a quantization format or executing an action for the caller".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "quantization.error_envelope" => (|| {
                let request = parse::<atlas_weights::QuantizationRequest>(operation, inputs, "request")?;
                match atlas_weights::analyze_quantized_codes(&request) {
                    Ok(result) => serialize(result),
                    Err(error) => Err(failure(
                        operation,
                        ResultStatus::Error,
                        "invalid_quantization_input",
                        "request",
                        format!("{error:?}"),
                        "supply finite explicit codes, parameters and any aligned original values",
                    )),
                }
            })(),
            _ => return unknown(operation, "quantization"),
        };
        finish(operation, inputs, result)
    }
}

// ---------------------------------------------------------------------------
// J3 · sparsity & pruning candidates
// ---------------------------------------------------------------------------

/// `prune.candidates`: storage sparsity plus evidence-labelled candidates.
pub struct PruneComponents;

impl ComponentAdapter for PruneComponents {
    fn component(&self) -> Component {
        Component {
            id: "prune".into(),
            version: "1".into(),
            operations: vec![operation(
                "prune",
                "candidates",
                &[(
                    "request",
                    atlas_weights::schema::SCHEMA_WEIGHT_PRUNING_REQUEST,
                    "explicit weights plus optional activations/gradients and declared candidate sparsity",
                )],
                (
                    "analysis",
                    atlas_weights::schema::SCHEMA_WEIGHT_PRUNING,
                    "storage metrics and evidence-level-labelled proposal candidates; no pruning is performed",
                ),
                true,
                None,
            )],
            non_authorities: vec![
                "executing pruning (writing weights, emitting a mask file or changing a model)".into(),
                "presenting storage sparsity as behavioral importance".into(),
                "choosing the target sparsity for the caller".into(),
                "aggregating or subtracting scores across incompatible conditions or estimators".into(),
                "emitting an action; candidates are proposals, not decisions".into(),
                "calling a candidate list a pruned model or subnetwork".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "prune.candidates" => (|| {
                let request = parse::<atlas_weights::PruningRequest>(operation, inputs, "request")?;
                match atlas_weights::analyze_pruning(&request) {
                    Ok(result) => serialize(result),
                    Err(error) => Err(failure(
                        operation,
                        ResultStatus::Error,
                        "invalid_pruning_input",
                        "request",
                        format!("{error:?}"),
                        "supply finite caller values matching the declared shape and target sparsity",
                    )),
                }
            })(),
            _ => return unknown(operation, "prune"),
        };
        finish(operation, inputs, result)
    }
}

// ---------------------------------------------------------------------------
// J4 · tokenizer & vocabulary analysis
// ---------------------------------------------------------------------------

/// `tokenizer.*`: artifact structure, pairwise overlap and sample estimates.
pub struct TokenizerComponents;

impl ComponentAdapter for TokenizerComponents {
    fn component(&self) -> Component {
        Component {
            id: "tokenizer".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "tokenizer",
                    "artifact_census",
                    &[(
                        "request",
                        atlas_tokens::SCHEMA_TOKENIZER_ARTIFACT_CENSUS_INPUT,
                        "caller-supplied tokenizer vocabulary, merges, added tokens and optional byte mapping",
                    )],
                    (
                        "census",
                        atlas_tokens::SCHEMA_TOKENIZER_ARTIFACT_CENSUS,
                        "artifact structural counts and missing fields; no tokenization runtime",
                    ),
                    true,
                    None,
                ),
                operation(
                    "tokenizer",
                    "artifact_overlap",
                    &[(
                        "request",
                        atlas_tokens::SCHEMA_TOKENIZER_ARTIFACT_OVERLAP_INPUT,
                        "caller-supplied token strings from two tokenizer artifacts",
                    )],
                    (
                        "overlap",
                        atlas_tokens::SCHEMA_TOKENIZER_ARTIFACT_OVERLAP,
                        "set overlap statistics with empty-set states preserved",
                    ),
                    true,
                    None,
                ),
                operation(
                    "tokenizer",
                    "sample_estimate",
                    &[(
                        "request",
                        atlas_tokens::SCHEMA_TOKENIZER_SAMPLE_ESTIMATE_INPUT,
                        "already-produced token IDs, sample text and optional renderer count",
                    )],
                    (
                        "estimate",
                        atlas_tokens::SCHEMA_TOKENIZER_SAMPLE_ESTIMATE,
                        "observed counts only; this operation does not run a tokenizer",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "ruling on model capability, quality, language fairness or training data".into(),
                "inferring whether weights can consume a token id".into(),
                "inferring the training provenance of a tokenizer".into(),
                "inferring a chat template that the artifact does not declare".into(),
                "interpreting vocabulary overlap as semantic or performance similarity".into(),
                "replacing tokens.coverage, loss/perplexity evaluation or response evidence".into(),
                "loading or analyzing weight payloads".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "tokenizer.artifact_census" => (|| {
                let request = parse::<atlas_tokens::tokenizer::ArtifactCensusRequest>(
                    operation, inputs, "request",
                )?;
                serialize(atlas_tokens::tokenizer::artifact_census(&request))
            })(),
            "tokenizer.artifact_overlap" => (|| {
                let request = parse::<atlas_tokens::tokenizer::ArtifactOverlapRequest>(
                    operation, inputs, "request",
                )?;
                serialize(atlas_tokens::tokenizer::artifact_overlap(&request))
            })(),
            "tokenizer.sample_estimate" => (|| {
                let request = parse::<atlas_tokens::tokenizer::SampleEstimateRequest>(
                    operation, inputs, "request",
                )?;
                serialize(atlas_tokens::tokenizer::estimate_sample(&request))
            })(),
            _ => return unknown(operation, "tokenizer"),
        };
        finish(operation, inputs, result)
    }
}

// ---------------------------------------------------------------------------
// J5 · scaling laws & capability extrapolation
// ---------------------------------------------------------------------------

/// `scaling.fit`: empirical scaling fit over caller-supplied observations.
pub struct ScalingComponents;

impl ComponentAdapter for ScalingComponents {
    fn component(&self) -> Component {
        Component {
            id: "scaling".into(),
            version: "1".into(),
            operations: vec![operation(
                "scaling",
                "fit",
                &[(
                    "input",
                    atlas_capcurve::schema::SCHEMA_SCALING_INPUT,
                    "caller-supplied, condition-labelled empirical observations and explicit fit parameters",
                )],
                (
                    "estimate",
                    atlas_capcurve::schema::SCHEMA_SCALING_ESTIMATE,
                    "empirical scaling fit and prediction status; no model response is inferred",
                ),
                true,
                None,
            )],
            non_authorities: vec![
                "running models, training or producing new observations".into(),
                "ruling on capability, quality or the universality of a scaling law".into(),
                "presenting an extrapolation as an observation".into(),
                "choosing a budget, target scale or task".into(),
                "mixing incompatible units, conditions or estimators".into(),
                "making purchase, deployment or training decisions for the caller".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "scaling.fit" => (|| {
                let input = parse::<atlas_capcurve::ScalingInput>(operation, inputs, "input")?;
                serialize(atlas_capcurve::scaling::estimate(&input))
            })(),
            _ => return unknown(operation, "scaling"),
        };
        finish(operation, inputs, result)
    }
}

// ---------------------------------------------------------------------------
// J6 · model merging & interference
// ---------------------------------------------------------------------------

/// `merge.analyze`: task vectors, soup/TIES/DARE candidates and interference.
pub struct MergeComponents;

impl ComponentAdapter for MergeComponents {
    fn component(&self) -> Component {
        Component {
            id: "merge".into(),
            version: "1".into(),
            operations: vec![operation(
                "merge",
                "analyze",
                &[(
                    "request",
                    atlas_prescribe::schema::SCHEMA_MERGE_ANALYSIS_REQUEST,
                    "explicit base/tasks tensor maps and declared merge parameters",
                )],
                (
                    "analysis",
                    atlas_prescribe::schema::SCHEMA_MERGE_ANALYSIS_RESULT,
                    "task deltas, arithmetic merge candidates and interference metrics; no weight write-back",
                ),
                true,
                None,
            )],
            non_authorities: vec![
                "choosing merge coefficients".into(),
                "ruling on final model or task superiority, accuracy or loss".into(),
                "deciding whether to publish or replace a production model".into(),
                "performing a weight write-back".into(),
                "upgrading synthetic-only evidence to real_evidence".into(),
                "presenting approximate L1 alignment as function-space equivalence".into(),
                "presenting a ready status as an observation".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "merge.analyze" => (|| {
                let request =
                    parse::<atlas_prescribe::schema::MergeAnalysisRequest>(operation, inputs, "request")?;
                let tasks = atlas_prescribe::merge::build_task_vectors(&request.base, &request.tasks)
                    .map_err(|error| failure(
                        operation,
                        ResultStatus::Error,
                        "merge_error",
                        "request",
                        error,
                        "supply explicit tensor maps and declared merge parameters",
                    ))?;
                let weighted_tasks = tasks
                    .iter()
                    .cloned()
                    .zip(request.weights.iter().copied())
                    .map(|(task, weight)| atlas_prescribe::merge::WeightedTask { task, weight })
                    .collect::<Vec<_>>();
                let weighted_soup = atlas_prescribe::merge::weighted_soup(&weighted_tasks)
                    .map_err(|error| failure(
                        operation,
                        ResultStatus::Error,
                        "merge_error",
                        "request",
                        error,
                        "supply explicit tensor maps and declared merge parameters",
                    ))?;
                let ties = atlas_prescribe::merge::ties_dense(&tasks, request.ties_density)
                    .map_err(|error| failure(
                        operation,
                        ResultStatus::Error,
                        "merge_error",
                        "request",
                        error,
                        "supply explicit tensor maps and declared merge parameters",
                    ))?;
                let dare = tasks
                    .iter()
                    .map(|task| {
                        atlas_prescribe::merge::dare(task, request.dare_drop_probability, request.seed)
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|error| failure(
                        operation,
                        ResultStatus::Error,
                        "merge_error",
                        "request",
                        error,
                        "supply explicit tensor maps and declared merge parameters",
                    ))?;
                let metrics = atlas_prescribe::merge::task_vector_metrics(&tasks)
                    .map_err(|error| failure(
                        operation,
                        ResultStatus::Error,
                        "merge_error",
                        "request",
                        error,
                        "supply explicit tensor maps and declared merge parameters",
                    ))?;
                serialize(atlas_prescribe::schema::MergeAnalysisResult {
                    task_vectors: Some(tasks),
                    weighted_soup: Some(weighted_soup),
                    ties: Some(ties),
                    dare: Some(dare),
                    metrics: Some(metrics),
                    status: atlas_prescribe::merge::MergeStatus::Computed,
                    error: None,
                })
            })(),
            _ => return unknown(operation, "merge"),
        };
        finish(operation, inputs, result)
    }
}

// ---------------------------------------------------------------------------
// J7 · parameter budget & structural decomposition
// ---------------------------------------------------------------------------

/// `param_budget.decompose`: storage/logical/activated budget with closure.
pub struct ParamBudgetComponents;

impl ComponentAdapter for ParamBudgetComponents {
    fn component(&self) -> Component {
        Component {
            id: "param_budget".into(),
            version: "1".into(),
            // E5/E6/E7 接线：structure（角色）/ discovery（scale-pair 打包与配对）/
            // moe_load（路由直方图）作为可选端口——上游已算出的声明直接装配进
            // request，调用方不再手工抄字段。显式 request 字段优先于装配值。
            operations: vec![operation_with_optional(
                "param_budget",
                "decompose",
                &[(
                    "request",
                    atlas_weights::schema::SCHEMA_WEIGHT_BUDGET_REQUEST,
                    "explicit tensor metadata, packing declarations and optional route histogram",
                )],
                &[
                    (
                        "structure",
                        atlas_weights::schema::SCHEMA_WEIGHT_STRUCTURE,
                        "weights.structure 产物；tensor id 命中块内张量名时回填缺失的 role（E5）",
                    ),
                    (
                        "discovery",
                        atlas_weights::schema::SCHEMA_WEIGHT_DISCOVERY,
                        "weights.discover 产物；scale pair 的 shape_ratio 回填缺省 packing 并补配对规则（E6）",
                    ),
                    (
                        "moe_load",
                        atlas_moe::SCHEMA_MOE_LOAD,
                        "routestat.moe_load 产物；loads/assignments/top_k 装配 route histogram（E7）",
                    ),
                ],
                (
                    "budget",
                    atlas_weights::schema::SCHEMA_WEIGHT_BUDGET,
                    "storage/logical/activation budgets; missing dtype or route evidence remains missing",
                ),
                true,
                None,
            )],
            non_authorities: vec![
                "model family identification (no architecture verdict)".into(),
                "forward, generation, gradient or training execution".into(),
                "producing a routing verdict (it only consumes one)".into(),
                "ruling on deletion safety (it only reports an upper bound)".into(),
                "assessing real model quality".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "param_budget.decompose" => (|| {
                let mut request = parse::<atlas_weights::BudgetRequest>(operation, inputs, "request")?;
                // —— E5：structure 回填缺失 role（tensor id 命中块内张量名）——
                if let Some(structure_value) = inputs.get("structure") {
                    match serde_json::from_value::<atlas_weights::WeightStructure>(
                        structure_value.value.clone(),
                    ) {
                        Ok(structure) => {
                            let mut role_by_tensor = std::collections::BTreeMap::new();
                            for layer in &structure.layers {
                                for block in layer.blocks.values() {
                                    for tensor_name in &block.tensors {
                                        role_by_tensor.insert(tensor_name.clone(), block.role.clone());
                                    }
                                }
                            }
                            for tensor in &mut request.tensors {
                                if tensor.role.is_empty() {
                                    if let Some(role) = role_by_tensor.get(&tensor.id) {
                                        tensor.role = role.clone();
                                    }
                                }
                            }
                        }
                        Err(error) => {
                            return Err(failure(
                                operation,
                                ResultStatus::Error,
                                "invalid_input",
                                "structure",
                                error.to_string(),
                                "bind a weights.structure artifact",
                            ))
                        }
                    }
                }
                // —— E6：discovery 回填缺省 packing + 补配对规则 ——
                if let Some(discovery_value) = inputs.get("discovery") {
                    match serde_json::from_value::<atlas_weights::WeightDiscovery>(
                        discovery_value.value.clone(),
                    ) {
                        Ok(discovery) => {
                            let declared: std::collections::BTreeSet<String> = request
                                .pairing_rules
                                .iter()
                                .map(|rule| rule.tensor_id.clone())
                                .collect();
                            for pair in &discovery.scale_pairs {
                                if pair.status != "ok" {
                                    continue;
                                }
                                let ratio: i64 = pair.shape_ratio.iter().product::<i64>().max(1);
                                // scale 张量（一个元素覆盖 R 个 weight 元素）：缺省 packing 回填。
                                for tensor in &mut request.tensors {
                                    if tensor.id == pair.scale
                                        && tensor.logical_packing == [1, 1]
                                        && ratio > 1
                                    {
                                        tensor.logical_packing = [1, ratio as u64];
                                    }
                                }
                                // 配对规则：weight 的使用需要 scale（调用方未声明时补）。
                                if !declared.contains(&pair.weight) {
                                    request.pairing_rules.push(
                                        atlas_weights::PairingRule {
                                            tensor_id: pair.weight.clone(),
                                            paired_tensor_id: pair.scale.clone(),
                                        },
                                    );
                                }
                            }
                        }
                        Err(error) => {
                            return Err(failure(
                                operation,
                                ResultStatus::Error,
                                "invalid_input",
                                "discovery",
                                error.to_string(),
                                "bind a weights.discover artifact",
                            ))
                        }
                    }
                }
                // —— E7：moe_load 装配 route histogram（request 未声明时）——
                if request.route_histogram.is_none() {
                    if let Some(moe_value) = inputs.get("moe_load") {
                        match serde_json::from_value::<atlas_moe::MoeLoad>(moe_value.value.clone()) {
                            Ok(load) => {
                                if load.loads.is_empty() || load.loads.iter().any(|l| !l.is_finite() || *l < 0.0) {
                                    return Err(failure(
                                        operation,
                                        ResultStatus::Error,
                                        "invalid_input",
                                        "moe_load.loads",
                                        "loads 为空或含负/非有限值",
                                        "bind a routestat.moe_load artifact with finite non-negative loads",
                                    ));
                                }
                                let assignments = (load.n_tokens as u64)
                                    .saturating_mul(load.top_k as u64);
                                let sum: f64 = load.loads.iter().sum();
                                if sum <= 0.0 {
                                    return Err(failure(
                                        operation,
                                        ResultStatus::Error,
                                        "invalid_input",
                                        "moe_load.loads",
                                        "loads 总和为 0：没有路由决策就没有直方图",
                                        "bind a moe_load with nonzero load mass",
                                    ));
                                }
                                // loads 是份额（和为 1 附近）；按份额折算成观察计数。
                                let mut counts = std::collections::BTreeMap::new();
                                for (index, share) in load.loads.iter().enumerate() {
                                    let count = ((share / sum) * assignments as f64).round() as u64;
                                    if count > 0 {
                                        counts.insert(format!("e{index}"), count);
                                    }
                                }
                                request.route_histogram = Some(atlas_weights::RouteHistogram {
                                    counts,
                                    total: assignments,
                                    top_k: load.top_k as u64,
                                });
                            }
                            Err(error) => {
                                return Err(failure(
                                    operation,
                                    ResultStatus::Error,
                                    "invalid_input",
                                    "moe_load",
                                    error.to_string(),
                                    "bind a routestat.moe_load artifact",
                                ))
                            }
                        }
                    }
                }
                match atlas_weights::analyze_tensor_budget(&request) {
                    Ok(result) => serialize(result),
                    Err(error) => Err(failure(
                        operation,
                        ResultStatus::Error,
                        "invalid_budget_input",
                        "request",
                        format!("{error:?}"),
                        "supply explicit tensor metadata with valid shapes, packing, pairing and route declarations",
                    )),
                }
            })(),
            _ => return unknown(operation, "param_budget"),
        };
        finish(operation, inputs, result)
    }
}

// ---------------------------------------------------------------------------
// J8 · representation similarity & cross-model correspondence
// ---------------------------------------------------------------------------

/// `representation.compare`: CKA / Procrustes statistics over explicit matrices.
pub struct RepresentationComponents;

impl ComponentAdapter for RepresentationComponents {
    fn component(&self) -> Component {
        Component {
            id: "representation".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "representation",
                    "compare",
                    &[(
                        "input",
                        atlas_prescribe::activation::SCHEMA_ACTIVATION_COMPARISON_INPUT,
                        "caller-supplied activation matrices with explicit same-sample row alignment",
                    )],
                    (
                        "comparison",
                        atlas_prescribe::activation::SCHEMA_ACTIVATION_COMPARISON,
                        "CKA and Procrustes statistics; no activation producer is implied",
                    ),
                    true,
                    None,
                ),
                // X6 接入（裁决「改现有实现」）：表征普适性 / 几何，复用同一 activation 对象。
                operation(
                    "representation",
                    "intrinsic_dimension",
                    &[(
                        "request",
                        SCHEMA_REPRESENTATION_GEOMETRY_REQUEST,
                        "caller-supplied single activation matrix plus explicit TwoNN discard fraction",
                    )],
                    (
                        "reading",
                        SCHEMA_REPRESENTATION_GEOMETRY,
                        "TwoNN intrinsic dimension with MLE cross-check; no theoretical reference, no variance bound",
                    ),
                    true,
                    None,
                ),
                operation(
                    "representation",
                    "convergence",
                    &[(
                        "request",
                        SCHEMA_REPRESENTATION_GEOMETRY_REQUEST,
                        "caller-supplied row-aligned activation population plus optional s=0 baseline population and permutation null band",
                    )],
                    (
                        "reading",
                        SCHEMA_REPRESENTATION_GEOMETRY,
                        "mean pairwise linear CKA and baseline-relative convergence gain; CKA reused as an edge",
                    ),
                    true,
                    None,
                ),
                operation(
                    "representation",
                    "stitch",
                    &[(
                        "request",
                        SCHEMA_REPRESENTATION_GEOMETRY_REQUEST,
                        "caller-supplied A/B activation matrices, anchor indices, readout target, train/test split, ridge lambda and row alignment",
                    )],
                    (
                        "reading",
                        SCHEMA_REPRESENTATION_GEOMETRY,
                        "relative-representation zero-shot stitching R2 and distortion; non-isometric failure reported honestly",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "judging whether a model is better (similarity is not quality)".into(),
                "choosing the estimator".into(),
                "claiming neuron-level correspondence".into(),
                "authorizing training or taking over forward execution".into(),
                "upgrading synthetic-only evidence to real_evidence".into(),
                "deciding for the user".into(),
                "training or fine-tuning".into(),
                "mutating model weights".into(),
                "re-owning CKA/Procrustes (reused as an edge from representation.compare)".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "representation.compare" => (|| {
                let input = parse::<atlas_prescribe::activation::ActivationComparisonInput>(
                    operation, inputs, "input",
                )?;
                serialize(atlas_prescribe::activation::compare_activations(&input))
            })(),
            // X6 接入：与 compare 同构，求值器自带 status（含诚实降级）。
            "representation.intrinsic_dimension" => (|| {
                let request = parse::<RepresentationGeometryRequest>(operation, inputs, "request")?;
                serialize(evaluate_intrinsic_dimension(&request))
            })(),
            "representation.convergence" => (|| {
                let request = parse::<RepresentationGeometryRequest>(operation, inputs, "request")?;
                serialize(evaluate_convergence(&request))
            })(),
            "representation.stitch" => (|| {
                let request = parse::<RepresentationGeometryRequest>(operation, inputs, "request")?;
                serialize(evaluate_stitch(&request))
            })(),
            _ => return unknown(operation, "representation"),
        };
        finish(operation, inputs, result)
    }
}
