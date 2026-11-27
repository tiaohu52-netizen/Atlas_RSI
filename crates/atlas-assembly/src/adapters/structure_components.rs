//! Structural pattern matching over an IR model description: objects and roles come
//! from dataflow shape, never from names. Design §2.5 / §2.6 / §4 (`pattern`).
//!
//! The operations are pure analysis over a graph the caller already produced:
//! `pattern.match` annotates objects and roles from patterns supplied **as data**,
//! and `equation.render` renders display text back out of the IR. Nothing here
//! executes a model, loads weights, or consults a module/class/family name table.

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_structure::{
    canonical::{compare as compare_graphs, GraphPairRequest},
    compute, equation::render_equations, graph::ModelGraph, pattern::PatternSet, PatternRequest,
    RoleAnnotationDocument, SCHEMA_CANONICAL_REQUEST, SCHEMA_CANONICAL_RESULT, SCHEMA_EQUATION,
    SCHEMA_MODEL_GRAPH, SCHEMA_PATTERN_SET, SCHEMA_ROLE_ANNOTATION,
};
use serde_json::json;
use std::collections::BTreeMap;
use atlas_typesys::{evaluate_typesys, TypeSysError, TypeSysRequest};
use atlas_progver::{evaluate_progver, ProgVerError, ProgVerRequest};
use atlas_modelcheck::{evaluate_modelcheck, ModelCheckError, ModelCheckRequest};
use atlas_optlegit::{evaluate_optlegit, OptLegitError, OptLegitRequest};
use atlas_rewrite::{evaluate_rewrite, RewriteError, RewriteRequest};
use atlas_bisim::{evaluate_bisim, BisimError, BisimRequest};
use atlas_symexec::{evaluate_symexec, SymExecError, SymExecRequest};
use atlas_ssa::{evaluate_ssa, SsaError, SsaRequest};
use atlas_format::{evaluate_format, FormatError, FormatRequest};
use atlas_race::{evaluate_race, RaceError, RaceRequest};
use atlas_synth::{evaluate_synth, SynthError, SynthRequest};

/// Structural pattern and equation component.
pub struct StructureComponents;

impl ComponentAdapter for StructureComponents {
    fn component(&self) -> Component {
        Component {
            id: "structure".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "structure",
                    "pattern.match",
                    &[
                        (
                            "graph",
                            SCHEMA_MODEL_GRAPH,
                            "IR 模型描述：一条流做什么，不来自哪个模块名",
                        ),
                        (
                            "patterns",
                            SCHEMA_PATTERN_SET,
                            "调用方自带的开放结构模式，可按 id 追加随数据分发的模式",
                        ),
                    ],
                    (
                        "annotation",
                        SCHEMA_ROLE_ANNOTATION,
                        "对象与角色标注：命中给角色，未命中给 unannotated，差一点命中给缺失的结构信息",
                    ),
                    true,
                    None,
                ),
                operation(
                    "structure",
                    "canonical.compare",
                    &[("request", SCHEMA_CANONICAL_REQUEST, "两张显式 ModelGraph；过滤字段和预算由调用方声明")],
                    ("comparison", SCHEMA_CANONICAL_RESULT, "名称无关 canonical 比较；摘要不同但证据不足时返回 unresolved"),
                    true,
                    None,
                ),
                operation(
                    "structure",
                    "equation.render",
                    &[
                        ("graph", SCHEMA_MODEL_GRAPH, "同一份 IR 模型描述"),
                        (
                            "annotation",
                            SCHEMA_ROLE_ANNOTATION,
                            "structure.pattern.match 的标注文档",
                        ),
                    ],
                    (
                        "equations",
                        SCHEMA_EQUATION,
                        "由 IR 渲染的方程文本；IR 是定义，文字是渲染",
                    ),
                    true,
                    None,
                ),                // K53 接入。
                operation(
                    "structure",
                    "type_system",
                    &[(
                        "request",
                        atlas_typesys::SCHEMA_TYPESYS_REQUEST,
                        "rules; no payload read",
                    )],
                    (
                        "bound",
                        atlas_typesys::SCHEMA_TYPESYS,
                        "derivation complexity / effect propagation"
                    ),
                    true,
                    None,
                ),
                // K54 接入。
                operation(
                    "structure",
                    "program_verification",
                    &[(
                        "request",
                        atlas_progver::SCHEMA_PROGVER_REQUEST,
                        "statements + optional precondition strength; no payload read",
                    )],
                    (
                        "bound",
                        atlas_progver::SCHEMA_PROGVER,
                        "WP depth / Hoare composability"
                    ),
                    true,
                    None,
                ),
                // K55 接入。
                operation(
                    "structure",
                    "model_checking",
                    &[(
                        "request",
                        atlas_modelcheck::SCHEMA_MODELCHECK_REQUEST,
                        "states + formula length; no payload read",
                    )],
                    (
                        "bound",
                        atlas_modelcheck::SCHEMA_MODELCHECK,
                        "CTL complexity / state-exploration bound"
                    ),
                    true,
                    None,
                ),
                // K56 接入。
                operation(
                    "structure",
                    "optimization_legality",
                    &[(
                        "request",
                        atlas_optlegit::SCHEMA_OPTLEGIT_REQUEST,
                        "dependency edges + alias-free flag; no payload read",
                    )],
                    (
                        "bound",
                        atlas_optlegit::SCHEMA_OPTLEGIT,
                        "dependence length / reorder legality"
                    ),
                    true,
                    None,
                ),
                // K57 接入。
                operation(
                    "structure",
                    "rewriting",
                    &[(
                        "request",
                        atlas_rewrite::SCHEMA_REWRITE_REQUEST,
                        "rules + terminating flag; no payload read",
                    )],
                    (
                        "bound",
                        atlas_rewrite::SCHEMA_REWRITE,
                        "critical-pair bound / local confluence"
                    ),
                    true,
                    None,
                ),
                // K58 接入。
                operation(
                    "structure",
                    "bisimulation",
                    &[(
                        "request",
                        atlas_bisim::SCHEMA_BISIM_REQUEST,
                        "states + transitions; no payload read",
                    )],
                    (
                        "bound",
                        atlas_bisim::SCHEMA_BISIM,
                        "refinement complexity / trace-equivalence verdict"
                    ),
                    true,
                    None,
                ),
                // K59 接入。
                operation(
                    "structure",
                    "symbolic_execution",
                    &[(
                        "request",
                        atlas_symexec::SCHEMA_SYMEXEC_REQUEST,
                        "branches; no payload read",
                    )],
                    (
                        "bound",
                        atlas_symexec::SCHEMA_SYMEXEC,
                        "path-count bound"
                    ),
                    true,
                    None,
                ),
                // K60 接入。
                operation(
                    "structure",
                    "ssa_form",
                    &[(
                        "request",
                        atlas_ssa::SCHEMA_SSA_REQUEST,
                        "CFG edges + blocks; no payload read",
                    )],
                    (
                        "bound",
                        atlas_ssa::SCHEMA_SSA,
                        "phi bound / dominance complexity"
                    ),
                    true,
                    None,
                ),
                // K62 接入。
                operation(
                    "structure",
                    "format_semantics",
                    &[(
                        "request",
                        atlas_format::SCHEMA_FORMAT_REQUEST,
                        "productions + unambiguous flag; no payload read",
                    )],
                    (
                        "bound",
                        atlas_format::SCHEMA_FORMAT,
                        "LR state bound / unique parseability"
                    ),
                    true,
                    None,
                ),
                // K64 接入。
                operation(
                    "structure",
                    "data_race",
                    &[(
                        "request",
                        atlas_race::SCHEMA_RACE_REQUEST,
                        "events + locks; no payload read",
                    )],
                    (
                        "bound",
                        atlas_race::SCHEMA_RACE,
                        "detection complexity"
                    ),
                    true,
                    None,
                ),
                // K65 接入。
                operation(
                    "structure",
                    "program_synthesis",
                    &[(
                        "request",
                        atlas_synth::SCHEMA_SYNTH_REQUEST,
                        "program bits; no payload read",
                    )],
                    (
                        "bound",
                        atlas_synth::SCHEMA_SYNTH,
                        "search space / constructive correctness"
                    ),
                    true,
                    None,
                ),

            ],
            non_authorities: vec![
                "model execution".into(),
                "name-based object recognition".into(),
                "assigning a role to an unmatched subgraph".into(),
                "inventing shapes, units or weights that the graph did not declare".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        match operation.id.as_str() {
            "structure.canonical.compare" => {
                let request = match parse::<GraphPairRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                ready(operation, json!(compare_graphs(&request)), inputs)
            }
            "structure.pattern.match" => {
                let graph = match parse::<ModelGraph>(operation, inputs, "graph") {
                    Ok(graph) => graph,
                    Err(result) => return result,
                };
                let set = match parse::<PatternSet>(operation, inputs, "patterns") {
                    Ok(set) => set,
                    Err(result) => return result,
                };
                let request = PatternRequest {
                    graph,
                    patterns: set.patterns.clone(),
                    shipped: set.shipped.clone(),
                    options: set.options.clone(),
                    repeats: set.repeats.clone(),
                };
                match compute(&request) {
                    Ok(document) => ready(operation, json!(document), inputs),
                    Err(problem) => Self::rejected(operation, problem.to_string(), "graph"),
                }
            }
            "structure.equation.render" => {
                let graph = match parse::<ModelGraph>(operation, inputs, "graph") {
                    Ok(graph) => graph,
                    Err(result) => return result,
                };
                let document = match parse::<RoleAnnotationDocument>(operation, inputs, "annotation")
                {
                    Ok(document) => document,
                    Err(result) => return result,
                };
                match render_equations(&graph, &document) {
                    Ok(equations) => ready(operation, json!(equations), inputs),
                    Err(problem) => Self::rejected(operation, problem.to_string(), "annotation"),
                }
            }
        "structure.type_system" => {
            let request = match parse::<TypeSysRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_typesys(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => typesys_failure_of(operation, error),
            }
        }
        "structure.program_verification" => {
            let request = match parse::<ProgVerRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_progver(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => progver_failure_of(operation, error),
            }
        }
        "structure.model_checking" => {
            let request = match parse::<ModelCheckRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_modelcheck(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => modelcheck_failure_of(operation, error),
            }
        }
        "structure.optimization_legality" => {
            let request = match parse::<OptLegitRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_optlegit(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => optlegit_failure_of(operation, error),
            }
        }
        "structure.rewriting" => {
            let request = match parse::<RewriteRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_rewrite(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => rewrite_failure_of(operation, error),
            }
        }
        "structure.bisimulation" => {
            let request = match parse::<BisimRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_bisim(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => bisim_failure_of(operation, error),
            }
        }
        "structure.symbolic_execution" => {
            let request = match parse::<SymExecRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_symexec(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => symexec_failure_of(operation, error),
            }
        }
        "structure.ssa_form" => {
            let request = match parse::<SsaRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_ssa(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => ssa_failure_of(operation, error),
            }
        }
        "structure.format_semantics" => {
            let request = match parse::<FormatRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_format(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => format_failure_of(operation, error),
            }
        }
        "structure.data_race" => {
            let request = match parse::<RaceRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_race(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => race_failure_of(operation, error),
            }
        }
        "structure.program_synthesis" => {
            let request = match parse::<SynthRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_synth(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => synth_failure_of(operation, error),
            }
        }
            _ => failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                &operation.id,
                "operation is not implemented by this component",
                "use the current catalog",
            ),
        }
    }
}

/// 把 TypeSysError 的三态语义映射到组件协议状态。
fn typesys_status_of(error: &TypeSysError) -> ResultStatus {
    match error {
        TypeSysError::Missing(_) => ResultStatus::NeedsInput,
        TypeSysError::Undetermined(_) => ResultStatus::Undetermined,
        TypeSysError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn typesys_code_of(error: &TypeSysError) -> &'static str {
    match error {
        TypeSysError::Missing(_) => "typesys_input_missing",
        TypeSysError::Undetermined(_) => "typesys_undetermined",
        TypeSysError::NeedsBackend(_) => "typesys_backend_required",
    }
}

/// 把 [`TypeSysError`] 变成带原因与解锁条件的失败结果。
fn typesys_failure_of(operation: &Operation, error: TypeSysError) -> OperationResult {
    failure(
        operation,
        typesys_status_of(&error),
        typesys_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 ProgVerError 的三态语义映射到组件协议状态。
fn progver_status_of(error: &ProgVerError) -> ResultStatus {
    match error {
        ProgVerError::Missing(_) => ResultStatus::NeedsInput,
        ProgVerError::Undetermined(_) => ResultStatus::Undetermined,
        ProgVerError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn progver_code_of(error: &ProgVerError) -> &'static str {
    match error {
        ProgVerError::Missing(_) => "progver_input_missing",
        ProgVerError::Undetermined(_) => "progver_undetermined",
        ProgVerError::NeedsBackend(_) => "progver_backend_required",
    }
}

/// 把 [`ProgVerError`] 变成带原因与解锁条件的失败结果。
fn progver_failure_of(operation: &Operation, error: ProgVerError) -> OperationResult {
    failure(
        operation,
        progver_status_of(&error),
        progver_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 ModelCheckError 的三态语义映射到组件协议状态。
fn modelcheck_status_of(error: &ModelCheckError) -> ResultStatus {
    match error {
        ModelCheckError::Missing(_) => ResultStatus::NeedsInput,
        ModelCheckError::Undetermined(_) => ResultStatus::Undetermined,
        ModelCheckError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn modelcheck_code_of(error: &ModelCheckError) -> &'static str {
    match error {
        ModelCheckError::Missing(_) => "modelcheck_input_missing",
        ModelCheckError::Undetermined(_) => "modelcheck_undetermined",
        ModelCheckError::NeedsBackend(_) => "modelcheck_backend_required",
    }
}

/// 把 [`ModelCheckError`] 变成带原因与解锁条件的失败结果。
fn modelcheck_failure_of(operation: &Operation, error: ModelCheckError) -> OperationResult {
    failure(
        operation,
        modelcheck_status_of(&error),
        modelcheck_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 OptLegitError 的三态语义映射到组件协议状态。
fn optlegit_status_of(error: &OptLegitError) -> ResultStatus {
    match error {
        OptLegitError::Missing(_) => ResultStatus::NeedsInput,
        OptLegitError::Undetermined(_) => ResultStatus::Undetermined,
        OptLegitError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn optlegit_code_of(error: &OptLegitError) -> &'static str {
    match error {
        OptLegitError::Missing(_) => "optlegit_input_missing",
        OptLegitError::Undetermined(_) => "optlegit_undetermined",
        OptLegitError::NeedsBackend(_) => "optlegit_backend_required",
    }
}

/// 把 [`OptLegitError`] 变成带原因与解锁条件的失败结果。
fn optlegit_failure_of(operation: &Operation, error: OptLegitError) -> OperationResult {
    failure(
        operation,
        optlegit_status_of(&error),
        optlegit_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 RewriteError 的三态语义映射到组件协议状态。
fn rewrite_status_of(error: &RewriteError) -> ResultStatus {
    match error {
        RewriteError::Missing(_) => ResultStatus::NeedsInput,
        RewriteError::Undetermined(_) => ResultStatus::Undetermined,
        RewriteError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn rewrite_code_of(error: &RewriteError) -> &'static str {
    match error {
        RewriteError::Missing(_) => "rewrite_input_missing",
        RewriteError::Undetermined(_) => "rewrite_undetermined",
        RewriteError::NeedsBackend(_) => "rewrite_backend_required",
    }
}

/// 把 [`RewriteError`] 变成带原因与解锁条件的失败结果。
fn rewrite_failure_of(operation: &Operation, error: RewriteError) -> OperationResult {
    failure(
        operation,
        rewrite_status_of(&error),
        rewrite_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 BisimError 的三态语义映射到组件协议状态。
fn bisim_status_of(error: &BisimError) -> ResultStatus {
    match error {
        BisimError::Missing(_) => ResultStatus::NeedsInput,
        BisimError::Undetermined(_) => ResultStatus::Undetermined,
        BisimError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn bisim_code_of(error: &BisimError) -> &'static str {
    match error {
        BisimError::Missing(_) => "bisim_input_missing",
        BisimError::Undetermined(_) => "bisim_undetermined",
        BisimError::NeedsBackend(_) => "bisim_backend_required",
    }
}

/// 把 [`BisimError`] 变成带原因与解锁条件的失败结果。
fn bisim_failure_of(operation: &Operation, error: BisimError) -> OperationResult {
    failure(
        operation,
        bisim_status_of(&error),
        bisim_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 SymExecError 的三态语义映射到组件协议状态。
fn symexec_status_of(error: &SymExecError) -> ResultStatus {
    match error {
        SymExecError::Missing(_) => ResultStatus::NeedsInput,
        SymExecError::Undetermined(_) => ResultStatus::Undetermined,
        SymExecError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn symexec_code_of(error: &SymExecError) -> &'static str {
    match error {
        SymExecError::Missing(_) => "symexec_input_missing",
        SymExecError::Undetermined(_) => "symexec_undetermined",
        SymExecError::NeedsBackend(_) => "symexec_backend_required",
    }
}

/// 把 [`SymExecError`] 变成带原因与解锁条件的失败结果。
fn symexec_failure_of(operation: &Operation, error: SymExecError) -> OperationResult {
    failure(
        operation,
        symexec_status_of(&error),
        symexec_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 SsaError 的三态语义映射到组件协议状态。
fn ssa_status_of(error: &SsaError) -> ResultStatus {
    match error {
        SsaError::Missing(_) => ResultStatus::NeedsInput,
        SsaError::Undetermined(_) => ResultStatus::Undetermined,
        SsaError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn ssa_code_of(error: &SsaError) -> &'static str {
    match error {
        SsaError::Missing(_) => "ssa_input_missing",
        SsaError::Undetermined(_) => "ssa_undetermined",
        SsaError::NeedsBackend(_) => "ssa_backend_required",
    }
}

/// 把 [`SsaError`] 变成带原因与解锁条件的失败结果。
fn ssa_failure_of(operation: &Operation, error: SsaError) -> OperationResult {
    failure(
        operation,
        ssa_status_of(&error),
        ssa_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 FormatError 的三态语义映射到组件协议状态。
fn format_status_of(error: &FormatError) -> ResultStatus {
    match error {
        FormatError::Missing(_) => ResultStatus::NeedsInput,
        FormatError::Undetermined(_) => ResultStatus::Undetermined,
        FormatError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn format_code_of(error: &FormatError) -> &'static str {
    match error {
        FormatError::Missing(_) => "format_input_missing",
        FormatError::Undetermined(_) => "format_undetermined",
        FormatError::NeedsBackend(_) => "format_backend_required",
    }
}

/// 把 [`FormatError`] 变成带原因与解锁条件的失败结果。
fn format_failure_of(operation: &Operation, error: FormatError) -> OperationResult {
    failure(
        operation,
        format_status_of(&error),
        format_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 RaceError 的三态语义映射到组件协议状态。
fn race_status_of(error: &RaceError) -> ResultStatus {
    match error {
        RaceError::Missing(_) => ResultStatus::NeedsInput,
        RaceError::Undetermined(_) => ResultStatus::Undetermined,
        RaceError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn race_code_of(error: &RaceError) -> &'static str {
    match error {
        RaceError::Missing(_) => "race_input_missing",
        RaceError::Undetermined(_) => "race_undetermined",
        RaceError::NeedsBackend(_) => "race_backend_required",
    }
}

/// 把 [`RaceError`] 变成带原因与解锁条件的失败结果。
fn race_failure_of(operation: &Operation, error: RaceError) -> OperationResult {
    failure(
        operation,
        race_status_of(&error),
        race_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 SynthError 的三态语义映射到组件协议状态。
fn synth_status_of(error: &SynthError) -> ResultStatus {
    match error {
        SynthError::Missing(_) => ResultStatus::NeedsInput,
        SynthError::Undetermined(_) => ResultStatus::Undetermined,
        SynthError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn synth_code_of(error: &SynthError) -> &'static str {
    match error {
        SynthError::Missing(_) => "synth_input_missing",
        SynthError::Undetermined(_) => "synth_undetermined",
        SynthError::NeedsBackend(_) => "synth_backend_required",
    }
}

/// 把 [`SynthError`] 变成带原因与解锁条件的失败结果。
fn synth_failure_of(operation: &Operation, error: SynthError) -> OperationResult {
    failure(
        operation,
        synth_status_of(&error),
        synth_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

impl StructureComponents {
    /// A graph or annotation the component cannot interpret: the reason is kept,
    /// no partial annotation and no silent empty document. Missing *structure
    /// information* (shapes, units, absent primitives) never reaches here — that
    /// is reported inside the annotation as `missing`.
    fn rejected(operation: &Operation, problem: String, path: &str) -> OperationResult {
        failure(
            operation,
            ResultStatus::Error,
            "structure_input_invalid",
            path,
            problem,
            "supply the dataflow edges and ids the model description actually has; do not fold missing structure into a role",
        )
    }
}
