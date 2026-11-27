//! 算子代价与 I/O 下界（K 系列 K5 裁决接入）。
//!
//! K5 的裁决是 `边`：全部内容 = 由 (shape, dtype, 图拓扑, 硬件参数) 闭式算 FLOPs / 字节 /
//! 算术强度 / roofline 类 / Hong–Kung 型 I/O 下界 / 融合合法性 / 最优 checkpoint 数。
//! 本 adapter 把六份 kind 接成可调用端口，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何矩阵 payload，不加载任何模型，不选择执行后端，不做调度决策，
//! 不做预算规划。**硬件参数是输入，不是常量**（`p_peak` / `b_fast` / `S_fast` / `P_io`）。
//! 实测运行时间 / I/O 事件流 ⇒ `needs_backend`（缺受控硬件后端）。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_cost::cost::CostRequest;
use atlas_parallel::{evaluate_parallel, ParallelError, ParallelRequest};
use atlas_cacheio::{evaluate_cacheio, CacheIoError, CacheIoRequest};
use atlas_fft::{evaluate_fft, FftError, FftRequest};
use atlas_cost::{
    evaluate_checkpoint_plan, evaluate_fusion_certificate, evaluate_io_bound, evaluate_op_cost,
    CostError,
};
use atlas_adcost::{evaluate_adcost, AdCostError, AdCostRequest};
use atlas_sparsefill::{evaluate_sparsefill, SparseFillError, SparseFillRequest};
use atlas_mg::{evaluate_mg, MgError, MgRequest};
use atlas_fmm::{evaluate_fmm, FmmError, FmmRequest};
use atlas_mmcomplex::{evaluate_mmcomplex, MmComplexError, MmComplexRequest};
use serde_json::json;
use std::collections::BTreeMap;
use atlas_allocator::{evaluate_allocator, AllocatorError, AllocatorRequest};

/// 算子代价组件（K5 接入；纯算术，不选择执行后端）。
pub struct CostComponents;

impl ComponentAdapter for CostComponents {
    fn component(&self) -> Component {
        Component {
            id: "cost".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "cost",
                    "op",
                    &[(
                        "request",
                        atlas_cost::SCHEMA_COST_REQUEST,
                        "算子语义 + dtype + 硬件参数；不读 payload",
                    )],
                    (
                        "cost",
                        atlas_cost::SCHEMA_OP_COST,
                        "FLOPs / 字节 / 算术强度 / roofline 分类 / 可达 flops",
                    ),
                    true,
                    None,
                ),
                operation(
                    "cost",
                    "io",
                    &[(
                        "request",
                        atlas_cost::SCHEMA_COST_REQUEST,
                        "算子语义 + dtype + I/O 参数 (n, S, b)；不读 payload",
                    )],
                    (
                        "bound",
                        atlas_cost::SCHEMA_IO_BOUND,
                        "Hong–Kung 下界 / 算法上界 / 上下界比",
                    ),
                    true,
                    None,
                ),
                operation(
                    "cost",
                    "fusion",
                    &[(
                        "request",
                        atlas_cost::SCHEMA_COST_REQUEST,
                        "图边 + 候选融合组 + dtype + 硬件参数；不读 payload",
                    )],
                    (
                        "certificate",
                        atlas_cost::SCHEMA_FUSION_CERTIFICATE,
                        "C1–C4 融合合法性判定 / 常驻字节 / 边界张量",
                    ),
                    true,
                    None,
                ),
                operation(
                    "cost",
                    "checkpoint",
                    &[(
                        "request",
                        atlas_cost::SCHEMA_COST_REQUEST,
                        "checkpoint 参数 (L, a, c)；不读 payload",
                    )],
                    (
                        "plan",
                        atlas_cost::SCHEMA_CHECKPOINT_PLAN,
                        "最优 checkpoint 数 / 内存闭式 / 重计算 FLOPs",
                    ),
                    true,
                    None,
                ),
                // K29 接入（裁决 `边`）：AD 前向/反向模式代价与 checkpointing 内存律。
                operation(
                    "cost",
                    "ad",
                    &[(
                        "request",
                        atlas_adcost::SCHEMA_ADCOST_REQUEST,
                        "graph scale (n_ops, per-op multiplication costs, n_inputs, n_outputs, n_levels) + checkpointing policy + word size; no payload read",
                    )],
                    (
                        "cost",
                        atlas_adcost::SCHEMA_ADCOST,
                        "forward flops / Griewank reverse bound / full-Jacobian costs / optimal mode / checkpointing memory law / tape I/O lower bound",
                    ),
                    true,
                    None,
                ),                // K13 接入（裁决 `边`）：稀疏消去填充的图论律。
                operation(
                    "cost",
                    "fill",
                    &[(
                        "request",
                        atlas_sparsefill::SCHEMA_SPARSEFILL_BOUND_REQUEST,
                        "grid dimension n + grid_dim + ordering strategy; no payload read",
                    )],
                    (
                        "bound",
                        atlas_sparsefill::SCHEMA_SPARSEFILL_BOUND,
                        "treewidth / elimination-tree height / fill order / flops order / naive flops order / max fill degree lower bound",
                    ),
                    true,
                    None,
                ),
                // cost.mm_complexity 接入。
                operation(
                    "cost",
                    "mm_complexity",
                    &[(
                        "request",
                        atlas_mmcomplex::SCHEMA_MMCOMPLEX_REQUEST,
                        "matrix order n; no payload read",
                    )],
                    (
                        "bound",
                        atlas_mmcomplex::SCHEMA_MMCOMPLEX,
                        "classical flops / Strassen order and exponent / omega bound / error factor / speedup ratio",
                    ),
                    true,
                    None,
                ),
                // K19 接入。
                operation(
                    "cost",
                    "multigrid",
                    &[(
                        "request",
                        atlas_mg::SCHEMA_MG_REQUEST,
                        "n + smoothing constant C + kappa + optional smoother factor / cycle; no payload read",
                    )],
                    (
                        "bound",
                        atlas_mg::SCHEMA_MG,
                        "two-grid factor bound / smoothing verdict / V and W cycle orders",
                    ),
                    true,
                    None,
                ),
                // K30 接入。
                operation(
                    "cost",
                    "fmm",
                    &[(
                        "request",
                        atlas_fmm::SCHEMA_FMM_REQUEST,
                        "N + optional expansion order / scale ratio / opening angle; no payload read",
                    )],
                    (
                        "bound",
                        atlas_fmm::SCHEMA_FMM,
                        "direct and FMM flop orders / speedup / truncation error / Barnes-Hut error",
                    ),
                    true,
                    None,
                ),
                // K35 接入。
                operation(
                    "cost",
                    "fft",
                    &[(
                        "request",
                        atlas_fft::SCHEMA_FFT_REQUEST,
                        "n + optional spectral rate constant; no payload read",
                    )],
                    (
                        "bound",
                        atlas_fft::SCHEMA_FFT,
                        "FFT flops / spectral exponential error / dealiasing modes / Gibbs overshoot",
                    ),
                    true,
                    None,
                ),
                // K44 接入。
                operation(
                    "cost",
                    "parallel_complexity",
                    &[(
                        "request",
                        atlas_parallel::SCHEMA_PARALLEL_REQUEST,
                        "work/span/p + optional serial fraction / messages / words; no payload read",
                    )],
                    (
                        "bound",
                        atlas_parallel::SCHEMA_PARALLEL,
                        "work-span time / speedup / Amdahl / communication volume",
                    ),
                    true,
                    None,
                ),
                // K45 接入。
                operation(
                    "cost",
                    "cache_io",
                    &[(
                        "request",
                        atlas_cacheio::SCHEMA_CACHEIO_REQUEST,
                        "n + M + B; no payload read",
                    )],
                    (
                        "bound",
                        atlas_cacheio::SCHEMA_CACHEIO,
                        "cache-oblivious matmul I/O bound / scan I/O",
                    ),
                    true,
                    None,
                ),
                // K61 接入。
                operation(
                    "cost",
                    "allocator_fragmentation",
                    &[(
                        "request",
                        atlas_allocator::SCHEMA_ALLOCATOR_REQUEST,
                        "max/min block + heap size; no payload read",
                    )],
                    (
                        "bound",
                        atlas_allocator::SCHEMA_ALLOCATOR,
                        "fragmentation bound"
                    ),
                    true,
                    None,
                ),

            ],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "selecting an execution backend".into(),
                "making dispatch decisions".into(),
                "making budget plans".into(),
                "inventing a bound without a formula row or citation".into(),
                "mixing the AD mode cost with the per-operator cost as one estimator".into(),
                "implementing a concrete checkpoint schedule".into(),
                "replacing the asymptotic fill order with an exact fill count".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 K13 的三态语义映射到组件协议状态。
fn sparsefill_status_of(error: &SparseFillError) -> ResultStatus {
    match error {
        SparseFillError::Missing(_) => ResultStatus::NeedsInput,
        SparseFillError::Undetermined(_) => ResultStatus::Undetermined,
        SparseFillError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn sparsefill_code_of(error: &SparseFillError) -> &'static str {
    match error {
        SparseFillError::Missing(_) => "sparsefill_input_missing",
        SparseFillError::Undetermined(_) => "sparsefill_undetermined",
        SparseFillError::NeedsBackend(_) => "sparsefill_backend_required",
    }
}

/// 把 [`SparseFillError`] 变成带原因与解锁条件的失败结果。
fn sparsefill_failure_of(operation: &Operation, error: SparseFillError) -> OperationResult {
    failure(
        operation,
        sparsefill_status_of(&error),
        sparsefill_code_of(&error),
        "request",
        error.reason(),
        "supply the declared grid field or complete the named backend",
    )
}

/// 把 MmComplexError 的三态语义映射到组件协议状态。
fn mmcomplex_status_of(error: &MmComplexError) -> ResultStatus {
    match error {
        MmComplexError::Missing(_) => ResultStatus::NeedsInput,
        MmComplexError::Undetermined(_) => ResultStatus::Undetermined,
        MmComplexError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn mmcomplex_code_of(error: &MmComplexError) -> &'static str {
    match error {
        MmComplexError::Missing(_) => "mmcomplex_input_missing",
        MmComplexError::Undetermined(_) => "mmcomplex_undetermined",
        MmComplexError::NeedsBackend(_) => "mmcomplex_backend_required",
    }
}

/// 把 [`MmComplexError`] 变成带原因与解锁条件的失败结果。
/// 把 MgError 的三态语义映射到组件协议状态。
fn mg_status_of(error: &MgError) -> ResultStatus {
    match error {
        MgError::Missing(_) => ResultStatus::NeedsInput,
        MgError::Undetermined(_) => ResultStatus::Undetermined,
        MgError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn mg_code_of(error: &MgError) -> &'static str {
    match error {
        MgError::Missing(_) => "mg_input_missing",
        MgError::Undetermined(_) => "mg_undetermined",
        MgError::NeedsBackend(_) => "mg_backend_required",
    }
}

/// 把 [`MgError`] 变成带原因与解锁条件的失败结果。
/// 把 FmmError 的三态语义映射到组件协议状态。
fn fmm_status_of(error: &FmmError) -> ResultStatus {
    match error {
        FmmError::Missing(_) => ResultStatus::NeedsInput,
        FmmError::Undetermined(_) => ResultStatus::Undetermined,
        FmmError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn fmm_code_of(error: &FmmError) -> &'static str {
    match error {
        FmmError::Missing(_) => "fmm_input_missing",
        FmmError::Undetermined(_) => "fmm_undetermined",
        FmmError::NeedsBackend(_) => "fmm_backend_required",
    }
}

/// 把 [`FmmError`] 变成带原因与解锁条件的失败结果。
/// 把 FftError 的三态语义映射到组件协议状态。
fn fft_status_of(error: &FftError) -> ResultStatus {
    match error {
        FftError::Missing(_) => ResultStatus::NeedsInput,
        FftError::Undetermined(_) => ResultStatus::Undetermined,
        FftError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn fft_code_of(error: &FftError) -> &'static str {
    match error {
        FftError::Missing(_) => "fft_input_missing",
        FftError::Undetermined(_) => "fft_undetermined",
        FftError::NeedsBackend(_) => "fft_backend_required",
    }
}

/// 把 [`FftError`] 变成带原因与解锁条件的失败结果。
/// 把 ParallelError 的三态语义映射到组件协议状态。
fn parallel_status_of(error: &ParallelError) -> ResultStatus {
    match error {
        ParallelError::Missing(_) => ResultStatus::NeedsInput,
        ParallelError::Undetermined(_) => ResultStatus::Undetermined,
        ParallelError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn parallel_code_of(error: &ParallelError) -> &'static str {
    match error {
        ParallelError::Missing(_) => "parallel_input_missing",
        ParallelError::Undetermined(_) => "parallel_undetermined",
        ParallelError::NeedsBackend(_) => "parallel_backend_required",
    }
}

/// 把 [`ParallelError`] 变成带原因与解锁条件的失败结果。
/// 把 CacheIoError 的三态语义映射到组件协议状态。
fn cacheio_status_of(error: &CacheIoError) -> ResultStatus {
    match error {
        CacheIoError::Missing(_) => ResultStatus::NeedsInput,
        CacheIoError::Undetermined(_) => ResultStatus::Undetermined,
        CacheIoError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn cacheio_code_of(error: &CacheIoError) -> &'static str {
    match error {
        CacheIoError::Missing(_) => "cacheio_input_missing",
        CacheIoError::Undetermined(_) => "cacheio_undetermined",
        CacheIoError::NeedsBackend(_) => "cacheio_backend_required",
    }
}

/// 把 [`CacheIoError`] 变成带原因与解锁条件的失败结果。
/// 把 AllocatorError 的三态语义映射到组件协议状态。
fn allocator_status_of(error: &AllocatorError) -> ResultStatus {
    match error {
        AllocatorError::Missing(_) => ResultStatus::NeedsInput,
        AllocatorError::Undetermined(_) => ResultStatus::Undetermined,
        AllocatorError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn allocator_code_of(error: &AllocatorError) -> &'static str {
    match error {
        AllocatorError::Missing(_) => "allocator_input_missing",
        AllocatorError::Undetermined(_) => "allocator_undetermined",
        AllocatorError::NeedsBackend(_) => "allocator_backend_required",
    }
}

/// 把 [`AllocatorError`] 变成带原因与解锁条件的失败结果。
fn allocator_failure_of(operation: &Operation, error: AllocatorError) -> OperationResult {
    failure(
        operation,
        allocator_status_of(&error),
        allocator_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn cacheio_failure_of(operation: &Operation, error: CacheIoError) -> OperationResult {
    failure(
        operation,
        cacheio_status_of(&error),
        cacheio_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn parallel_failure_of(operation: &Operation, error: ParallelError) -> OperationResult {
    failure(
        operation,
        parallel_status_of(&error),
        parallel_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn fft_failure_of(operation: &Operation, error: FftError) -> OperationResult {
    failure(
        operation,
        fft_status_of(&error),
        fft_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn fmm_failure_of(operation: &Operation, error: FmmError) -> OperationResult {
    failure(
        operation,
        fmm_status_of(&error),
        fmm_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn mg_failure_of(operation: &Operation, error: MgError) -> OperationResult {
    failure(
        operation,
        mg_status_of(&error),
        mg_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

fn mmcomplex_failure_of(operation: &Operation, error: MmComplexError) -> OperationResult {
    failure(
        operation,
        mmcomplex_status_of(&error),
        mmcomplex_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把三态语义映射到组件协议状态。
fn status_of(error: &CostError) -> ResultStatus {
    match error {
        CostError::Missing(_) => ResultStatus::NeedsInput,
        CostError::Undetermined(_) => ResultStatus::Undetermined,
        CostError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &CostError) -> &'static str {
    match error {
        CostError::Missing(_) => "cost_input_missing",
        CostError::Undetermined(_) => "cost_undetermined",
        CostError::NeedsBackend(_) => "cost_backend_required",
    }
}

/// 把 [`CostError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: CostError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared shape/dtype/graph/hardware field or complete the named backend",
    )
}

/// 把 K29 的三态语义映射到组件协议状态。
fn adcost_status_of(error: &AdCostError) -> ResultStatus {
    match error {
        AdCostError::Missing(_) => ResultStatus::NeedsInput,
        AdCostError::Undetermined(_) => ResultStatus::Undetermined,
        AdCostError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn adcost_code_of(error: &AdCostError) -> &'static str {
    match error {
        AdCostError::Missing(_) => "adcost_input_missing",
        AdCostError::Undetermined(_) => "adcost_undetermined",
        AdCostError::NeedsBackend(_) => "adcost_backend_required",
    }
}

/// 把 [`AdCostError`] 变成带原因与解锁条件的失败结果。
fn adcost_failure_of(operation: &Operation, error: AdCostError) -> OperationResult {
    failure(
        operation,
        adcost_status_of(&error),
        adcost_code_of(&error),
        "request",
        error.reason(),
        "supply the declared graph scale/strategy field or complete the named backend",
    )
}

/// 解析代价请求（四个 operation 共用）。
fn parse_request(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<CostRequest, OperationResult> {
    parse::<CostRequest>(operation, inputs, "request")
}

/// Invoke one cost operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "cost.op" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_op_cost(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "cost.io" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_io_bound(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "cost.fusion" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_fusion_certificate(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "cost.checkpoint" => {
            let request = match parse_request(operation, inputs) {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_checkpoint_plan(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "cost.ad" => {
            let request = match parse::<AdCostRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_adcost(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => adcost_failure_of(operation, error),
            }
        }
        "cost.fill" => {
            let request = match parse::<SparseFillRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_sparsefill(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => sparsefill_failure_of(operation, error),
            }
        }
        "cost.mm_complexity" => {
            let request = match parse::<MmComplexRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_mmcomplex(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => mmcomplex_failure_of(operation, error),
            }
        }
        "cost.multigrid" => {
            let request = match parse::<MgRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_mg(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => mg_failure_of(operation, error),
            }
        }
        "cost.fmm" => {
            let request = match parse::<FmmRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_fmm(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => fmm_failure_of(operation, error),
            }
        }
        "cost.fft" => {
            let request = match parse::<FftRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_fft(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => fft_failure_of(operation, error),
            }
        }
        "cost.parallel_complexity" => {
            let request = match parse::<ParallelRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_parallel(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => parallel_failure_of(operation, error),
            }
        }
        "cost.cache_io" => {
            let request = match parse::<CacheIoRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_cacheio(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => cacheio_failure_of(operation, error),
            }
        }
        "cost.allocator_fragmentation" => {
            let request = match parse::<AllocatorRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_allocator(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => allocator_failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown cost operation {}", operation.id),
            "use a declared cost operation",
        ),
    }
}
