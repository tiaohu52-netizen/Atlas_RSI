//! Attention 家族各误差类型到组件协议三态语义的映射。
//! 与 operation 定义解耦：`mod.rs` 只声明目录与分发，这里集中处理
//! Missing / Undetermined / NeedsBackend 到 NeedsInput / Undetermined / NeedsComponent 的转换。

use super::*;

/// 把三态语义映射到组件协议状态。
/// 把 CircuitError 的三态语义映射到组件协议状态。
pub(super) fn circuit_status_of(error: &CircuitError) -> ResultStatus {
    match error {
        CircuitError::Missing(_) => ResultStatus::NeedsInput,
        CircuitError::Undetermined(_) => ResultStatus::Undetermined,
        CircuitError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn circuit_code_of(error: &CircuitError) -> &'static str {
    match error {
        CircuitError::Missing(_) => "circuit_input_missing",
        CircuitError::Undetermined(_) => "circuit_undetermined",
        CircuitError::NeedsBackend(_) => "circuit_backend_required",
    }
}

/// 把 [`CircuitError`] 变成带原因与解锁条件的失败结果。
pub(super) fn circuit_failure_of(operation: &Operation, error: CircuitError) -> OperationResult {
    failure(
        operation,
        circuit_status_of(&error),
        circuit_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 SsmError 的三态语义映射到组件协议状态。
pub(super) fn ssm_status_of(error: &SsmError) -> ResultStatus {
    match error {
        SsmError::Missing(_) => ResultStatus::NeedsInput,
        SsmError::Undetermined(_) => ResultStatus::Undetermined,
        SsmError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn ssm_code_of(error: &SsmError) -> &'static str {
    match error {
        SsmError::Missing(_) => "ssm_input_missing",
        SsmError::Undetermined(_) => "ssm_undetermined",
        SsmError::NeedsBackend(_) => "ssm_backend_required",
    }
}

/// 把 [`SsmError`] 变成带原因与解锁条件的失败结果。
pub(super) fn ssm_failure_of(operation: &Operation, error: SsmError) -> OperationResult {
    failure(
        operation,
        ssm_status_of(&error),
        ssm_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 PosEncError 的三态语义映射到组件协议状态。
pub(super) fn posenc_status_of(error: &PosEncError) -> ResultStatus {
    match error {
        PosEncError::Missing(_) => ResultStatus::NeedsInput,
        PosEncError::Undetermined(_) => ResultStatus::Undetermined,
        PosEncError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn posenc_code_of(error: &PosEncError) -> &'static str {
    match error {
        PosEncError::Missing(_) => "posenc_input_missing",
        PosEncError::Undetermined(_) => "posenc_undetermined",
        PosEncError::NeedsBackend(_) => "posenc_backend_required",
    }
}

/// 把 [`PosEncError`] 变成带原因与解锁条件的失败结果。
pub(super) fn posenc_failure_of(operation: &Operation, error: PosEncError) -> OperationResult {
    failure(
        operation,
        posenc_status_of(&error),
        posenc_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 OnlineSoftmaxError 的三态语义映射到组件协议状态。
pub(super) fn onlinesoftmax_status_of(error: &OnlineSoftmaxError) -> ResultStatus {
    match error {
        OnlineSoftmaxError::Missing(_) => ResultStatus::NeedsInput,
        OnlineSoftmaxError::Undetermined(_) => ResultStatus::Undetermined,
        OnlineSoftmaxError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn onlinesoftmax_code_of(error: &OnlineSoftmaxError) -> &'static str {
    match error {
        OnlineSoftmaxError::Missing(_) => "onlinesoftmax_input_missing",
        OnlineSoftmaxError::Undetermined(_) => "onlinesoftmax_undetermined",
        OnlineSoftmaxError::NeedsBackend(_) => "onlinesoftmax_backend_required",
    }
}

/// 把 [`OnlineSoftmaxError`] 变成带原因与解锁条件的失败结果。
pub(super) fn onlinesoftmax_failure_of(
    operation: &Operation,
    error: OnlineSoftmaxError,
) -> OperationResult {
    failure(
        operation,
        onlinesoftmax_status_of(&error),
        onlinesoftmax_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 LipschitzError 的三态语义映射到组件协议状态。
pub(super) fn lipschitz_status_of(error: &LipschitzError) -> ResultStatus {
    match error {
        LipschitzError::Missing(_) => ResultStatus::NeedsInput,
        LipschitzError::Undetermined(_) => ResultStatus::Undetermined,
        LipschitzError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn lipschitz_code_of(error: &LipschitzError) -> &'static str {
    match error {
        LipschitzError::Missing(_) => "lipschitz_input_missing",
        LipschitzError::Undetermined(_) => "lipschitz_undetermined",
        LipschitzError::NeedsBackend(_) => "lipschitz_backend_required",
    }
}

/// 把 [`LipschitzError`] 变成带原因与解锁条件的失败结果。
pub(super) fn lipschitz_failure_of(
    operation: &Operation,
    error: LipschitzError,
) -> OperationResult {
    failure(
        operation,
        lipschitz_status_of(&error),
        lipschitz_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 RffError 的三态语义映射到组件协议状态。
pub(super) fn rff_status_of(error: &RffError) -> ResultStatus {
    match error {
        RffError::Missing(_) => ResultStatus::NeedsInput,
        RffError::Undetermined(_) => ResultStatus::Undetermined,
        RffError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn rff_code_of(error: &RffError) -> &'static str {
    match error {
        RffError::Missing(_) => "rff_input_missing",
        RffError::Undetermined(_) => "rff_undetermined",
        RffError::NeedsBackend(_) => "rff_backend_required",
    }
}

/// 把 [`RffError`] 变成带原因与解锁条件的失败结果。
pub(super) fn rff_failure_of(operation: &Operation, error: RffError) -> OperationResult {
    failure(
        operation,
        rff_status_of(&error),
        rff_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 SparseAttError 的三态语义映射到组件协议状态。
pub(super) fn sparseatt_status_of(error: &SparseAttError) -> ResultStatus {
    match error {
        SparseAttError::Missing(_) => ResultStatus::NeedsInput,
        SparseAttError::Undetermined(_) => ResultStatus::Undetermined,
        SparseAttError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn sparseatt_code_of(error: &SparseAttError) -> &'static str {
    match error {
        SparseAttError::Missing(_) => "sparseatt_input_missing",
        SparseAttError::Undetermined(_) => "sparseatt_undetermined",
        SparseAttError::NeedsBackend(_) => "sparseatt_backend_required",
    }
}

/// 把 [`SparseAttError`] 变成带原因与解锁条件的失败结果。
pub(super) fn sparseatt_failure_of(
    operation: &Operation,
    error: SparseAttError,
) -> OperationResult {
    failure(
        operation,
        sparseatt_status_of(&error),
        sparseatt_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 QTrainError 的三态语义映射到组件协议状态。
pub(super) fn qtrain_status_of(error: &QTrainError) -> ResultStatus {
    match error {
        QTrainError::Missing(_) => ResultStatus::NeedsInput,
        QTrainError::Undetermined(_) => ResultStatus::Undetermined,
        QTrainError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn qtrain_code_of(error: &QTrainError) -> &'static str {
    match error {
        QTrainError::Missing(_) => "qtrain_input_missing",
        QTrainError::Undetermined(_) => "qtrain_undetermined",
        QTrainError::NeedsBackend(_) => "qtrain_backend_required",
    }
}

/// 把 [`QTrainError`] 变成带原因与解锁条件的失败结果。
pub(super) fn qtrain_failure_of(operation: &Operation, error: QTrainError) -> OperationResult {
    failure(
        operation,
        qtrain_status_of(&error),
        qtrain_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

pub(super) fn status_of(error: &AttentionError) -> ResultStatus {
    match error {
        AttentionError::Missing(_) => ResultStatus::NeedsInput,
        AttentionError::Undetermined(_) => ResultStatus::Undetermined,
        AttentionError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn code_of(error: &AttentionError) -> &'static str {
    match error {
        AttentionError::Missing(_) => "attention_declaration_missing",
        AttentionError::Undetermined(_) => "attention_undetermined",
        AttentionError::NeedsBackend(_) => "attention_backend_required",
    }
}

/// 把 [`AttentionError`] 变成带原因与解锁条件的失败结果。
pub(super) fn failure_of(operation: &Operation, error: AttentionError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "declaration",
        error.reason(),
        "supply the declared architecture field or complete the named backend",
    )
}
