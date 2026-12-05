//! Core 系组件的错误映射层：三态错误 → 组件协议状态 / 失败结果。
//!
//! 与 `learning_components/failures.rs` 同型的纯转发——不制造未知，只把
//! `Missing / Undetermined / NeedsBackend` 携带的原因与解锁条件如实送达。
//! 从 `core_components.rs`（行数上限闸）拆出；语义零改动。

use crate::{Operation, OperationResult, ResultStatus};
use atlas_approxratio::ApproxRatioError;
use atlas_amortized::AmortizedError;
use atlas_appcount::AppCountError;
use atlas_lpcomplex::LpComplexError;
use atlas_netflow::NetflowError;
use atlas_odestab::OdeStabError;
use atlas_oracle::OracleError;
use atlas_pdestab::PdeStabError;
use atlas_streaming::StreamingError;

/// 把 LpComplexError 的三态语义映射到组件协议状态。
pub(crate) fn lpcomplex_status_of(error: &LpComplexError) -> ResultStatus {
    match error {
        LpComplexError::Missing(_) => ResultStatus::NeedsInput,
        LpComplexError::Undetermined(_) => ResultStatus::Undetermined,
        LpComplexError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(crate) fn lpcomplex_code_of(error: &LpComplexError) -> &'static str {
    match error {
        LpComplexError::Missing(_) => "lpcomplex_input_missing",
        LpComplexError::Undetermined(_) => "lpcomplex_undetermined",
        LpComplexError::NeedsBackend(_) => "lpcomplex_backend_required",
    }
}

/// 把 [`LpComplexError`] 变成带原因与解锁条件的失败结果。
/// 把 OdeStabError 的三态语义映射到组件协议状态。
pub(crate) fn odestab_status_of(error: &OdeStabError) -> ResultStatus {
    match error {
        OdeStabError::Missing(_) => ResultStatus::NeedsInput,
        OdeStabError::Undetermined(_) => ResultStatus::Undetermined,
        OdeStabError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(crate) fn odestab_code_of(error: &OdeStabError) -> &'static str {
    match error {
        OdeStabError::Missing(_) => "odestab_input_missing",
        OdeStabError::Undetermined(_) => "odestab_undetermined",
        OdeStabError::NeedsBackend(_) => "odestab_backend_required",
    }
}

/// 把 [`OdeStabError`] 变成带原因与解锁条件的失败结果。
/// 把 PdeStabError 的三态语义映射到组件协议状态。
pub(crate) fn pdestab_status_of(error: &PdeStabError) -> ResultStatus {
    match error {
        PdeStabError::Missing(_) => ResultStatus::NeedsInput,
        PdeStabError::Undetermined(_) => ResultStatus::Undetermined,
        PdeStabError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(crate) fn pdestab_code_of(error: &PdeStabError) -> &'static str {
    match error {
        PdeStabError::Missing(_) => "pdestab_input_missing",
        PdeStabError::Undetermined(_) => "pdestab_undetermined",
        PdeStabError::NeedsBackend(_) => "pdestab_backend_required",
    }
}

/// 把 [`PdeStabError`] 变成带原因与解锁条件的失败结果。
/// 把 ApproxRatioError 的三态语义映射到组件协议状态。
pub(crate) fn approxratio_status_of(error: &ApproxRatioError) -> ResultStatus {
    match error {
        ApproxRatioError::Missing(_) => ResultStatus::NeedsInput,
        ApproxRatioError::Undetermined(_) => ResultStatus::Undetermined,
        ApproxRatioError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(crate) fn approxratio_code_of(error: &ApproxRatioError) -> &'static str {
    match error {
        ApproxRatioError::Missing(_) => "approxratio_input_missing",
        ApproxRatioError::Undetermined(_) => "approxratio_undetermined",
        ApproxRatioError::NeedsBackend(_) => "approxratio_backend_required",
    }
}

/// 把 [`ApproxRatioError`] 变成带原因与解锁条件的失败结果。
/// 把 StreamingError 的三态语义映射到组件协议状态。
pub(crate) fn streaming_status_of(error: &StreamingError) -> ResultStatus {
    match error {
        StreamingError::Missing(_) => ResultStatus::NeedsInput,
        StreamingError::Undetermined(_) => ResultStatus::Undetermined,
        StreamingError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(crate) fn streaming_code_of(error: &StreamingError) -> &'static str {
    match error {
        StreamingError::Missing(_) => "streaming_input_missing",
        StreamingError::Undetermined(_) => "streaming_undetermined",
        StreamingError::NeedsBackend(_) => "streaming_backend_required",
    }
}

/// 把 [`StreamingError`] 变成带原因与解锁条件的失败结果。
/// 把 OracleError 的三态语义映射到组件协议状态。
pub(crate) fn oracle_status_of(error: &OracleError) -> ResultStatus {
    match error {
        OracleError::Missing(_) => ResultStatus::NeedsInput,
        OracleError::Undetermined(_) => ResultStatus::Undetermined,
        OracleError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(crate) fn oracle_code_of(error: &OracleError) -> &'static str {
    match error {
        OracleError::Missing(_) => "oracle_input_missing",
        OracleError::Undetermined(_) => "oracle_undetermined",
        OracleError::NeedsBackend(_) => "oracle_backend_required",
    }
}

/// 把 [`OracleError`] 变成带原因与解锁条件的失败结果。
/// 把 AmortizedError 的三态语义映射到组件协议状态。
pub(crate) fn amortized_status_of(error: &AmortizedError) -> ResultStatus {
    match error {
        AmortizedError::Missing(_) => ResultStatus::NeedsInput,
        AmortizedError::Undetermined(_) => ResultStatus::Undetermined,
        AmortizedError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(crate) fn amortized_code_of(error: &AmortizedError) -> &'static str {
    match error {
        AmortizedError::Missing(_) => "amortized_input_missing",
        AmortizedError::Undetermined(_) => "amortized_undetermined",
        AmortizedError::NeedsBackend(_) => "amortized_backend_required",
    }
}

/// 把 [`AmortizedError`] 变成带原因与解锁条件的失败结果。
/// 把 NetflowError 的三态语义映射到组件协议状态。
pub(crate) fn netflow_status_of(error: &NetflowError) -> ResultStatus {
    match error {
        NetflowError::Missing(_) => ResultStatus::NeedsInput,
        NetflowError::Undetermined(_) => ResultStatus::Undetermined,
        NetflowError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(crate) fn netflow_code_of(error: &NetflowError) -> &'static str {
    match error {
        NetflowError::Missing(_) => "netflow_input_missing",
        NetflowError::Undetermined(_) => "netflow_undetermined",
        NetflowError::NeedsBackend(_) => "netflow_backend_required",
    }
}

/// 把 [`NetflowError`] 变成带原因与解锁条件的失败结果。
/// 把 AppCountError 的三态语义映射到组件协议状态。
pub(crate) fn appcount_status_of(error: &AppCountError) -> ResultStatus {
    match error {
        AppCountError::Missing(_) => ResultStatus::NeedsInput,
        AppCountError::Undetermined(_) => ResultStatus::Undetermined,
        AppCountError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(crate) fn appcount_code_of(error: &AppCountError) -> &'static str {
    match error {
        AppCountError::Missing(_) => "appcount_input_missing",
        AppCountError::Undetermined(_) => "appcount_undetermined",
        AppCountError::NeedsBackend(_) => "appcount_backend_required",
    }
}

/// 把 [`AppCountError`] 变成带原因与解锁条件的失败结果。
pub(crate) fn appcount_failure_of(operation: &Operation, error: AppCountError) -> OperationResult {
    crate::adapters::adapter::failure(
        operation,
        appcount_status_of(&error),
        appcount_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

pub(crate) fn netflow_failure_of(operation: &Operation, error: NetflowError) -> OperationResult {
    crate::adapters::adapter::failure(
        operation,
        netflow_status_of(&error),
        netflow_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

pub(crate) fn amortized_failure_of(operation: &Operation, error: AmortizedError) -> OperationResult {
    crate::adapters::adapter::failure(
        operation,
        amortized_status_of(&error),
        amortized_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

pub(crate) fn oracle_failure_of(operation: &Operation, error: OracleError) -> OperationResult {
    crate::adapters::adapter::failure(
        operation,
        oracle_status_of(&error),
        oracle_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

pub(crate) fn streaming_failure_of(operation: &Operation, error: StreamingError) -> OperationResult {
    crate::adapters::adapter::failure(
        operation,
        streaming_status_of(&error),
        streaming_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

pub(crate) fn approxratio_failure_of(operation: &Operation, error: ApproxRatioError) -> OperationResult {
    crate::adapters::adapter::failure(
        operation,
        approxratio_status_of(&error),
        approxratio_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

pub(crate) fn pdestab_failure_of(operation: &Operation, error: PdeStabError) -> OperationResult {
    crate::adapters::adapter::failure(
        operation,
        pdestab_status_of(&error),
        pdestab_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

pub(crate) fn odestab_failure_of(operation: &Operation, error: OdeStabError) -> OperationResult {
    crate::adapters::adapter::failure(
        operation,
        odestab_status_of(&error),
        odestab_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

pub(crate) fn lpcomplex_failure_of(operation: &Operation, error: LpComplexError) -> OperationResult {
    crate::adapters::adapter::failure(
        operation,
        lpcomplex_status_of(&error),
        lpcomplex_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

#[cfg(feature = "iterconv_components")]
pub(crate) fn iterconv_failure(operation: &Operation, error: atlas_iterconv::IterConvError) -> OperationResult {
    let (status, code) = match &error {
        atlas_iterconv::IterConvError::Missing(_) => (ResultStatus::NeedsInput, "iterconv_input_missing"),
        atlas_iterconv::IterConvError::Undetermined(_) => (ResultStatus::Undetermined, "iterconv_undetermined"),
        atlas_iterconv::IterConvError::NeedsBackend(_) => (ResultStatus::NeedsComponent, "iterconv_backend_required"),
    };
    crate::adapters::adapter::failure(
        operation,
        status,
        code,
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

#[cfg(feature = "mixprec_components")]
pub(crate) fn mixprec_failure(operation: &Operation, error: atlas_mixprec::MixprecError) -> OperationResult {
    let (status, code) = match &error {
        atlas_mixprec::MixprecError::Missing(_) => (ResultStatus::NeedsInput, "mixprec_input_missing"),
        atlas_mixprec::MixprecError::Undetermined(_) => (ResultStatus::Undetermined, "mixprec_undetermined"),
        atlas_mixprec::MixprecError::NeedsBackend(_) => (ResultStatus::NeedsComponent, "mixprec_backend_required"),
    };
    crate::adapters::adapter::failure(
        operation,
        status,
        code,
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

pub(crate) fn nla_failure(operation: &Operation, error: atlas_compute::NlaError) -> OperationResult {
    let (status, code) = match &error {
        atlas_compute::NlaError::Missing(_) => (ResultStatus::NeedsInput, "nla_input_missing"),
        atlas_compute::NlaError::Undetermined(_) => (ResultStatus::Undetermined, "nla_undetermined"),
        atlas_compute::NlaError::NeedsBackend(_) => (ResultStatus::NeedsComponent, "nla_backend_required"),
    };
    crate::adapters::adapter::failure(
        operation,
        status,
        code,
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}
