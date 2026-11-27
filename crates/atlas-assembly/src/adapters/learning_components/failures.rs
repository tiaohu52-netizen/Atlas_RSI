use super::*;

/// 把三态语义映射到组件协议状态。
/// 把 OnlineError 的三态语义映射到组件协议状态。
pub(super) fn online_status_of(error: &OnlineError) -> ResultStatus {
    match error {
        OnlineError::Missing(_) => ResultStatus::NeedsInput,
        OnlineError::Undetermined(_) => ResultStatus::Undetermined,
        OnlineError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn online_code_of(error: &OnlineError) -> &'static str {
    match error {
        OnlineError::Missing(_) => "online_input_missing",
        OnlineError::Undetermined(_) => "online_undetermined",
        OnlineError::NeedsBackend(_) => "online_backend_required",
    }
}

/// 把 [`OnlineError`] 变成带原因与解锁条件的失败结果。
pub(super) fn online_failure_of(operation: &Operation, error: OnlineError) -> OperationResult {
    failure(
        operation,
        online_status_of(&error),
        online_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 DistillError 的三态语义映射到组件协议状态。
pub(super) fn distill_status_of(error: &DistillError) -> ResultStatus {
    match error {
        DistillError::Missing(_) => ResultStatus::NeedsInput,
        DistillError::Undetermined(_) => ResultStatus::Undetermined,
        DistillError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn distill_code_of(error: &DistillError) -> &'static str {
    match error {
        DistillError::Missing(_) => "distill_input_missing",
        DistillError::Undetermined(_) => "distill_undetermined",
        DistillError::NeedsBackend(_) => "distill_backend_required",
    }
}

/// 把 [`DistillError`] 变成带原因与解锁条件的失败结果。
pub(super) fn distill_failure_of(operation: &Operation, error: DistillError) -> OperationResult {
    failure(
        operation,
        distill_status_of(&error),
        distill_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 NtkError 的三态语义映射到组件协议状态。
pub(super) fn ntk_status_of(error: &NtkError) -> ResultStatus {
    match error {
        NtkError::Missing(_) => ResultStatus::NeedsInput,
        NtkError::Undetermined(_) => ResultStatus::Undetermined,
        NtkError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn ntk_code_of(error: &NtkError) -> &'static str {
    match error {
        NtkError::Missing(_) => "ntk_input_missing",
        NtkError::Undetermined(_) => "ntk_undetermined",
        NtkError::NeedsBackend(_) => "ntk_backend_required",
    }
}

/// 把 [`NtkError`] 变成带原因与解锁条件的失败结果。
pub(super) fn ntk_failure_of(operation: &Operation, error: NtkError) -> OperationResult {
    failure(
        operation,
        ntk_status_of(&error),
        ntk_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 RegretError 的三态语义映射到组件协议状态。
pub(super) fn regret_status_of(error: &RegretError) -> ResultStatus {
    match error {
        RegretError::Missing(_) => ResultStatus::NeedsInput,
        RegretError::Undetermined(_) => ResultStatus::Undetermined,
        RegretError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn regret_code_of(error: &RegretError) -> &'static str {
    match error {
        RegretError::Missing(_) => "regret_input_missing",
        RegretError::Undetermined(_) => "regret_undetermined",
        RegretError::NeedsBackend(_) => "regret_backend_required",
    }
}

/// 把 [`RegretError`] 变成带原因与解锁条件的失败结果。
pub(super) fn regret_failure_of(operation: &Operation, error: RegretError) -> OperationResult {
    failure(
        operation,
        regret_status_of(&error),
        regret_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 RlSampleError 的三态语义映射到组件协议状态。
pub(super) fn rlsample_status_of(error: &RlSampleError) -> ResultStatus {
    match error {
        RlSampleError::Missing(_) => ResultStatus::NeedsInput,
        RlSampleError::Undetermined(_) => ResultStatus::Undetermined,
        RlSampleError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn rlsample_code_of(error: &RlSampleError) -> &'static str {
    match error {
        RlSampleError::Missing(_) => "rlsample_input_missing",
        RlSampleError::Undetermined(_) => "rlsample_undetermined",
        RlSampleError::NeedsBackend(_) => "rlsample_backend_required",
    }
}

/// 把 [`RlSampleError`] 变成带原因与解锁条件的失败结果。
pub(super) fn rlsample_failure_of(operation: &Operation, error: RlSampleError) -> OperationResult {
    failure(
        operation,
        rlsample_status_of(&error),
        rlsample_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 BayesError 的三态语义映射到组件协议状态。
pub(super) fn bayes_status_of(error: &BayesError) -> ResultStatus {
    match error {
        BayesError::Missing(_) => ResultStatus::NeedsInput,
        BayesError::Undetermined(_) => ResultStatus::Undetermined,
        BayesError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn bayes_code_of(error: &BayesError) -> &'static str {
    match error {
        BayesError::Missing(_) => "bayes_input_missing",
        BayesError::Undetermined(_) => "bayes_undetermined",
        BayesError::NeedsBackend(_) => "bayes_backend_required",
    }
}

/// 把 [`BayesError`] 变成带原因与解锁条件的失败结果。
pub(super) fn bayes_failure_of(operation: &Operation, error: BayesError) -> OperationResult {
    failure(
        operation,
        bayes_status_of(&error),
        bayes_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 DpError 的三态语义映射到组件协议状态。
pub(super) fn dp_status_of(error: &DpError) -> ResultStatus {
    match error {
        DpError::Missing(_) => ResultStatus::NeedsInput,
        DpError::Undetermined(_) => ResultStatus::Undetermined,
        DpError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn dp_code_of(error: &DpError) -> &'static str {
    match error {
        DpError::Missing(_) => "dp_input_missing",
        DpError::Undetermined(_) => "dp_undetermined",
        DpError::NeedsBackend(_) => "dp_backend_required",
    }
}

/// 把 [`DpError`] 变成带原因与解锁条件的失败结果。
pub(super) fn dp_failure_of(operation: &Operation, error: DpError) -> OperationResult {
    failure(
        operation,
        dp_status_of(&error),
        dp_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 CausalError 的三态语义映射到组件协议状态。
pub(super) fn causal_status_of(error: &CausalError) -> ResultStatus {
    match error {
        CausalError::Missing(_) => ResultStatus::NeedsInput,
        CausalError::Undetermined(_) => ResultStatus::Undetermined,
        CausalError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn causal_code_of(error: &CausalError) -> &'static str {
    match error {
        CausalError::Missing(_) => "causal_input_missing",
        CausalError::Undetermined(_) => "causal_undetermined",
        CausalError::NeedsBackend(_) => "causal_backend_required",
    }
}

/// 把 [`CausalError`] 变成带原因与解锁条件的失败结果。
pub(super) fn causal_failure_of(operation: &Operation, error: CausalError) -> OperationResult {
    failure(
        operation,
        causal_status_of(&error),
        causal_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 GameError 的三态语义映射到组件协议状态。
pub(super) fn game_status_of(error: &GameError) -> ResultStatus {
    match error {
        GameError::Missing(_) => ResultStatus::NeedsInput,
        GameError::Undetermined(_) => ResultStatus::Undetermined,
        GameError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn game_code_of(error: &GameError) -> &'static str {
    match error {
        GameError::Missing(_) => "game_input_missing",
        GameError::Undetermined(_) => "game_undetermined",
        GameError::NeedsBackend(_) => "game_backend_required",
    }
}

/// 把 [`GameError`] 变成带原因与解锁条件的失败结果。
pub(super) fn game_failure_of(operation: &Operation, error: GameError) -> OperationResult {
    failure(
        operation,
        game_status_of(&error),
        game_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 QueryError 的三态语义映射到组件协议状态。
pub(super) fn query_status_of(error: &QueryError) -> ResultStatus {
    match error {
        QueryError::Missing(_) => ResultStatus::NeedsInput,
        QueryError::Undetermined(_) => ResultStatus::Undetermined,
        QueryError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn query_code_of(error: &QueryError) -> &'static str {
    match error {
        QueryError::Missing(_) => "query_input_missing",
        QueryError::Undetermined(_) => "query_undetermined",
        QueryError::NeedsBackend(_) => "query_backend_required",
    }
}

/// 把 [`QueryError`] 变成带原因与解锁条件的失败结果。
pub(super) fn query_failure_of(operation: &Operation, error: QueryError) -> OperationResult {
    failure(
        operation,
        query_status_of(&error),
        query_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 GnnError 的三态语义映射到组件协议状态。
pub(super) fn gnn_status_of(error: &GnnError) -> ResultStatus {
    match error {
        GnnError::Missing(_) => ResultStatus::NeedsInput,
        GnnError::Undetermined(_) => ResultStatus::Undetermined,
        GnnError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn gnn_code_of(error: &GnnError) -> &'static str {
    match error {
        GnnError::Missing(_) => "gnn_input_missing",
        GnnError::Undetermined(_) => "gnn_undetermined",
        GnnError::NeedsBackend(_) => "gnn_backend_required",
    }
}

/// 把 [`GnnError`] 变成带原因与解锁条件的失败结果。
pub(super) fn gnn_failure_of(operation: &Operation, error: GnnError) -> OperationResult {
    failure(
        operation,
        gnn_status_of(&error),
        gnn_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 MiError 的三态语义映射到组件协议状态。
pub(super) fn mi_status_of(error: &MiError) -> ResultStatus {
    match error {
        MiError::Missing(_) => ResultStatus::NeedsInput,
        MiError::Undetermined(_) => ResultStatus::Undetermined,
        MiError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn mi_code_of(error: &MiError) -> &'static str {
    match error {
        MiError::Missing(_) => "mi_input_missing",
        MiError::Undetermined(_) => "mi_undetermined",
        MiError::NeedsBackend(_) => "mi_backend_required",
    }
}

/// 把 [`MiError`] 变成带原因与解锁条件的失败结果。
pub(super) fn mi_failure_of(operation: &Operation, error: MiError) -> OperationResult {
    failure(
        operation,
        mi_status_of(&error),
        mi_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// 把 LabelNoiseError 的三态语义映射到组件协议状态。
pub(super) fn labelnoise_status_of(error: &LabelNoiseError) -> ResultStatus {
    match error {
        LabelNoiseError::Missing(_) => ResultStatus::NeedsInput,
        LabelNoiseError::Undetermined(_) => ResultStatus::Undetermined,
        LabelNoiseError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn labelnoise_code_of(error: &LabelNoiseError) -> &'static str {
    match error {
        LabelNoiseError::Missing(_) => "labelnoise_input_missing",
        LabelNoiseError::Undetermined(_) => "labelnoise_undetermined",
        LabelNoiseError::NeedsBackend(_) => "labelnoise_backend_required",
    }
}

/// 把 [`LabelNoiseError`] 变成带原因与解锁条件的失败结果。
pub(super) fn labelnoise_failure_of(operation: &Operation, error: LabelNoiseError) -> OperationResult {
    failure(
        operation,
        labelnoise_status_of(&error),
        labelnoise_code_of(&error),
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

pub(super) fn status_of(error: &LearningError) -> ResultStatus {
    match error {
        LearningError::Missing(_) => ResultStatus::NeedsInput,
        LearningError::Undetermined(_) => ResultStatus::Undetermined,
        LearningError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

pub(super) fn code_of(error: &LearningError) -> &'static str {
    match error {
        LearningError::Missing(_) => "learning_input_missing",
        LearningError::Undetermined(_) => "learning_undetermined",
        LearningError::NeedsBackend(_) => "learning_backend_required",
    }
}

/// 把 [`LearningError`] 变成带原因与解锁条件的失败结果。
pub(super) fn failure_of(operation: &Operation, error: LearningError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared parameter or complete the named backend",
    )
}
