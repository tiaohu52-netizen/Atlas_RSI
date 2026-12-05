//! FFT/WHT/NTT 精确计数的组件接入（K 系列 K40 裁决接入）。
//!
//! K40 的裁决是 `边`：operation `cost.fft_exact_count` 落在既有 `cost` 组件内，与
//! K5/K29/K35 等同组件。本 adapter 声明该 operation，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何 payload，不加载任何模型，不执行任何变换。真实信号 ⇒
//! `needs_backend`。与 **K35** `cost.fft`（FFT 渐近代价/谱方法误差）划界：本组件是
//! FFT/WHT/NTT 的**精确**运算计数与舍入增长。
//!
//! 注册语义：`cost` 组件由 K5/K29/K35 等共同拥有，而 [`crate::discovery::catalog::Catalog`]
//! 在重新注册一个 owner 时会整组替换其路由。K38 与 K40 都落在 `cost` 内，因此本 adapter
//! 复用 K38 扩展后的声明（已含 `cost.ad_error`）并追加 `cost.fft_exact_count`，使注册后
//! 既有 cost 路由与 K38 路由都不丢失；未识别的 operation 交回 K38 扩展 adapter 处理。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_fftcount::{evaluate_fft_exact_count, FftExactCountError, FftExactCountRequest};
use serde_json::json;
use std::collections::BTreeMap;

/// FFT 精确计数组件（K40 接入；纯算术，不读 payload）。
pub struct FftcountComponents;

impl ComponentAdapter for FftcountComponents {
    fn component(&self) -> Component {
        // 复用 K38 扩展后的 cost 声明（含 ad_error）并追加本 operation，
        // 避免整组替换时丢失 K5/K29/K35/K38 路由。
        let mut component = crate::adapters::aderr_components::AderrComponents.component();
        component.operations.push(operation(
            "cost",
            "fft_exact_count",
            &[(
                "request",
                atlas_fftcount::SCHEMA_FFT_EXACT_COUNT_REQUEST,
                "n (power of two) + transform (fft/wht/ntt) + unit roundoff u + modulus for ntt; no payload read",
            )],
            (
                "count",
                atlas_fftcount::SCHEMA_FFT_EXACT_COUNT,
                "exact butterfly/multiplication/addition counts + rounding growth + NTT modulus check",
            ),
            true,
            None,
        ));
        component.non_authorities.push(
            "claiming exact operation counts for a non-power-of-two length".into(),
        );
        component
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 K40 的三态语义映射到组件协议状态。
fn fftcount_status_of(error: &FftExactCountError) -> ResultStatus {
    match error {
        FftExactCountError::Missing(_) => ResultStatus::NeedsInput,
        FftExactCountError::Undetermined(_) => ResultStatus::Undetermined,
        FftExactCountError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn fftcount_code_of(error: &FftExactCountError) -> &'static str {
    match error {
        FftExactCountError::Missing(_) => "fftcount_input_missing",
        FftExactCountError::Undetermined(_) => "fftcount_undetermined",
        FftExactCountError::NeedsBackend(_) => "fftcount_backend_required",
    }
}

/// 把 [`FftExactCountError`] 变成带原因与解锁条件的失败结果。
fn fftcount_failure_of(operation: &Operation, error: FftExactCountError) -> OperationResult {
    failure(
        operation,
        fftcount_status_of(&error),
        fftcount_code_of(&error),
        "request",
        error.reason(),
        "supply the declared n/transform/u/modulus field or complete the named backend",
    )
}

/// Invoke one cost.fft_exact_count operation; other cost operations fall through to
/// the K38-extended cost adapter so the shared component keeps its full route set.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "cost.fft_exact_count" => {
            let request = match parse::<FftExactCountRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_fft_exact_count(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => fftcount_failure_of(operation, error),
            }
        }
        _ => crate::adapters::aderr_components::invoke(operation, inputs),
    }
}
