//! 错误类型：缺输入、未定、需要后端三类，携带可读的具名原因。
//!
//! 三态不折叠：缺声明报 `missing`，域外或公式失败报 `undetermined`，
//! 需要真实前向报 `needs_backend`；绝不折成 0、false 或空结果。
/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum MoeError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用 / 输入非法（哪个前提不成立，已算出的部分保留）。
    Undetermined(String),
    /// 需要 L2 前向的 router logits。
    NeedsBackend(String),
}

impl From<atlas_compute::ExecFailure> for MoeError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        MoeError::Undetermined(failure.reason().to_string())
    }
}

impl MoeError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        MoeError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        MoeError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        MoeError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            MoeError::Missing(reason)
            | MoeError::Undetermined(reason)
            | MoeError::NeedsBackend(reason) => reason,
        }
    }
}
