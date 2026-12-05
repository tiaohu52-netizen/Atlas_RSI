//! 求值失败的三态契约：缺输入 / 数学不适用 / 需要后端（诚实状态语义）。

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum ExtrapError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用 / 前提不成立（已算出的部分保留）。
    Undetermined(String),
    /// 需要 L1 权重或 L2 一次长上下文前向。
    NeedsBackend(String),
}

impl ExtrapError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        ExtrapError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        ExtrapError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        ExtrapError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            ExtrapError::Missing(reason)
            | ExtrapError::Undetermined(reason)
            | ExtrapError::NeedsBackend(reason) => reason,
        }
    }
}

