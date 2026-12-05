//! 枚举上界与求值失败的三态契约（诚实状态语义）。

/// 枚举自限：`2^n` 个符号模式，`n ≤ 16`（`2^16 = 65536`）。
pub const MAX_ENUMERATION_N: u32 = 16;

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum LocalradError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用 / 前提不成立（已算出的部分保留）。
    Undetermined(String),
    /// 需要 L1 数据 / L2 前向 / L5 训练产物。
    NeedsBackend(String),
}

impl LocalradError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        LocalradError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        LocalradError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        LocalradError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            LocalradError::Missing(reason)
            | LocalradError::Undetermined(reason)
            | LocalradError::NeedsBackend(reason) => reason,
        }
    }
}

