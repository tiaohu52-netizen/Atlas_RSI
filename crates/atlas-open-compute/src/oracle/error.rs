//! 错误类型：无效输入与预算超限两类，携带可读的具名原因。
//!
//! 两类错误不合并：预算是自限的，超过上限报预算错误，不降级成「缺输入」，
//! 也不折算成 0 或空结果。

#[derive(Clone, Debug)]
pub(super) struct OracleError {
    pub(super) kind: ErrorKind,
    pub(super) message: String,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ErrorKind {
    Invalid,
    Budget { actual: usize, allowed: usize },
}

impl From<String> for OracleError {
    fn from(message: String) -> Self {
        Self::invalid(message)
    }
}

impl OracleError {
    pub(super) fn invalid(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Invalid,
            message: message.into(),
        }
    }

    pub(super) fn budget(limit: &str, actual: usize, allowed: usize) -> Self {
        Self {
            kind: ErrorKind::Budget { actual, allowed },
            message: format!("{limit} exceeded: {actual} > {allowed}"),
        }
    }
}
