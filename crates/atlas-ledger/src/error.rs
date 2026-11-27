//! 账本的显式错误。
//!
//! 账本的原则是「不可靠要看得见」：遇到缺因子、维度不符、奇异矩阵、
//! 不可组合的 band 时一律报错或标 `U/P`，**不补 0、不静默跳过**。

/// 账本错误。
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LedgerError {
    /// 输入字段不合法。
    #[error("输入不合法：{0}")]
    Invalid(String),
    /// 维度不一致。
    #[error("维度不一致：{0}")]
    Dimension(String),
    /// 数值非有限。
    #[error("非有限数值：{0}")]
    NonFinite(String),
    /// 线性代数失败（奇异、非正定、迭代不收敛）。
    #[error("线性代数失败：{0}")]
    Linear(String),
    /// 组合两条不可组合的记录。
    #[error("不可组合：{0}")]
    Incompatible(String),
    /// 违反设计不变量（只由审计使用）。
    #[error("不变量被违反：{0}")]
    Invariant(String),
}

impl LedgerError {
    /// 便捷构造：带字段名的非法输入。
    pub fn invalid(field: &str, reason: impl Into<String>) -> Self {
        LedgerError::Invalid(format!("{field}: {}", reason.into()))
    }
}

/// 要求数值有限。
pub fn finite(value: f64, what: &str) -> Result<f64, LedgerError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(LedgerError::NonFinite(what.to_string()))
    }
}

/// 要求数值有限且落在闭区间内。
pub fn in_range(value: f64, lo: f64, hi: f64, what: &str) -> Result<f64, LedgerError> {
    finite(value, what)?;
    if value < lo || value > hi {
        return Err(LedgerError::invalid(
            what,
            format!("必须在 [{lo}, {hi}]，得到 {value}"),
        ));
    }
    Ok(value)
}
