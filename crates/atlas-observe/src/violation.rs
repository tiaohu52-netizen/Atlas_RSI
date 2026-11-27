//! 校验结果的统一形状：**规则 id + 中文消息**。
//!
//! 计划与记录的校验返回 [`Violation`] 而不是裸 `String`，这样：
//!
//! - `atlas check` 可以按 `code` 分类 / 抑制 / 计数，而不必解析中文；
//! - 消息统一由 [`Violation::render`] 渲染成 `[code] subject: message`，
//!   调用方拿到的字符串与 [`crate::ClosureViolation`] 的 `Display` 一致；
//! - 每条消息都必须同时含**阈值**与**修法**，这是本 crate 的写作约定。
//!
//! 与 `atlas_compute::GraphViolation` 的区别：那里只有图级规则；这里把结构
//! 违规也带上 code，因为观测计划的违规类别（级别 / 目标 / 采样 / 状态 / 成本 /
//! 改写）本来就是彼此独立的检查项。

use std::fmt;

/// 一条校验违规。
///
/// 同时实现 `Serialize`：`atlas check --json` 可以直接透传结构化违规
/// （`{code, subject, message}`），不必再拆字段。
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Violation {
    /// 规则 id（`observe.*`）；结构类违规可能用更细的 code（如 `schema.unsupported`）。
    pub code: &'static str,
    /// 产物里的位置（`nodes[0].outputs[1]` / `plan.id` / `-`）。
    pub subject: String,
    /// 原因（含阈值）与修法。
    pub message: String,
}

impl Violation {
    /// 构造一条违规。
    pub fn new(code: &'static str, subject: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code,
            subject: subject.into(),
            message: message.into(),
        }
    }

    /// 渲染成 `[code] subject: message`。
    pub fn render(&self) -> String {
        format!("[{}] {}: {}", self.code, self.subject, self.message)
    }
}

impl fmt::Display for Violation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.render())
    }
}

#[cfg(test)]
mod tests;
