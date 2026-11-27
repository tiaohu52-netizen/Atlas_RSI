//! 观测目标 [`NodeTarget`]：模块 / 角色 / 路径寻址。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::enums::{is_known_target_kind, TargetKind};
use crate::closure::RULE_TARGET;
use crate::violation::Violation;

/// 模块 / 角色 / 路径寻址。
///
/// `value` 是寻址主键（模块名 / 角色名 / 路径串），`port` 是目标上的子位置
/// （`weight` / `bias` / `out` / 空表示整体），`selector` 是附加过滤条件
/// （层号范围、名字正则、轴……）。全部开放，由后端解释。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NodeTarget {
    /// 寻址方式；开放词表（`module` / `role` / `path`）。
    pub kind: String,
    /// 寻址主键。
    pub value: String,
    /// 目标上的子位置；空 = 整体。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub port: String,
    /// 附加过滤条件（开放）。
    #[serde(default)]
    pub selector: Map<String, Value>,
}

impl NodeTarget {
    /// 用某个寻址方式 + 主键构造一个目标（无子位置、无过滤条件）。
    pub fn new(kind: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            value: value.into(),
            port: String::new(),
            selector: Map::new(),
        }
    }

    /// 把一个 `"module:blocks.0.attn"` 形式的定位符解析成目标。
    ///
    /// 只认首个 `:` 之前是已知 `kind` 的写法；没有 `:` 或首个 `:` 之前不是
    /// 已知 kind 时按 `module` 处理。这是给记录溯源用的轻量解析，不做语义校验。
    pub fn parse(locator: &str) -> Self {
        let (kind, value) = match locator.split_once(':') {
            Some((kind, value)) if is_known_target_kind(kind) => {
                (kind.to_string(), value.to_string())
            }
            _ => (TargetKind::Module.as_str().to_string(), locator.to_string()),
        };
        Self::new(kind, value)
    }

    /// 生成稳定的定位字符串（`kind:value`，带端口时追加 `#port`）。
    ///
    /// 记录回填溯源、[`crate::StreamState`] 的摘要都用它，保证「同目标同字符串」。
    pub fn locator(&self) -> String {
        let mut out = format!("{}:{}", self.kind, self.value);
        if !self.port.is_empty() {
            out.push('#');
            out.push_str(&self.port);
        }
        out
    }

    /// 校验：寻址方式与主键都必须非空；未知寻址方式不判违规。
    pub fn violations(&self, at: &str) -> Vec<Violation> {
        let mut out = Vec::new();
        if self.kind.trim().is_empty() {
            out.push(Violation::new(
                RULE_TARGET,
                format!("{at}.kind"),
                "为空（阈值：非空）；目标必须声明寻址方式 —— 写 `module` / `role` / `path` 或后端认识的名字",
            ));
        }
        if self.value.trim().is_empty() {
            out.push(Violation::new(
                RULE_TARGET,
                format!("{at}.value"),
                "为空（阈值：非空）；空目标等于没有观测对象 —— 补上模块名 / 角色名 / 路径，或删掉整个 target",
            ));
        }
        out
    }
}
