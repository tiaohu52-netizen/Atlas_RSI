//! 观测端口 [`ObservationPort`]：一次观测产出的一个值。

use atlas_compute::ValueIdentity;
use atlas_core::Unit;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::defaults::default_port_kind;
use super::enums::PortKind;
use crate::closure::RULE_TARGET;
use crate::violation::Violation;

/// 观测端口：一次观测产出的一个值。
///
/// `identity` 是可选的：event / artifact 端口通常没有值身份（它们不是测量量）；
/// 若声明了，单位必须是非量纲的 [`Unit::Scalar`] —— 见 [`Self::violations`]。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationPort {
    /// 端口名；同一节点内唯一。
    pub name: String,
    /// 值身份；primary 必须给出；event / artifact 可省略。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<ValueIdentity>,
    /// 端口种类；默认 `primary`。
    #[serde(default = "default_port_kind")]
    pub kind: PortKind,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl ObservationPort {
    /// 便捷构造：名字 + 身份，种类为 `primary`（仅用于测试与迁移）。
    pub fn new(name: impl Into<String>, identity: ValueIdentity) -> Self {
        Self {
            name: name.into(),
            identity: Some(identity),
            kind: PortKind::Primary,
            meta: Map::new(),
        }
    }

    /// 旁路端口：名字 + 种类，不带身份（side / event / artifact）。
    pub fn sink(name: impl Into<String>, kind: PortKind) -> Self {
        Self {
            name: name.into(),
            identity: None,
            kind,
            meta: Map::new(),
        }
    }

    /// 校验端口自身：名字非空、event / artifact 的身份约束、primary 必须有身份。
    ///
    /// event / artifact 端口**不得声明 unit 与 identity**；若要声明，必须是
    /// 非量纲的 [`Unit::Scalar`]。事件和附件不是测量量，给它们挂 `nll` /
    /// `nat/token` 会让下游误把它们拿去和真实测量比较。单位是开放词表，
    /// 这里按字面比较：Atlas 不认识的自定义单位（如 `bits_per_token`）
    /// 与已知量纲单位一样会被拒 —— 这是有意的保守，因为无法证明它无量纲。
    /// 真正无量纲的语义只有 `scalar` 一个，所以限制写死在 `scalar` 上。
    pub fn violations(&self, at: &str) -> Vec<Violation> {
        let mut out = Vec::new();
        if self.name.trim().is_empty() {
            out.push(Violation::new(
                RULE_TARGET,
                format!("{at}.name"),
                "为空；端口必须有名字",
            ));
        }
        if matches!(self.kind, PortKind::Event | PortKind::Artifact) {
            if let Some(identity) = &self.identity {
                if identity.unit != Unit::Scalar {
                    out.push(Violation::new(
                        RULE_TARGET,
                        format!("{at}.identity.unit"),
                        format!(
                            "为 `{}`（阈值：`{}` 或省略 identity）；`{}` 端口不是测量量、\
                             不得声明量纲单位 —— 要么省略 identity，要么把 unit 写成 `{}`",
                            identity.unit.as_str(),
                            Unit::Scalar.as_str(),
                            self.kind.as_str(),
                            Unit::Scalar.as_str()
                        ),
                    ));
                }
            }
        }
        if self.kind.requires_consumer() && self.identity.is_none() {
            out.push(Violation::new(
                RULE_TARGET,
                format!("{at}.identity"),
                format!(
                    "缺失（阈值：`{}` 端口必须带身份）；否则它产出的数字无法进入任何比较 —— \
                     补上 identity，或改成 side / event / artifact",
                    self.kind.as_str()
                ),
            ));
        }
        if let Some(identity) = &self.identity {
            for message in identity.violations(at) {
                out.push(Violation::new(RULE_TARGET, at, message));
            }
        }
        out
    }
}
