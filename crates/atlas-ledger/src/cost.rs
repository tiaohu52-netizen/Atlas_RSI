//! 计量成本：查询规划与账本条目共用。
//!
//! 成本必须带单位，且只在**同一单位**内可加；跨单位比较是错误，
//! 由调用方显式换算，不能默认当成同一个数。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::LedgerError;

/// 计量成本。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Cost {
    /// 单位：`forward` / `backward` / `hvp` / `step` / …
    pub unit: String,
    /// 数量。
    pub n: f64,
}

/// 未声明成本时的保守默认：按 1 次前向计。
///
/// 这是**声明过的默认值**，不是“免费”；读者能在产物里看到 `unit=forward,n=1`。
pub fn default_cost() -> Cost {
    Cost {
        unit: "forward".to_string(),
        n: 1.0,
    }
}

impl Cost {
    /// 构造并校验。
    pub fn new(unit: impl Into<String>, n: f64) -> Result<Self, LedgerError> {
        let cost = Cost {
            unit: unit.into(),
            n,
        };
        cost.validate()?;
        Ok(cost)
    }

    /// 非负有限、单位非空。
    pub fn validate(&self) -> Result<(), LedgerError> {
        if self.unit.trim().is_empty() {
            return Err(LedgerError::invalid("cost.unit", "不能为空"));
        }
        if !self.n.is_finite() || self.n < 0.0 {
            return Err(LedgerError::invalid(
                "cost.n",
                format!("必须为非负有限数，得到 {}", self.n),
            ));
        }
        Ok(())
    }
}
