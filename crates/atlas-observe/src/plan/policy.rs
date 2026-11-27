//! 采样 / 状态 / 成本三类策略声明。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// 采样策略：抽哪个子集、抽多少、什么时候停。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SamplingPolicy {
    /// 采样方法；开放词表（`uniform` / `every_n` / `reservoir` / 任意）。
    pub method: String,
    /// 随机种子（可复现要求）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// 采样条数上限；必须 > 0。
    #[serde(default)]
    pub count: u64,
    /// 停止条件；开放词表（`count` / `budget` / `manual` / 任意）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub stopping: String,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl SamplingPolicy {
    /// 最简单的采样策略：方法 + 条数，不带种子与停止条件。
    pub fn counters(method: impl Into<String>, count: u64) -> Self {
        Self {
            method: method.into(),
            seed: None,
            count,
            stopping: String::new(),
            meta: Map::new(),
        }
    }
}

/// 流式 / 可变状态的声明。
///
/// 观测可以在时间上连续（逐 step、逐 token）：这时每条记录读的是同一份状态的
/// 某一个版本。`shape` 必须**显式声明**（空 shape 视为违规），否则跨记录对齐
/// 只能靠猜；`checkpoint` 为真时，带 ok 值的记录必须回填 `freshness`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StateSpec {
    /// 状态 id；标识一份状态。
    pub id: String,
    /// 元素类型；开放词表。空 = 未声明。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub dtype: String,
    /// 形状；空数组视为违规（必须显式声明，标量写 `[1]`）。
    #[serde(default)]
    pub shape: Vec<u64>,
    /// 起始版本号。
    #[serde(default)]
    pub version: u64,
    /// 是否要求检查点（可回到某个版本重放）。
    #[serde(default)]
    pub checkpoint: bool,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 成本声明与预算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CostSpec {
    /// 预估成本；必须 ≥ 0 的有限数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated: Option<f64>,
    /// 成本单位；开放词表（`forward` / `flops` / `ms` / 任意）。空 = 未声明。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub unit: String,
    /// 估算依据；开放词表（`analytic` / `measured` / `backend` / 任意）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub basis: String,
    /// 预算上限；必须 ≥ 0。超出时观测应被丢弃（记 `dropped`）而不是静默照跑。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<f64>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl CostSpec {
    /// 只给预估成本的声明（单位与依据留空）。
    pub fn estimated(estimated: f64) -> Self {
        Self {
            estimated: Some(estimated),
            unit: String::new(),
            basis: String::new(),
            budget: None,
            meta: Map::new(),
        }
    }
}
