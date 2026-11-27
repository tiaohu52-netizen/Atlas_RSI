//! 声明 v3 的类型：内部通路与可观测量。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use atlas_core::{Scope, Unit};

use crate::error::PlanError;

/// 声明 v3 的格式版本（SELFMEASURE §2：`atlas.declaration/3`）。
pub const SCHEMA_DECLARATION_V3: &str = "atlas.declaration/3";

/// 通路种类：查表通路。这种通路必须有 `table_ref`，否则它拿不到表。
pub const KIND_TABLE_LOOKUP: &str = "table_lookup";

/// 通路种类：状态递推通路。这种通路必须有 `state`，否则它没有状态可递推。
pub const KIND_STATE_RECURRENCE: &str = "state_recurrence";

/// 通路种类：**声明了但模型未实现**。
///
/// 为什么用 `kind` 表达这件事而不是另开一个字段：通路有没有实现，
/// 是**这条通路自己的性质**，塞进 `kind` 就够；另开字段会让声明多出一处
/// 可能与 `kind` 打架的真相来源。
pub const KIND_DECLARED_ONLY: &str = "declared_only";

/// 「声明了但模型未实现」的其它写法（同一个意思的别名）。
pub const DECLARED_ONLY_ALIASES: [&str; 3] = ["not_implemented", "unsupported", "declared-only"];

// ---------------------------------------------------------------------------
// 声明 v3 的类型
// ---------------------------------------------------------------------------

/// 通路的状态形状（SELFMEASURE §2.1 的 `state`）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PathwayState {
    /// 元素类型（如 `f32`）。
    ///
    /// 为什么是自由串而不是 atlas-core 的 `DType` 闭集：
    /// 模型内部状态可能是 `bf16`、`f16` 这类**形式层量纲之外**的类型，
    /// 塞进闭集会在读声明时就炸掉，而那条信息我们并不需要判据去用。
    pub dtype: String,
    /// 逐维长度（如 `[8, 4096]`）。
    pub shape: Vec<u64>,
}

/// 一条内部通路：模型自己拥有的中间机制，也是挂载物该落的地方。
///
/// 通路是**模型自报**的，不是我手写的（SELFMEASURE §2.1）：
/// 查表、路由、门控、状态递推、输出投影 —— 模型说它有哪条，引擎才知道能挂哪。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InternalPathway {
    /// 通路 id（如 `model.layers.N.linear_attn.in_proj`）。
    pub id: String,
    /// 语义角色（如 `ssm-like` / `attention-like`）。
    pub role: String,
    /// 通路机制（如 `table_lookup`）。
    pub kind: String,
    /// 人话：这条通路算什么。
    pub computes: String,
    /// 通路的状态（没有状态则为空）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<PathwayState>,
    /// 指向模型里查表参数的引用（查表通路才有）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table_ref: Option<String>,
}

impl InternalPathway {
    /// 通路所在的层号。
    ///
    /// 从 id 里读（`model.layers.N.…`）而不是另设字段：层号是**位置**，
    /// 位置已经写在 id 里了，再存一份就会有两个可能打架的真相来源。
    pub fn layer(&self) -> Option<u64> {
        layer_of(&self.id)
    }
}

/// 一个可观测量：模型自报它算得出的量（不是我想测的）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservableQuantity {
    /// 量的名字（如 `attn.entropy`）。
    pub quantity: String,
    /// 通路模式（如 `attention-like:L`）—— 指向一条或多条通路。
    pub path: String,
    /// 人话：这个量怎么算出来的。
    pub computes: String,
    /// 单位（PROTOCOL §1.2 的闭集）。
    pub unit: Unit,
    /// 轴（如 `["head"]`）。
    #[serde(default)]
    pub axis: Vec<String>,
    /// 估计器（判据靠它拒绝不可比的求值，PROTOCOL §1.3 不变量 4）。
    pub estimator: String,
    /// 作用域（训练口径 / 泛化口径 / 不适用）。
    pub scope: Scope,
    /// 依赖的前置量：这些量必须先算出来（SELFMEASURE §3「依赖排序」）。
    ///
    /// 为什么是可选字段：SELFMEASURE §2.2 的声明样例里没有它，
    /// 所以给它 `default` ⇒ 不写依赖的声明照样读得进。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<String>,
}

/// 声明 v3：模型自报的**内部通路**与**可观测量**。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DeclarationV3 {
    /// 格式版本（`atlas.declaration/3`）。
    #[serde(default = "default_declaration_schema")]
    pub schema: String,
    /// 模型 spec（如 `bonsai2:2000`）—— 计划要发给 worker，得知道发给谁。
    #[serde(default)]
    pub model: String,
    /// 模型自报的内部通路。
    #[serde(default)]
    pub pathways: Vec<InternalPathway>,
    /// 模型自报的可观测量。
    #[serde(default)]
    pub observables: Vec<ObservableQuantity>,
}

fn default_declaration_schema() -> String {
    SCHEMA_DECLARATION_V3.to_string()
}

impl DeclarationV3 {
    /// 按 id 找通路。
    pub fn pathway(&self, id: &str) -> Option<&InternalPathway> {
        self.pathways.iter().find(|p| p.id == id)
    }

    /// 按 (quantity, path) 找可观测量。
    pub fn observable(&self, quantity: &str, path: &str) -> Option<&ObservableQuantity> {
        self.observables
            .iter()
            .find(|o| o.quantity == quantity && o.path == path)
    }

    /// 声明是不是 v3。
    pub fn is_v3(&self) -> bool {
        self.schema == SCHEMA_DECLARATION_V3
    }

    /// 从 JSON 值读入声明。
    ///
    /// 为什么留这条缝：atlas-core 与本 crate 都可能被要求持有这份类型，
    /// 两边的结构体若不同名，转换走 serde_json 往返即可，不必互相依赖。
    pub fn from_json_value(value: &JsonValue) -> Result<Self, PlanError> {
        Ok(serde_json::from_value(value.clone())?)
    }

    /// 声明序列化成 JSON 值。
    pub fn to_json_value(&self) -> Result<JsonValue, PlanError> {
        Ok(serde_json::to_value(self)?)
    }
}

/// 从通路 id 里读层号（`model.layers.N.…`）。
fn layer_of(pathway_id: &str) -> Option<u64> {
    let mut parts = pathway_id.split('.');
    while let Some(part) = parts.next() {
        if part == "layers" {
            return parts.next().and_then(|n| n.parse::<u64>().ok());
        }
    }
    None
}
