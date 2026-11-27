//! 定义规范化的契约类型（设计 §4 `normalize`、§2.3 身份）。
//!
//! **为什么类型住在这里而算法住在 `atlas-formula`**：摘要的判据是「定义的内容」，
//! 而内容只有看得见公式 AST 的上层才读得到；`atlas-core` 只允许
//! serde / serde_json / schemars / thiserror，没有哈希实现，也不该认识公式语法。
//! 所以这里放**产物与请求的形状**（可导出 schema、可落盘、可被比较层读取），
//! 规范化与哈希在 `atlas_formula::normalize` 里做。
//!
//! 这两个类型是 §2.3 的**生产者**：`Caliber.estimator` 想从「名字相等」升级为
//! 「定义摘要相等」，必须先有人能从 IR 定义稳定地算出摘要并写进契约字段
//! （`definition::ESTIMATOR_DIGEST_KEY`）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 规范化请求文档的 schema 标识。
pub const SCHEMA_NORMALIZE_REQUEST: &str = "atlas.normalize_request/1";
/// 规范化产物文档的 schema 标识。
pub const SCHEMA_NORMALIZED_DEFINITION: &str = "atlas.normalized_definition/1";

/// 规范形文本的格式版本。
///
/// **为什么版本要进摘要**：改了规范化的写法（例如新增一类参与摘要的属性）就会改
/// 所有摘要。把格式写进文本第一行，新旧摘要自然不同，不会有两份「同一个定义」的
/// 摘要互相冒充。
pub const NORMALIZE_FORMAT: &str = "atlas.normalize/1";

/// `normalize` 组件的输入端口。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NormalizeRequest {
    /// 契约标识。
    pub schema: String,
    /// 待规范化的 IR 定义文本（`.atlas` 源，一份文本里可以有多条定义）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<String>,
    /// 要输出规范形与摘要的定义名；空 = 输入文本里的全部定义。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub select: Vec<String>,
    /// 是否把随二进制分发的公式库也当作可引用、可选择、可比较的定义。
    #[serde(default = "default_shipped")]
    pub shipped: bool,
    /// 追加的「只作展示 / 路由，不进摘要」的属性名。
    ///
    /// 组件本身已经知道最小集合（`op` / `family` / `level`：算子名、族名、层级都是
    /// 路由与展示，不是数学）；这里给调用方**扩充**的口子，不能反过来把参与摘要的
    /// 属性挤出去——缩小表达能力是不允许的。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_display_attrs: Vec<String>,
}

fn default_shipped() -> bool {
    true
}

impl NormalizeRequest {
    /// 构造请求（`shipped` 默认开）。
    pub fn new(sources: Vec<String>) -> Self {
        Self {
            schema: SCHEMA_NORMALIZE_REQUEST.to_string(),
            sources,
            select: Vec::new(),
            shipped: true,
            extra_display_attrs: Vec::new(),
        }
    }
}

/// 一条定义的规范形与内容摘要。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct NormalizedDefinition {
    /// 展示名（名字**不进摘要**：§2.3「名字只作展示」）。
    pub name: String,
    /// 定义形态：`formula`（有公式体）/ `declare`（声明-only 签名）。
    pub kind: String,
    /// 内容摘要：`sha256:<hex>`，由 `canonical` 算出。
    pub digest: String,
    /// 规范形文本（人可复核；同一段文本必然同一个摘要）。
    pub canonical: String,
    /// 这条定义声明的算子名（来自 `@op`，展示与路由用）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ops: Vec<String>,
    /// 被这条定义引用到的其它定义摘要（一层即够：被引者的摘要已经传递了它自己的依赖）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dependencies: Vec<String>,
}

/// `normalize` 的产物：一组定义及其内容摘要。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct NormalizedDefinitions {
    /// 契约标识。
    pub schema: String,
    /// 规范形文本的格式版本（见 [`NORMALIZE_FORMAT`]）。
    pub format: String,
    /// 按名字典序排列的定义摘要。
    pub definitions: Vec<NormalizedDefinition>,
    /// 本次输入覆盖了哪条分发定义（同名覆盖必须可见，不静默替换）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shadowed: Vec<String>,
}

impl NormalizedDefinitions {
    /// 构造产物（格式版本单处书写）。
    pub fn new(definitions: Vec<NormalizedDefinition>) -> Self {
        Self {
            schema: SCHEMA_NORMALIZED_DEFINITION.to_string(),
            format: NORMALIZE_FORMAT.to_string(),
            definitions,
            shadowed: Vec::new(),
        }
    }
    /// 按展示名查一条规范化结果。
    pub fn get(&self, name: &str) -> Option<&NormalizedDefinition> {
        self.definitions.iter().find(|item| item.name == name)
    }
}

#[cfg(test)]
mod tests;
