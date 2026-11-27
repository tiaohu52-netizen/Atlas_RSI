//! 模型清单：适配器扫出来的**结构事实**（参数量、角色分组、层、权重哈希）。
//!
//! **为什么要单独一个 kind**：这份产物以前写 `atlas.declaration/1`（权重扫描）或
//! `atlas.declaration/2`（torch 模块树），而 `atlas.declaration/*` 是**自测量声明**
//! （模型自报内部通路与可观测量）的版本号 —— 两个概念的字段集毫无重叠。
//! 挂声明的 id 的后果不是「版本旧」，而是校验整层失效：注册表把 `/1`、`/2` 当
//! legacy 识别，`atlas check` 对它们明说「没有 Rust 类型契约，未做字段级校验」，
//! 于是清单里 `roles` 少一组、`n_params` 写成 0、层索引写错都不会红。
//! 清单与声明是两个概念，就该是两个 kind：这里给清单一份真实的字段级契约。
//!
//! 契约只钉**事实**：计数与分组必须是数、必须成对出现；`config` / `capabilities` /
//! 块内形状是家族相关的开放细节，由生产端（适配器）与公式类型检查各自负责，
//! 不在这里冻结成第二份名单。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// 模型清单的格式版本。
pub const SCHEMA_MODEL_MANIFEST: &str = "atlas.model_manifest/1";

fn default_schema() -> String {
    SCHEMA_MODEL_MANIFEST.to_string()
}

/// 一层的块汇总。
///
/// `index` 与 `params` 是可比对的事实（层号、该层参数量）；`blocks` 里每个块
/// 带什么细节由各家族的扫描决定，所以保持开放 —— 但键必须是字符串，值必须是对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ManifestLayer {
    /// 层序号（从 0 开始）。
    pub index: u64,
    /// 该层参数量。
    #[serde(default)]
    pub params: u64,
    /// 该层里的块（角色名 ⇒ 块的细节）。
    #[serde(default)]
    pub blocks: BTreeMap<String, Map<String, Value>>,
}

/// 清单的结构部分。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ManifestStructure {
    /// 逐层汇总。
    #[serde(default)]
    pub layers: Vec<ManifestLayer>,
    /// 没归进任何层的张量名（扫描器认不出的部分必须看得见，不许静默丢掉）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unmapped: Vec<String>,
    /// 未归入的条数；与 `unmapped` 的长度对得上时才算说得通。
    #[serde(default, skip_serializing_if = "is_zero")]
    pub n_unmapped: u64,
}

impl Default for ManifestStructure {
    fn default() -> Self {
        Self { layers: Vec::new(), unmapped: Vec::new(), n_unmapped: 0 }
    }
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// 一个模型的清单：它是**扫描结果**，不是模型自报的声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelManifest {
    /// 格式版本（`atlas.model_manifest/1`）。
    #[serde(default = "default_schema")]
    pub schema: String,
    /// 模型名（人看的）。
    pub name: String,
    /// 模型类别名（wire 上仍叫 `class`；Rust 里 `class` 是关键字）。
    #[serde(rename = "class")]
    pub model_class: String,
    /// 生成时间（可选；由扫描端决定要不要记）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created: Option<String>,
    /// 模型配置（家族相关的开放键值）。
    #[serde(default)]
    pub config: Map<String, Value>,
    /// 参数量。
    pub n_params: u64,
    /// 可训练参数量；不区分时缺省为 0（与旧的权重扫描清单一致）。
    #[serde(default)]
    pub n_trainable: u64,
    /// 模块数。
    pub n_modules: u64,
    /// 层数（按聚出来的层算，与家族命名无关）。
    pub n_layers: u64,
    /// 角色 ⇒ 该角色的张量名。与 [`ModelManifest::role_params`] 成对出现：
    /// 只给一份就等于让读者猜另一份。
    pub roles: BTreeMap<String, Vec<String>>,
    /// 角色 ⇒ 该角色参数量。
    pub role_params: BTreeMap<String, u64>,
    /// 能力位（MoE / 专家数 / 词表 / dtype……由适配器写，Atlas 不维护允许名单）。
    #[serde(default)]
    pub capabilities: Map<String, Value>,
    /// 结构部分（逐层汇总与未归入项）。
    #[serde(default)]
    pub structure: ManifestStructure,
    /// 权重哈希（采样摘要，不是完整内容哈希；跨产物身份仍需独立见证）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_hash: Option<String>,
}

impl ModelManifest {
    /// 跨字段不变量；`at` 是它在宿主产物里的位置。
    ///
    /// schema 只能分别说「这些是数」「这些是映射」，说不了「两边得对上」，
    /// 所以这条留给 `atlas check` 的语义层。
    pub fn violations(&self, at: &str) -> Vec<String> {
        let mut out = Vec::new();
        for key in ["name", "model_class"] {
            let value = if key == "name" { &self.name } else { &self.model_class };
            if value.trim().is_empty() {
                out.push(format!("{at}.{key} 是空字符串；清单必须说清扫的是哪个模型"));
            }
        }
        let orphan_roles: Vec<&String> = self.roles.keys()
            .filter(|role| !self.role_params.contains_key(*role)).collect();
        let orphan_params: Vec<&String> = self.role_params.keys()
            .filter(|role| !self.roles.contains_key(*role)).collect();
        if !orphan_roles.is_empty() {
            out.push(format!("{at}.roles 有角色 {}，但 role_params 没有对应条目",
                             orphan_roles.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" / ")));
        }
        if !orphan_params.is_empty() {
            out.push(format!("{at}.role_params 有角色 {}，但 roles 没有对应条目",
                             orphan_params.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" / ")));
        }
        let mut seen: Vec<u64> = Vec::new();
        for layer in &self.structure.layers {
            if seen.contains(&layer.index) {
                out.push(format!("{at}.structure.layers 出现重复层号 {}", layer.index));
            }
            seen.push(layer.index);
        }
        if self.structure.n_unmapped != self.structure.unmapped.len() as u64 {
            out.push(format!(
                "{at}.structure.n_unmapped = {}，但 unmapped 列了 {} 条",
                self.structure.n_unmapped,
                self.structure.unmapped.len()
            ));
        }
        if (self.n_params == 0) != self.roles.values().all(Vec::is_empty) {
            out.push(format!(
                "{at}.n_params = {} 与 roles 是否为空不一致（有角色却没参数量，或反之）",
                self.n_params
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests;
