//! `atlas.foundry_axis_twins/1`：声明轴是否真的被工件与装载路径实现。
//!
//! 规格里写 `norm_kind=layernorm`、`norm_placement=post` 并不等于工件真的执行
//! LayerNorm / post-norm：v1 的工件只有 config 字段，装载方仍按 Llama 默认
//! 语义跑。检测方式不是读声明，而是**函数指纹**：
//!
//! - 取一对**单轴孪生**规格：同 seed、同形状、只有一个轴取值不同；
//! - 各自过 Atlas 的装载路径（`foundry:` 适配器）做同输入前向，取 logits 指纹；
//! - 两个指纹必须不同。相同 ⇒ 该轴没有进入计算图，即 `unrealized`。
//!
//! 这是「声明 ⇒ 实现」的证伪测试：把某一轴的工件换成另一轴的副本，规则必须拒绝。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// schema id。
pub const SCHEMA_FOUNDRY_AXIS_TWINS: &str = "atlas.foundry_axis_twins/1";

/// 一对单轴孪生：除 `axis` 外规格相同，各自的前向指纹。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AxisTwin {
    /// 被检验的轴名（`norm_kind` / `norm_placement` / `activation` / `attention_kind`）。
    pub axis: String,
    /// 左侧规格 id。
    pub left_spec: String,
    /// 右侧规格 id。
    pub right_spec: String,
    /// 左侧轴取值。
    pub left_value: String,
    /// 右侧轴取值。
    pub right_value: String,
    /// 左侧前向指纹（`sha256:...`）。
    pub left_fingerprint: String,
    /// 右侧前向指纹（`sha256:...`）。
    pub right_fingerprint: String,
    /// 两侧指纹不同即该轴进入计算图。
    pub realized: bool,
}

/// `atlas.foundry_axis_twins/1` 根对象。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AxisTwins {
    /// 格式版本。
    pub schema: String,
    /// 产者脚本。
    pub generator: String,
    /// 产者版本。
    pub generator_version: String,
    /// 参与检验的规格摘要（锁定输入）。
    pub spec_digest: String,
    /// 声明要检验的轴集合；每个轴至少要有一对孪生。
    pub axes: Vec<String>,
    /// 指纹用的输入 token。
    pub input_ids: Vec<i64>,
    /// 逐对指纹。
    pub pairs: Vec<AxisTwin>,
}

impl AxisTwin {
    /// 由指纹重算实现状态。
    pub fn recomputed_realized(&self) -> bool {
        !self.left_fingerprint.is_empty()
            && !self.right_fingerprint.is_empty()
            && self.left_fingerprint != self.right_fingerprint
    }
}

/// 规则 `foundry.axis_realized` 的判定核。
pub fn axis_twin_violations(twins: &AxisTwins) -> Vec<String> {
    let mut violations = Vec::new();
    if twins.schema != SCHEMA_FOUNDRY_AXIS_TWINS {
        violations.push(format!(
            "schema 必须是 `{SCHEMA_FOUNDRY_AXIS_TWINS}`，得到 `{}`",
            twins.schema
        ));
    }
    if twins.spec_digest.trim().is_empty() {
        violations.push("spec_digest 不能为空（必须锁定参与检验的规格）".into());
    }
    if twins.generator.trim().is_empty() || twins.generator_version.trim().is_empty() {
        violations.push("generator / generator_version 不能为空".into());
    }
    if twins.input_ids.is_empty() {
        violations.push("input_ids 不能为空（没有输入就没有函数指纹）".into());
    }
    if twins.axes.is_empty() {
        violations.push("axes 不能为空（至少要声明一个待检验轴）".into());
    }
    let mut declared = BTreeSet::new();
    for axis in &twins.axes {
        if axis.trim().is_empty() {
            violations.push("axes 含空轴名".into());
        } else if !declared.insert(axis.as_str()) {
            violations.push(format!("轴 `{axis}` 重复声明"));
        }
    }
    if twins.pairs.is_empty() {
        violations.push("pairs 为空：没有孪生对就没有实现证据".into());
        return violations;
    }
    let mut seen_pairs = BTreeSet::new();
    let mut witnessed = BTreeSet::new();
    for pair in &twins.pairs {
        let path = format!("pairs[{}:{}→{}]", pair.axis, pair.left_spec, pair.right_spec);
        if pair.axis.trim().is_empty() {
            violations.push(format!("{path}: axis 不能为空"));
            continue;
        }
        if !declared.contains(pair.axis.as_str()) {
            violations.push(format!("{path}: 轴 `{}` 不在 axes 声明里", pair.axis));
        }
        if !seen_pairs.insert((pair.axis.as_str(), pair.left_spec.as_str(), pair.right_spec.as_str())) {
            violations.push(format!("{path}: 孪生对重复"));
        }
        if pair.left_spec == pair.right_spec {
            violations.push(format!("{path}: 左右必须是不同规格"));
        }
        if pair.left_value == pair.right_value {
            violations.push(format!(
                "{path}: 轴 `{}` 两侧取值相同（{}），不是单轴孪生",
                pair.axis, pair.left_value
            ));
        }
        let recomputed = pair.recomputed_realized();
        if pair.realized != recomputed {
            violations.push(format!(
                "{path}: 声明 realized={} 与指纹重算 {} 不一致",
                pair.realized, recomputed
            ));
        }
        if !recomputed {
            violations.push(format!(
                "{path}: 轴 `{}` 的孪生指纹相同 ⇒ 该轴未进入计算图（unrealized）",
                pair.axis
            ));
        } else {
            witnessed.insert(pair.axis.as_str());
        }
    }
    for axis in &twins.axes {
        if !witnessed.contains(axis.as_str()) {
            violations.push(format!("轴 `{axis}` 没有任何一对已实现的孪生指纹"));
        }
    }
    violations
}

#[cfg(test)]
mod tests;
