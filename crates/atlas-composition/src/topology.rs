//! 组合拓扑声明：层级 / 管线 / 注意力策略——由调用方声明，本模块只存储与校验。
//!
//! 扩展点：新拓扑类型加一个 variant + 一个校验函数，不改已有代码。

use serde::{Deserialize, Serialize};

/// 组合拓扑：模块怎么组合（层级堆叠 / 管线串联）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "topology_kind", rename_all = "snake_case")]
pub enum CompositionTopology {
    /// 沿深度堆叠（每个模块读前一模块的输出，输出写回残差流）。
    Layered {
        /// 虚拟步序列：每步引用一个 expert + module 路径。
        sequence: Vec<LayeredStep>,
    },
    /// 管线串联（A 的最终输出作为 B 的输入；不走共享残差流）。
    Pipeline {
        /// 管线阶段：每阶段引用一个 expert + module 路径。
        stages: Vec<PipelineStage>,
    },
}

/// 层级堆叠的一步。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct LayeredStep {
    /// expert id（调用方命名）。
    pub expert: String,
    /// module 路径（exact named_modules 路径）。
    pub module: String,
    /// 轮次（0 = 第一次经过该物理层；N = 第 N 次）。
    #[serde(default)]
    pub round: u32,
    /// 残差步长缩放 `α`（1.0 = 全量通过）。
    #[serde(default = "default_alpha")]
    pub alpha: f64,
    /// 注意力策略（`refresh` / `first_kv` / `first_output` / `first_input`；仅注意力层声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_policy: Option<String>,
}

fn default_alpha() -> f64 {
    1.0
}

/// 管线串联的一阶段。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PipelineStage {
    /// expert id。
    pub expert: String,
    /// module 路径。
    pub module: String,
}

/// 拓扑校验：序列非空、alpha 有限且 > 0、注意力策略在词表内。
pub fn topology_violations(topology: &CompositionTopology) -> Vec<String> {
    let mut out = Vec::new();
    match topology {
        CompositionTopology::Layered { sequence } => {
            if sequence.is_empty() {
                out.push("层级拓扑的 sequence 为空".into());
            }
            for (index, step) in sequence.iter().enumerate() {
                if step.expert.trim().is_empty() {
                    out.push(format!("sequence[{index}].expert 为空"));
                }
                if step.module.trim().is_empty() {
                    out.push(format!("sequence[{index}].module 为空"));
                }
                if !step.alpha.is_finite() || step.alpha <= 0.0 {
                    out.push(format!("sequence[{index}].alpha {} 非有限或 ≤ 0", step.alpha));
                }
                if let Some(policy) = &step.attention_policy {
                    if !super::topology::ATTENTION_POLICIES.contains(&policy.as_str()) {
                        out.push(format!(
                            "sequence[{index}].attention_policy `{policy}` 不在词表 {:?}",
                            super::topology::ATTENTION_POLICIES
                        ));
                    }
                }
            }
        }
        CompositionTopology::Pipeline { stages } => {
            if stages.is_empty() {
                out.push("管线拓扑的 stages 为空".into());
            }
            for (index, stage) in stages.iter().enumerate() {
                if stage.expert.trim().is_empty() {
                    out.push(format!("stages[{index}].expert 为空"));
                }
                if stage.module.trim().is_empty() {
                    out.push(format!("stages[{index}].module 为空"));
                }
            }
        }
    }
    out
}

/// 注意力策略词表（与 loop_attention_state.py 同源）。
pub const ATTENTION_POLICIES: [&str; 4] = ["refresh", "first_kv", "first_output", "first_input"];
