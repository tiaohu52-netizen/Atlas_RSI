//! 干预原语与可消融目标目录。

use serde::{Deserialize, Serialize};

use crate::TargetCatalog;

use super::*;

// ---------------------------------------------------------------------------
// §2 干预原语
// ---------------------------------------------------------------------------

/// 原语的种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrimitiveKind {
    /// 挂上/摘下挂载物。
    Mount,
    /// 只换某类角色的挂载物。
    Swap,
    /// 消融某处。
    Ablate,
    /// 换底座量化位宽。
    Quantize,
    /// 换输入条件的某一段。
    Condition,
    /// 换评测行集。
    Rows,
}

impl PrimitiveKind {
    /// 按名字取种类；认不出来就报错（EXPLORE §3 的负例：未知原语）。
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "mount" => Ok(PrimitiveKind::Mount),
            "swap" => Ok(PrimitiveKind::Swap),
            "ablate" => Ok(PrimitiveKind::Ablate),
            "quantize" => Ok(PrimitiveKind::Quantize),
            "condition" => Ok(PrimitiveKind::Condition),
            "rows" => Ok(PrimitiveKind::Rows),
            other => Err(ExploreError::UnknownPrimitive {
                name: other.to_string(),
            }),
        }
    }

    /// 种类名（与 `from_name` 互逆）。
    pub fn name(&self) -> &'static str {
        match self {
            PrimitiveKind::Mount => "mount",
            PrimitiveKind::Swap => "swap",
            PrimitiveKind::Ablate => "ablate",
            PrimitiveKind::Quantize => "quantize",
            PrimitiveKind::Condition => "condition",
            PrimitiveKind::Rows => "rows",
        }
    }
}

/// 一个干预原语。
///
/// 做成**可组合的结构**（EXPLORE §1.1）：原语之间没有顺序依赖，
/// 一个假设点 ⇒ 一组原语 ⇒ 一次 worker 调用。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "primitive", rename_all = "snake_case")]
pub enum Primitive {
    /// 挂上/摘下某个挂载物。
    Mount {
        /// 挂载物 spec（LoRA step / 4bit 底座 / ngram 表）。
        adapter: String,
    },
    /// 只换某一类角色的挂载物。
    Swap {
        /// 角色名（attention-like / mlp-like …）。
        role: String,
        /// 挂载物 spec。
        adapter: String,
    },
    /// 消融某处（层 / 头 / 模块）。
    Ablate {
        /// 消融目标（如 `heads.L0H0`）。
        target: String,
    },
    /// 换底座量化位宽。
    Quantize {
        /// 位宽（只能是 8/6/4/3/2）。
        bits: u32,
        /// 量化方案（可选，如 `awq` / `gptq`）。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scheme: Option<String>,
    },
    /// 换输入条件的某一段。
    Condition {
        /// 段名（system / body …）。
        segment: String,
        /// 段的新内容（可选）。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<String>,
    },
    /// 换评测行集（口径的一部分，必须记）。
    Rows {
        /// 行集名。
        rowset: String,
        /// 用行集前 N 行（`None` = 由 worker 侧决定）。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        n: Option<u64>,
    },
}

impl Primitive {
    /// 挂载物。
    pub fn mount(adapter: impl Into<String>) -> Self {
        Primitive::Mount {
            adapter: adapter.into(),
        }
    }

    /// 角色替换。
    pub fn swap(role: impl Into<String>, adapter: impl Into<String>) -> Self {
        Primitive::Swap {
            role: role.into(),
            adapter: adapter.into(),
        }
    }

    /// 消融。
    pub fn ablate(target: impl Into<String>) -> Self {
        Primitive::Ablate {
            target: target.into(),
        }
    }

    /// 量化；位宽不在支持集里就**当场报错**。
    pub fn quantize(bits: u32, scheme: Option<String>) -> Result<Self> {
        if !SUPPORTED_BITS.contains(&bits) {
            return Err(ExploreError::UnsupportedBits { bits });
        }
        Ok(Primitive::Quantize { bits, scheme })
    }

    /// 换条件段。
    pub fn condition(segment: impl Into<String>, value: Option<String>) -> Self {
        Primitive::Condition {
            segment: segment.into(),
            value,
        }
    }

    /// 换行集。
    pub fn rows(rowset: impl Into<String>, n: Option<u64>) -> Self {
        Primitive::Rows {
            rowset: rowset.into(),
            n,
        }
    }

    /// 原语种类。
    pub fn kind(&self) -> PrimitiveKind {
        match self {
            Primitive::Mount { .. } => PrimitiveKind::Mount,
            Primitive::Swap { .. } => PrimitiveKind::Swap,
            Primitive::Ablate { .. } => PrimitiveKind::Ablate,
            Primitive::Quantize { .. } => PrimitiveKind::Quantize,
            Primitive::Condition { .. } => PrimitiveKind::Condition,
            Primitive::Rows { .. } => PrimitiveKind::Rows,
        }
    }

    /// 臂标签：这个原语对应的「实验臂」名（如 `q4`、`mount:lora.s2000`）。
    pub fn arm_label(&self) -> String {
        match self {
            Primitive::Mount { adapter } => format!("mount:{adapter}"),
            Primitive::Swap { role, adapter } => format!("swap:{role}:{adapter}"),
            Primitive::Ablate { target } => format!("ablate:{target}"),
            Primitive::Quantize { bits, scheme } => match scheme {
                Some(scheme) => format!("q{bits}:{scheme}"),
                None => format!("q{bits}"),
            },
            Primitive::Condition { segment, .. } => format!("cond:{segment}"),
            Primitive::Rows { rowset, .. } => format!("rows:{rowset}"),
        }
    }

    /// 校验原语参数（位宽、消融目标是否真的存在……）。
    ///
    /// 消融目标要对着**目录**查：消融一个不存在的头，
    /// 在 worker 侧的表现是「跑完了但行为没变」——那会伪装成一个阴性结果。
    pub fn validate(&self, catalog: &TargetCatalog) -> Result<()> {
        match self {
            Primitive::Mount { adapter } => {
                if adapter.trim().is_empty() {
                    return Err(ExploreError::InvalidPrimitive {
                        reason: "mount 的 adapter 不能为空（不挂请直接不给这个原语）".to_string(),
                    });
                }
            }
            Primitive::Swap { role, adapter } => {
                if role.trim().is_empty() || adapter.trim().is_empty() {
                    return Err(ExploreError::InvalidPrimitive {
                        reason: "swap 的 role 与 adapter 都不能为空".to_string(),
                    });
                }
            }
            Primitive::Ablate { target } => {
                let parsed = AblateTarget::parse(target)?;
                catalog.ensure_exists(&parsed)?;
            }
            Primitive::Quantize { bits, .. } => {
                if !SUPPORTED_BITS.contains(bits) {
                    return Err(ExploreError::UnsupportedBits { bits: *bits });
                }
            }
            Primitive::Condition { segment, .. } => {
                if segment.trim().is_empty() {
                    return Err(ExploreError::InvalidPrimitive {
                        reason: "condition 的 segment 不能为空".to_string(),
                    });
                }
            }
            Primitive::Rows { rowset, .. } => {
                if rowset.trim().is_empty() {
                    return Err(ExploreError::InvalidPrimitive {
                        reason: "rows 的 rowset 不能为空".to_string(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// 一组原语（= 一次 worker 调用的全部干预）。
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PrimitiveSet(pub Vec<Primitive>);

impl PrimitiveSet {
    /// 建一组。
    pub fn new(items: Vec<Primitive>) -> Self {
        Self(items)
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// 元素个数。
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// 逐个校验。
    pub fn validate(&self, catalog: &TargetCatalog) -> Result<()> {
        for primitive in &self.0 {
            primitive.validate(catalog)?;
        }
        Ok(())
    }

    /// 臂标签列表。
    pub fn arm_labels(&self) -> Vec<String> {
        self.0.iter().map(|p| p.arm_label()).collect()
    }

    /// 把原语折进请求（**顶层字段 + `primitives` 都要填**）。
    ///
    /// 顶层 `adapter` / `rowset` 只是**便捷字段**（给 worker 快速分派用）；
    /// **完整干预语义在 `primitives`** —— 一次实验挂多个挂载物是合法的
    /// （探索里"同时挂 ngram + lora"就是这种），所以顶层放**第一个**挂载物。
    ///
    /// 什么时候才算真矛盾：调用方**显式给了**顶层 adapter，而原语里**只有一个**
    /// 挂载物且与之不同 ⇒ 两份真相，必须报错而不是让 worker 自己猜。
    pub fn fold_into(&self, request: &InterventionRequest) -> Result<InterventionRequest> {
        let mut next = request.clone();
        let mount_count = self
            .0
            .iter()
            .filter(|primitive| matches!(primitive, Primitive::Mount { .. }))
            .count();
        for primitive in &self.0 {
            match primitive {
                Primitive::Mount { adapter } => {
                    if mount_count == 1 {
                        if let Some(existing) = &next.adapter {
                            if existing != adapter {
                                return Err(ExploreError::ConflictingPrimitives {
                                    reason: format!(
                                        "顶层 adapter 是 {existing}，但原语要挂 {adapter}"
                                    ),
                                });
                            }
                        }
                    }
                    if next.adapter.is_none() {
                        next.adapter = Some(adapter.clone());
                    }
                }
                Primitive::Rows { rowset, .. } => {
                    if let Some(existing) = &next.rowset {
                        if existing != rowset {
                            return Err(ExploreError::ConflictingPrimitives {
                                reason: format!("顶层 rowset 是 {existing}，但原语要用 {rowset}"),
                            });
                        }
                    }
                    next.rowset = Some(rowset.clone());
                }
                _ => {}
            }
        }
        // 原语必须真的进请求：只改顶层字段的话，worker 收到的是「没有干预」的请求。
        next.primitives = self.0.clone();
        Ok(next)
    }
}

/// 消融目标的类别。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AblateTargetKind {
    /// 层。
    Layer,
    /// 头。
    Head,
    /// 模块。
    Module,
}

/// 消融目标的写法。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "form", rename_all = "snake_case")]
pub enum TargetSelector {
    /// 精确 id。
    Exact {
        /// 目标 id。
        id: String,
    },
    /// 区间（`start` 与 `end` 前缀必须相同，如 `L0`..`L15`）。
    Range {
        /// 区间起点。
        start: String,
        /// 区间终点。
        end: String,
    },
}

/// 消融目标：类别 + 选择器。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AblateTarget {
    /// 目标类别。
    pub kind: AblateTargetKind,
    /// 选择器。
    pub selector: TargetSelector,
}

impl AblateTarget {
    /// 解析目标写法。
    ///
    /// 支持三类写法：
    /// * `head.<id>` / `layer.<id>` / `module.<id>`：精确 id；
    /// * `heads.<start>_<end>` / `attn_layers.L0_L15`：区间。
    ///
    /// 为什么自己解析而不是交给 worker：worker 侧对「不存在的头」多半是
    /// 静默跳过（它只是没找到可置零的东西），那在探索里等于**阴性结果**，
    /// 比报错危险得多。
    pub fn parse(spec: &str) -> Result<Self> {
        let (kind_token, selector) =
            spec.split_once('.')
                .ok_or_else(|| ExploreError::UnknownAblateTarget {
                    spec: spec.to_string(),
                })?;
        let kind = match kind_token {
            "layer" | "layers" | "attn_layers" | "mlp_layers" => AblateTargetKind::Layer,
            "head" | "heads" | "attn_heads" => AblateTargetKind::Head,
            "module" | "modules" => AblateTargetKind::Module,
            _ => {
                return Err(ExploreError::UnknownAblateTarget {
                    spec: spec.to_string(),
                })
            }
        };
        // 区间用**最后一个**下划线切：头 id 形如 L0H3，本身不含下划线，
        // 但模块 id 可能含（mlp_0），所以从右边切更安全。
        if let Some((start, end)) = selector.rsplit_once('_') {
            if start.is_empty() || end.is_empty() {
                return Err(ExploreError::InvalidAblateRange {
                    start: start.to_string(),
                    end: end.to_string(),
                });
            }
            Ok(Self {
                kind,
                selector: TargetSelector::Range {
                    start: start.to_string(),
                    end: end.to_string(),
                },
            })
        } else {
            Ok(Self {
                kind,
                selector: TargetSelector::Exact {
                    id: selector.to_string(),
                },
            })
        }
    }

    /// 目标类别的中文名（报错信息用）。
    pub fn kind_label(&self) -> &'static str {
        match self.kind {
            AblateTargetKind::Layer => "层",
            AblateTargetKind::Head => "头",
            AblateTargetKind::Module => "模块",
        }
    }
}
