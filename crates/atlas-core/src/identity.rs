//! 值身份：所有产物共用的八元组。
//!
//! 放在 `atlas-core` 而不是某个层的 crate 里，是因为 `atlas.computation/2` 的端口身份、
//! `atlas.comparison/1` 的两侧身份与 `atlas.response_contrast/1` 的派生读数必须是
//! **同一个类型**：比较规则只写一遍，每种产物不必各抄一份字段。

use std::collections::BTreeMap;

use crate::{Scope, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

fn default_scope() -> Scope {
    Scope::NotApplicable
}

/// 值的身份八元组；`quantity` 可在端口上留空，由终端输出命名。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ValueIdentity {
    /// 量名；端口上可为空（由输出登记），输出身份上必须非空。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantity: Option<String>,
    /// 通路；空 = 模型级 / 与通路无关。
    #[serde(default)]
    pub pathway: String,
    /// 作用域。
    #[serde(default = "default_scope")]
    pub scope: Scope,
    /// 单位。
    pub unit: Unit,
    /// 估计器 / 口径名；必须能指向可复跑的实现。
    ///
    /// 设计 §2.3 的身份规则：这个字段可以写成**定义摘要**（`sha256:…`，由 IR 定义规范化算出），
    /// 也可以只是一个名字。前者身份强度 `defined`，可以按摘要判定可比；后者是 `name_only`，
    /// 同名比较最多 `undetermined`——「同名不同义」不能当成可比。
    /// [`ValueIdentity::estimator_identity`] 负责把这两种写法分开。
    pub estimator: String,
    /// 模型对象 id（M）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// 语料对象 id（D）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus: Option<String>,
    /// 条件对象 id（C）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    /// 变量对象 id（A）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variable: Option<String>,
    /// 任务对象 id（T）；未知时不参与拒绝。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    /// 坐标帧 id；未知时不参与拒绝。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
}

impl ValueIdentity {
    /// 只声明单位的最小身份：估计器 `unknown`，其余留空。
    ///
    /// 仅用于端口占位、测试与 /1 迁移；新产物应显式声明估计器与作用域。
    pub fn bare(unit: Unit) -> Self {
        Self {
            quantity: None,
            pathway: String::new(),
            scope: default_scope(),
            unit,
            estimator: "unknown".to_string(),
            model: None,
            corpus: None,
            condition: None,
            variable: None,
            task: None,
            frame: None,
        }
    }

    /// 按引用名读出引用值；`None` 表示这个名字不是引用维度或该侧没声明。
    ///
    /// 引用维度存的是**包内 id**，跨产物时不保证指向同一个对象；
    /// `atlas.comparison/1` 用见证先把它们解析成全局定位符再判定。
    pub fn reference(&self, name: &str) -> Option<&String> {
        match name {
            "model" => self.model.as_ref(),
            "corpus" => self.corpus.as_ref(),
            "condition" => self.condition.as_ref(),
            "variable" => self.variable.as_ref(),
            "task" => self.task.as_ref(),
            "frame" => self.frame.as_ref(),
            _ => None,
        }
    }

    /// 按引用名写入引用值；只对已声明的引用生效。
    pub fn set_reference(&mut self, name: &str, locator: &str) -> bool {
        let slot = match name {
            "model" => &mut self.model,
            "corpus" => &mut self.corpus,
            "condition" => &mut self.condition,
            "variable" => &mut self.variable,
            "task" => &mut self.task,
            "frame" => &mut self.frame,
            _ => return false,
        };
        if slot.is_none() {
            return false;
        }
        *slot = Some(locator.to_string());
        true
    }

    /// 引用维度名字；顺序固定，用于稳定的诊断输出。
    pub const REFERENCES: [&'static str; 6] =
        ["model", "corpus", "condition", "variable", "task", "frame"];

    /// 校验必填项；`at` 是产物里的位置。
    pub fn violations(&self, at: &str) -> Vec<String> {
        let mut out = Vec::new();
        if self.unit.as_str().trim().is_empty() {
            out.push(format!("{at}.unit 是空字符串；单位是类型，必须声明"));
        }
        if self.estimator.trim().is_empty() {
            out.push(format!(
                "{at}.estimator 是空字符串；估计器必须能指向可复跑的实现"
            ));
        }
        if let Some(quantity) = &self.quantity {
            if quantity.trim().is_empty() {
                out.push(format!("{at}.quantity 是空字符串；要么给量名，要么省略"));
            }
        }
        out
    }

    /// 四条边条件：单位严格相等；scope / condition / estimator 必须可解释地一致。
    ///
    /// 返回空 = 这条边可建。`estimator` 不同不可相减聚合；`scope` 不同不可直接比较；
    /// `condition` 不同必须先显式条件化。task / frame 只有**双方都声明且不同**时才拒绝；
    /// 未知不冒充相等，也不把「不知道」误判成「不同」。拒绝是正确输出。
    ///
    /// `quantity` 不在这里判：同一读数在不同坐标系/槽位可以有不同量名，
    /// 可比性由关系声明的 domain 与显式 transport 负责。
    /// 估计器身份（设计 §2.3）：写成摘要就是 `defined`，否则 `name_only`。
    ///
    /// 不改结构体字段是为了不牵动所有构造点；升级路径是把 `estimator` 从名字
    /// 换成 `sha256:…`（由 IR 定义规范化算出），身份强度随之改变。
    pub fn estimator_identity(&self) -> crate::definition::DefinitionIdentity {
        crate::definition::DefinitionIdentity::parse(&self.estimator)
    }

    /// 估计器这一维的入场判定。
    ///
    /// 与 [`ValueIdentity::comparable_with`] 的分工：那里给「哪些分维不一致」，
    /// 这里给估计器这一维的**证据强度**结论（可比 / 靠声明比上 / 不可比 / 事实不足）。
    pub fn estimator_admission(
        &self,
        other: &Self,
        declared: &[crate::definition::DeclaredEquivalence],
    ) -> crate::definition::Admission {
        crate::definition::estimator_admission(
            &self.estimator_identity(),
            &other.estimator_identity(),
            declared,
        )
    }

    /// 逐维比对两条取值身份：unit / scope / condition / estimator 严格不等即记入，task / frame 只在双方都声明且不同时记入；返回不一致的分维名，空 = 各维一致。
    pub fn comparable_with(&self, other: &Self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.unit != other.unit {
            out.push("unit");
        }
        if self.scope != other.scope {
            out.push("scope");
        }
        if self.condition != other.condition {
            out.push("condition");
        }
        if self.estimator != other.estimator {
            out.push("estimator");
        }
        if self.task.is_some() && other.task.is_some() && self.task != other.task {
            out.push("task");
        }
        if self.frame.is_some() && other.frame.is_some() && self.frame != other.frame {
            out.push("frame");
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 参照与不确定性
// ---------------------------------------------------------------------------

/// 匹配零假设带里的一臂。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NullBandEntry {
    /// 均值。
    pub mean: f64,
    /// 标准差。
    pub sd: f64,
    /// 样本数。
    pub n: u64,
    /// 这一臂的来源 / 冻结口径。
    #[serde(default)]
    pub source: String,
}

/// 一条 L3 裁定的参照。缺失参照不是「默认 0」，而是 `undetermined`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Reference {
    /// 训练前基线。
    Baseline {
        /// 参照值。
        value: f64,
        /// 单位；必须等于被裁定的值。
        unit: Unit,
        /// 来源 / 冻结口径。
        source: String,
    },
    /// 同口径实测参照。
    Measured {
        /// 参照值。
        value: f64,
        /// 单位。
        unit: Unit,
        /// 来源 / 可复跑命令。
        source: String,
    },
    /// 理想参照（零训练构造、冻结在 t=0）。
    Ideal {
        /// 参照值。
        value: f64,
        /// 单位。
        unit: Unit,
        /// 构造口径。
        source: String,
    },
    /// 匹配零假设带：按臂给 mean / sd / n。
    NullBand {
        /// 臂名 → 带。
        arms: BTreeMap<String, NullBandEntry>,
        /// 单位。
        unit: Unit,
        /// 冻结口径 / 多 seed 来源。
        source: String,
    },
    /// 外部参照：Atlas 不认识其结构，但不丢。
    External {
        /// 来源 / 定位符。
        source: String,
        /// 自由补充。
        #[serde(default)]
        meta: Map<String, Value>,
    },
}

impl Reference {
    /// 参照声明的单位。
    pub fn unit(&self) -> Option<&Unit> {
        match self {
            Self::Baseline { unit, .. }
            | Self::Measured { unit, .. }
            | Self::Ideal { unit, .. }
            | Self::NullBand { unit, .. } => Some(unit),
            Self::External { .. } => None,
        }
    }

    /// 参照来源是否非空。
    pub fn has_source(&self) -> bool {
        match self {
            Self::Baseline { source, .. }
            | Self::Measured { source, .. }
            | Self::Ideal { source, .. }
            | Self::NullBand { source, .. }
            | Self::External { source, .. } => !source.trim().is_empty(),
        }
    }

    /// 校验参照自身与单位一致性。
    pub fn violations(&self, expected: &Unit, at: &str) -> Vec<String> {
        let mut out = Vec::new();
        if !self.has_source() {
            out.push(format!("{at}.source 是空字符串；参照必须能指回真实来源"));
        }
        if self.unit().is_some_and(|unit| unit != expected) {
            out.push(format!(
                "{at}.unit `{}` 与被裁定值单位 `{}` 不一致；参照与被裁定值必须同单位",
                self.unit().map(Unit::as_str).unwrap_or(""),
                expected.as_str()
            ));
        }
        if let Self::NullBand { arms, .. } = self {
            if arms.is_empty() {
                out.push(format!("{at}.arms 为空；null band 至少给一个臂"));
            }
            for (name, entry) in arms {
                if !entry.mean.is_finite() || !entry.sd.is_finite() {
                    out.push(format!("{at}.arms.{name} 含 NaN / Inf；带必须是有限数"));
                }
                if entry.sd < 0.0 {
                    out.push(format!("{at}.arms.{name}.sd 为负；标准差必须 ≥ 0"));
                }
                if entry.n == 0 {
                    out.push(format!("{at}.arms.{name}.n 为 0；带至少要有 1 个样本"));
                }
            }
        }
        out
    }
}

/// 不确定性的估计口径。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Uncertainty {
    /// 标准差。
    Sd {
        /// 标准差。
        value: f64,
        /// 单位；必须等于值单位。
        unit: Unit,
        /// 样本数。
        n: u64,
        /// 估计方法。
        method: String,
    },
    /// 区间。
    Interval {
        /// 下界。
        low: f64,
        /// 上界。
        high: f64,
        /// 单位。
        unit: Unit,
        /// 置信水平（0–1）。
        level: f64,
        /// 估计方法。
        method: String,
    },
    /// 分位点。
    Quantiles {
        /// 分位名（如 `p05`）→ 值。
        values: BTreeMap<String, f64>,
        /// 单位。
        unit: Unit,
        /// 估计方法。
        method: String,
    },
    /// 外部不确定性：结构不归 Atlas 解释，但不丢。
    External {
        /// 来源 / 定位符。
        source: String,
        /// 自由补充。
        #[serde(default)]
        meta: Map<String, Value>,
    },
}

impl Uncertainty {
    /// 不确定性声明的单位。
    pub fn unit(&self) -> Option<&Unit> {
        match self {
            Self::Sd { unit, .. } | Self::Interval { unit, .. } | Self::Quantiles { unit, .. } => {
                Some(unit)
            }
            Self::External { .. } => None,
        }
    }

    /// 校验数值有限性、界序、水平与单位。
    pub fn violations(&self, expected: &Unit, at: &str) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(unit) = self.unit() {
            if unit != expected {
                out.push(format!(
                    "{at}.unit `{}` 与值单位 `{}` 不一致；不确定性必须与值同单位",
                    unit.as_str(),
                    expected.as_str()
                ));
            }
        }
        match self {
            Self::Sd { value, n, .. } => {
                if !value.is_finite() || *value < 0.0 {
                    out.push(format!("{at}.value 必须是有限非负数"));
                }
                if *n == 0 {
                    out.push(format!("{at}.n 为 0；标准差至少要有 1 个样本"));
                }
            }
            Self::Interval {
                low, high, level, ..
            } => {
                if !low.is_finite() || !high.is_finite() || low > high {
                    out.push(format!("{at} 的区间无效：要求有限且 low ≤ high"));
                }
                if !(0.0..=1.0).contains(level) {
                    out.push(format!("{at}.level 必须在 [0, 1] 内"));
                }
            }
            Self::Quantiles { values, .. } => {
                if values.is_empty() {
                    out.push(format!("{at}.values 为空；分位至少给一个点"));
                }
                if values.values().any(|value| !value.is_finite()) {
                    out.push(format!("{at}.values 含 NaN / Inf"));
                }
            }
            Self::External { source, .. } => {
                if source.trim().is_empty() {
                    out.push(format!("{at}.source 是空字符串"));
                }
            }
        }
        out
    }
}

