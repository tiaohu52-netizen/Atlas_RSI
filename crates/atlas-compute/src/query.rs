//! `atlas.query/1` 与 `atlas.query_result/1`：部分绑定 → 解集。
//!
//! 查询不要求模型 / 语料 / 变量同时存在：`computation` 实际引用谁，谁才需要
//! 绑定；每个 input 默认按声明绑定，查询可把它改为 `domain`（有限候选）或
//! `free`（完全未知）。求解在 [`crate::solve`]；这里只定义 wire 形状与
//! 跨字段规则，两份契约同样由 `schemars` 从类型生成。
//!
//! 三条纪律与算术层一致：
//! 1. **词表开放**：`op`、绑定 `kind`、候选 `meta` 都是开放字符串或开放补充，
//!    目标算子只允许 `eq` / `in_interval`，未知算子记违规而不是猜一个含义。
//! 2. **单位是类型**：target 的单位必须与计算包里该输出的声明单位完全相等。
//! 3. **缺就写缺**：解类别只有 point / set / interval / region / empty / unknown；
//!    未知类别保留原字符串（`Other`），不静默折叠成 point。`interval` 是有界连续
//!    解，`region` 是收不住的无界区域，两者都不冒充有限点集。

use std::collections::{BTreeMap, BTreeSet};

use atlas_core::{open_enum, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

mod result;

use crate::contract::{Computation, ComputationInput, ComputationOutput};
use crate::{SCHEMA_QUERY, SCHEMA_QUERY_RESULT};

open_enum! {
    /// 一次查询的整体状态。
    ///
    /// 未知状态保留为 `Other`：下游消费方必须知道「不认识」，不能把它当成
    /// `missing` 或 `ok`。
    pub enum QueryStatus {
        /// 所有输出都是唯一解，且没有截断 / 未观测。
        Ok => "ok",
        /// 一部分输出有解，另一部分无解或不可判定。
        Partial => "partial",
        /// 没有可判定输出，原因是 Atlas 缺外部能力。
        NeedsBackend => "needs_backend",
        /// 没有可判定输出，原因未知或不具体。
        Unknown => "unknown",
        /// 所有输出都没有候选满足 target。
        Empty => "empty",
        /// 求值失败，结果不可用。
        Error => "error",
    }
}

open_enum! {
    /// 单个输出的解类别。
    pub enum SolutionKind {
        /// 唯一值。
        Point => "point",
        /// 有限多个不同值。
        Set => "set",
        /// 有界连续解：两端有限，但不是单点。
        Interval => "interval",
        /// 受 free 输入影响的区域，不能压缩成有界区间或有限点集。
        Region => "region",
        /// 没有候选满足 target。
        Empty => "empty",
        /// 该输出在候选上不可测 / 不可判定。
        Unknown => "unknown",
    }
}

// ---------------------------------------------------------------------------
// 绑定
// ---------------------------------------------------------------------------

/// 一个绑定候选。
///
/// 线上形状二选一：
/// - 引用：`{uri, format?}`，用于语料 / 模型文件；
/// - 内联：`{value, unit}`，用于数值。
///
/// 形状不是由 serde 的 untagged 分支猜出来的：同时给 `uri` 与 `value` 会
/// 被 [`Query::violations`] 拒绝，而不是静默丢掉其中一个。`meta` 开放。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BindingCandidate {
    /// 候选文件 / 产物定位符；与 `value` 互斥。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    /// 引用候选的格式（`text_utf8` / `jsonl` / `safetensors` / 任意）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// 内联数值（标量或同构数字数组）；与 `uri` 互斥，且必须带 `unit`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// 内联数值的单位；引用候选不得携带。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 对一个 input 的绑定方式。
///
/// 省略绑定 = 按 input 声明本身绑定（bound）。`domain` 是有限候选枚举；
/// `interval` 是连续区间，求解器在区间上双向收缩；`free` 是完全未知，
/// 要么保持无界，要么被 targets 反演收窄。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QueryBinding {
    /// 有限候选：求解器枚举这些候选。
    Domain {
        /// 被绑定的 input id。
        input: String,
        /// 候选列表；不得为空。
        candidates: Vec<BindingCandidate>,
    },
    /// 连续闭区间：只作用于内联标量数值输入，求解器不枚举。
    Interval {
        /// 被绑定的 input id。
        input: String,
        /// 下界；必须有限且 ≤ high。
        low: f64,
        /// 上界；必须有限且 ≥ low。
        high: f64,
    },
    /// 完全未知：保留声明值作为代表赋值，但输出记为 region。
    Free {
        /// 被绑定的 input id。
        input: String,
    },
}

impl QueryBinding {
    /// 该绑定作用的 input id。
    pub fn input(&self) -> &str {
        match self {
            Self::Domain { input, .. } | Self::Interval { input, .. } | Self::Free { input } => {
                input
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 目标与限制
// ---------------------------------------------------------------------------

/// 对某条输出施加的约束。
///
/// 只约束标量数值：数组在运行时记该候选不可测，不在校验层猜它的含义。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueryTarget {
    /// 被约束的输出 id；必须存在于 computation.outputs。
    pub output: String,
    /// 目标算子；只允许 `eq` / `in_interval`（开放词表，但 Atlas 目前只认这两个）。
    pub op: String,
    /// `eq` 的目标值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// `in_interval` 的下界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low: Option<f64>,
    /// `in_interval` 的上界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high: Option<f64>,
    /// `eq` 的容差；必须 ≥ 0。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// 目标单位；必须与输出声明单位完全相等。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 求解预算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueryLimits {
    /// 最多评估多少个赋值；必须 ≥ 1。超出按行主序确定性截断。
    pub max_assignments: usize,
}

/// `atlas.query/1`：对一盘算术做部分绑定后的查询。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Query {
    /// schema 标识（必须是 `atlas.query/1`）。
    pub schema: String,
    /// 查询 id；结果会回显它。
    pub id: String,
    /// 完整的 `atlas.computation/2`；内嵌 `/1` 时自动迁移。
    #[serde(deserialize_with = "deserialize_computation")]
    pub computation: Computation,
    /// 绑定覆盖；空 = 全部按声明绑定。
    #[serde(default)]
    pub bindings: Vec<QueryBinding>,
    /// 目标约束；空 = 枚举现状，不是错误。
    #[serde(default)]
    pub targets: Vec<QueryTarget>,
    /// 求解预算；必填。
    pub limits: QueryLimits,
    /// 查询作者溯源（开放）。
    #[serde(default)]
    pub provenance: Map<String, Value>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 内嵌计算包的反序列化：接受 `/1` 与 `/2`，`/1` 走迁移。
///
/// 查询契约本身是 `/1`，但计算包已经是 `/2`；旧查询文件里的内嵌
/// `atlas.computation/1` 不能在反序列化层被拒绝，否则每个消费方都要重复
/// 迁移逻辑。迁移只读 JSON，不虚构测量。
fn deserialize_computation<'de, D>(deserializer: D) -> Result<Computation, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    crate::migrate::load_computation(&value).map_err(serde::de::Error::custom)
}

impl Query {
    /// 校验查询是否自洽；返回全部违规（空 = 通过）。
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_QUERY {
            out.push(format!(
                "schema 必须是 `{SCHEMA_QUERY}`，收到 `{}`；请写对版本或升级 Atlas",
                self.schema
            ));
        }
        check_id("id", &self.id, &mut out);
        out.extend(self.computation.violations());

        let inputs: BTreeMap<&str, &ComputationInput> = self
            .computation
            .inputs
            .iter()
            .map(|input| (input.id.as_str(), input))
            .collect();
        let mut bound = BTreeSet::new();
        for (index, binding) in self.bindings.iter().enumerate() {
            let at = format!("bindings[{index}]");
            let input = binding.input();
            if input.trim().is_empty() {
                out.push(format!("{at}.input 为空；绑定必须指向一个 input id"));
            } else if !inputs.contains_key(input) {
                out.push(format!(
                    "{at}.input `{input}` 不存在；绑定必须 ground 到 computation.inputs"
                ));
            }
            if !bound.insert(input.to_string()) {
                out.push(format!(
                    "{at}.input `{input}` 被重复绑定；同一 input 只能有一种绑定方式"
                ));
            }
            match binding {
                QueryBinding::Interval { low, high, .. } => {
                    check_interval_binding(&at, *low, *high, inputs.get(input).copied(), &mut out);
                }
                QueryBinding::Domain { candidates, .. } => {
                    if candidates.is_empty() {
                        out.push(format!(
                            "{at}.candidates 为空；domain 绑定至少要给一个候选，否则查询无解"
                        ));
                    }
                    for (candidate_index, candidate) in candidates.iter().enumerate() {
                        check_candidate(
                            &format!("{at}.candidates[{candidate_index}]"),
                            candidate,
                            &mut out,
                        );
                    }
                }
                QueryBinding::Free { .. } => {}
            }
        }

        let has_domain = self
            .bindings
            .iter()
            .any(|binding| matches!(binding, QueryBinding::Domain { .. }));
        let has_interval = self
            .bindings
            .iter()
            .any(|binding| matches!(binding, QueryBinding::Interval { .. }));
        if has_domain && has_interval {
            out.push(
                "同一查询里 domain 与 interval 绑定不能混用；离散候选与连续区间是两种求解方式，\
                 请分两次查询"
                    .to_string(),
            );
        }

        if self.limits.max_assignments < 1 {
            out.push(format!(
                "limits.max_assignments={}；必须 ≥ 1（至少评估一个赋值）",
                self.limits.max_assignments
            ));
        }

        let outputs: BTreeMap<&str, &ComputationOutput> = self
            .computation
            .outputs
            .iter()
            .map(|output| (output.id.as_str(), output))
            .collect();
        for (index, target) in self.targets.iter().enumerate() {
            let at = format!("targets[{index}]");
            if target.output.trim().is_empty() {
                out.push(format!("{at}.output 为空；目标必须指向一条输出"));
            } else if !outputs.contains_key(target.output.as_str()) {
                out.push(format!(
                    "{at}.output `{}` 不存在；目标只能约束 computation.outputs",
                    target.output
                ));
            }
            match &target.unit {
                None => out.push(format!(
                    "{at}.unit 缺失；target 必须声明单位，且与输出声明完全相等"
                )),
                Some(unit) => {
                    if let Some(declared) = outputs.get(target.output.as_str()) {
                        let effective = self
                            .computation
                            .output_identity(declared)
                            .map(|identity| identity.unit);
                        if let Some(effective) = effective {
                            if unit != &effective {
                                out.push(format!(
                                    "{at}.unit `{}` 与输出 `{}` 的声明单位 `{}` 不一致；请使用相同单位",
                                    unit.as_str(),
                                    target.output,
                                    effective.as_str()
                                ));
                            }
                        }
                    }
                }
            }
            check_target(&at, target, &mut out);
            for key in target.meta.keys() {
                if key.trim().is_empty() {
                    out.push(format!("{at}.meta 含空键名；请给出真实键"));
                }
            }
        }

        for (field, map) in [("provenance", &self.provenance), ("meta", &self.meta)] {
            for key in map.keys() {
                if key.trim().is_empty() {
                    out.push(format!("{field} 含空键名；请给出真实键"));
                }
            }
        }
        out
    }
}

/// interval 绑定必须落在内联标量数值输入上：语料文件没有连续端点。
fn check_interval_binding(
    at: &str,
    low: f64,
    high: f64,
    input: Option<&ComputationInput>,
    out: &mut Vec<String>,
) {
    if !low.is_finite() || !high.is_finite() {
        out.push(format!(
            "{at}.low/high 含非有限数；区间端点必须是有限数（完全未知请用 free）"
        ));
    } else if low > high {
        out.push(format!("{at}.low={low} 大于 high={high}；请让下界 ≤ 上界"));
    }
    let Some(input) = input else {
        return;
    };
    if input.uri.is_some() {
        out.push(format!(
            "{at} 绑定了引用输入 `{}`；interval 只能作用于内联数值，语料 / 模型文件没有连续端点",
            input.id
        ));
    }
    match &input.value {
        Some(Value::Number(_)) => {}
        Some(_) => out.push(format!(
            "{at} 绑定的输入 `{}` 不是标量数值；interval 不支持数组",
            input.id
        )),
        None => out.push(format!(
            "{at} 绑定的输入 `{}` 没有内联数值；interval 需要可计算的标量",
            input.id
        )),
    }
    if input.unit.is_none() {
        out.push(format!(
            "{at} 绑定的输入 `{}` 没有声明单位；区间端点无法与输出单位对齐",
            input.id
        ));
    }
}

fn check_candidate(at: &str, candidate: &BindingCandidate, out: &mut Vec<String>) {
    match (&candidate.uri, &candidate.value) {
        (Some(uri), None) => {
            if uri.trim().is_empty() {
                out.push(format!("{at}.uri 是空字符串；删掉该候选或给出真实定位符"));
            }
            if candidate.unit.is_some() {
                out.push(format!("{at} 是 uri 候选却带了 unit；引用候选不得携带单位"));
            }
            if candidate
                .format
                .as_deref()
                .map(str::trim)
                .map(str::is_empty)
                .unwrap_or(false)
            {
                out.push(format!("{at}.format 是空字符串；删掉该字段或给出真实格式"));
            }
        }
        (None, Some(value)) => {
            if candidate.unit.is_none() {
                out.push(format!(
                    "{at} 有内联 value 但没有 unit；数值候选必须说明单位"
                ));
            }
            if !is_numeric_value(value) {
                out.push(format!(
                    "{at}.value 含非数值；内联候选只接受数字或同构数字数组"
                ));
            }
        }
        (Some(_), Some(_)) => out.push(format!(
            "{at} 同时给了 uri 与 value；候选必须二选一（引用或内联）"
        )),
        (None, None) => out.push(format!(
            "{at} 既没有 uri 也没有 value；候选必须 ground 到文件或内联数值"
        )),
    }
    for key in candidate.meta.keys() {
        if key.trim().is_empty() {
            out.push(format!("{at}.meta 含空键名；请给出真实键"));
        }
    }
}

fn check_target(at: &str, target: &QueryTarget, out: &mut Vec<String>) {
    match target.op.as_str() {
        "eq" => {
            match target.value {
                None => out.push(format!("{at}.value 缺失；eq 目标必须给出目标值")),
                Some(value) if !value.is_finite() => {
                    out.push(format!("{at}.value={value}；eq 目标值必须是有限数"))
                }
                Some(_) => {}
            }
            match target.tolerance {
                None => out.push(format!("{at}.tolerance 缺失；eq 目标必须给出 ≥ 0 的容差")),
                Some(tolerance) if !tolerance.is_finite() || tolerance < 0.0 => out.push(format!(
                    "{at}.tolerance={tolerance}；eq 容差必须是 ≥ 0 的有限数"
                )),
                Some(_) => {}
            }
            if target.low.is_some() || target.high.is_some() {
                out.push(format!(
                    "{at} 是 eq 目标却带了 low/high；区间字段只属于 in_interval"
                ));
            }
        }
        "in_interval" => {
            if target.value.is_some() {
                out.push(format!(
                    "{at} 是 in_interval 目标却带了 value；请改用 low/high"
                ));
            }
            if target.tolerance.is_some() {
                out.push(format!(
                    "{at} 是 in_interval 目标却带了 tolerance；区间本身已给出误差界"
                ));
            }
            match (target.low, target.high) {
                (None, _) => out.push(format!("{at}.low 缺失；in_interval 必须给出下界")),
                (_, None) => out.push(format!("{at}.high 缺失；in_interval 必须给出上界")),
                (Some(low), Some(high)) => {
                    if !low.is_finite() || !high.is_finite() {
                        out.push(format!("{at}.low/high 含非有限数；区间端点必须是有限数"));
                    } else if low > high {
                        out.push(format!("{at}.low={low} 大于 high={high}；请让下界 ≤ 上界"));
                    }
                }
            }
        }
        other => out.push(format!(
            "{at}.op `{other}` 不支持；当前只允许 `eq` / `in_interval`"
        )),
    }
}

// ---------------------------------------------------------------------------
// 结果
// ---------------------------------------------------------------------------

impl QueryTarget {
    /// 这条约束**要求**的输出取值区间 `[low, high]`（闭）。
    ///
    /// 为什么这条要有一份实现：`eq` 与 `in_interval` 此前在求解器里各写一遍，
    /// 两处都用 `unwrap_or_default()` / `unwrap_or(±∞)` 兜缺字段 ——
    /// 「没给目标值」于是被解成「目标是 0.0」，「没给上下界」被解成「不设限」，
    /// 而契约侧 `check_target` 明确要求 `eq` 必给 value+tolerance、`in_interval` 必给
    /// low+high 有限端点。校验与求解两套默认值，就是「绕过校验的调用会拿到假解」的入口；
    /// 未实现的约束种类原先在区间求解里被 `continue` **静默丢掉**（等于放弃这条约束
    /// 却仍报告满足）。这里一律如实报错，不补默认值。
    pub(crate) fn bounds(&self) -> Result<[f64; 2], String> {
        match self.op.as_str() {
            "eq" => {
                let value = self
                    .value
                    .ok_or_else(|| format!("目标 `{}` 是 `eq` 但没声明 value；不补 0.0", self.output))?;
                let tolerance = self.tolerance.ok_or_else(|| {
                    format!("目标 `{}` 是 `eq` 但没声明 tolerance；不补 0（容差是口径）", self.output)
                })?;
                if !value.is_finite() {
                    return Err(format!("目标 `{}` 的 value={value} 不是有限数", self.output));
                }
                if !tolerance.is_finite() || tolerance < 0.0 {
                    return Err(format!(
                        "目标 `{}` 的 tolerance={tolerance} 不是 ≥ 0 的有限数",
                        self.output
                    ));
                }
                Ok([value - tolerance, value + tolerance])
            }
            "in_interval" => {
                let low = self
                    .low
                    .ok_or_else(|| format!("目标 `{}` 是 `in_interval` 但没声明 low；不补 -∞", self.output))?;
                let high = self.high.ok_or_else(|| {
                    format!("目标 `{}` 是 `in_interval` 但没声明 high；不补 +∞", self.output)
                })?;
                if !low.is_finite() || !high.is_finite() {
                    return Err(format!(
                        "目标 `{}` 的端点 low={low} / high={high} 含非有限数",
                        self.output
                    ));
                }
                if low > high {
                    return Err(format!(
                        "目标 `{}` 的 low={low} 大于 high={high}",
                        self.output
                    ));
                }
                Ok([low, high])
            }
            other => Err(format!(
                "目标 op `{other}` 没有实现；静默跳过等于放弃这条约束，求解结果不能再声称满足它"
            )),
        }
    }
}

/// 一条输出在存活赋值上的解。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueryOutput {
    /// 回显输出 id。
    pub output: String,
    /// 单位；来自 computation 的输出声明。
    pub unit: Unit,
    /// 解类别。
    pub kind: SolutionKind,
    /// 唯一值；只有 point 允许出现。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// 有限多值（去重、首次出现顺序）；只有 set 允许出现。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub values: Vec<Value>,
    /// 数值集合的下界：set 的最小值 / interval 的左端点。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    /// 数值集合的上界：set 的最大值 / interval 的右端点。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    /// 非 point / set 的原因；region / empty / unknown 必须给出。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 该输出 Ok 的存活赋值数。
    pub observed: usize,
    /// 存活赋值中该输出不可测的数量。
    pub unobserved: usize,
}

/// 一个绑定的可辨识状态。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BindingState {
    /// input id。
    pub input: String,
    /// 绑定方式：`bound` / `domain` / `interval` / `free`。
    pub kind: String,
    /// 目标约束是否把该绑定钉到唯一表示。
    pub identified: bool,
    /// 仍可能 / 被使用过的候选表示；identified=true 时最多一个。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remaining: Vec<Value>,
    /// interval / 被收窄的 free 输入的下界；无界或非连续绑定时省略。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low: Option<f64>,
    /// interval / 被收窄的 free 输入的上界；无界或非连续绑定时省略。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high: Option<f64>,
    /// 不可辨识的原因（free 固定为 `unbounded`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// 整体可辨识性。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Identifiability {
    /// 所有绑定都 identified，且没有输出依赖 free 输入。
    pub identified: bool,
    /// 逐 input 的绑定状态（含 bound）。
    #[serde(default)]
    pub bindings: Vec<BindingState>,
    /// free 输入 id（按声明顺序）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub free_inputs: Vec<String>,
}

/// 求解溯源。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueryProvenance {
    /// 求解器名；当前固定 `finite_domain`。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub solver: String,
    /// 未截断的理论赋值总数。
    #[serde(default)]
    pub assignments_total: u64,
    /// 实际枚举的赋值数。
    #[serde(default)]
    pub assignments_evaluated: u64,
    /// 通过全部 target 的赋值数。
    #[serde(default)]
    pub assignments_surviving: u64,
    /// 是否因 `max_assignments` 截断。
    #[serde(default)]
    pub truncated: bool,
    /// 实际耗时（毫秒）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    /// free 输入 id（按声明顺序）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub free_inputs: Vec<String>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// `atlas.query_result/1`：一次查询的解集结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueryResult {
    /// schema 标识（必须是 `atlas.query_result/1`）。
    pub schema: String,
    /// 回显查询 id。
    pub id: String,
    /// 整包状态。
    pub status: QueryStatus,
    /// 逐输出解（顺序与 computation.outputs 一致）。
    pub outputs: Vec<QueryOutput>,
    /// 逐绑定可辨识性。
    pub identifiability: Identifiability,
    /// 求解溯源。
    #[serde(default)]
    pub provenance: QueryProvenance,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

fn check_id(field: &str, value: &str, out: &mut Vec<String>) {
    if value.trim().is_empty() {
        out.push(format!("{field} 为空；id 必须非空"));
    } else if value.chars().any(char::is_control) {
        out.push(format!("{field} 含控制字符；id 必须是稳定可打印名字"));
    }
}

fn is_numeric_value(value: &Value) -> bool {
    match value {
        Value::Number(_) => true,
        Value::Array(items) => !items.is_empty() && items.iter().all(is_numeric_value),
        _ => false,
    }
}

#[cfg(test)]
mod target_bounds_tests;
#[cfg(test)]
mod tests;
