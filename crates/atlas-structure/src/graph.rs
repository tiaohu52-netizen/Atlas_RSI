//! IR 模型描述：一张计算图的数据流事实（设计 §1.1 的「模型描述」片段）。
//!
//! **为什么只有数据流，没有模块类型**：`GraphNode` 回答「这条边在做什么」——
//! 缩并、逐元素、沿轴归一——不回答「它来自哪个框架的哪个类」。前者是计算图里
//! 机械可导出的事实，后者是名字。设计 §2.5 列出的全部违例都是拿后者当判据
//! （比较模块名、投影名字表、看类名、层号靠正则），后果是「换个命名的模型 =
//! 这个模型不存在」，违反 ATLAS.md 判据 1 与 §1.4「不得按名字判能力」。
//!
//! **为什么字段大量是 `Option`**：`Option` 表达的是**前端导不出**，不是「大概是 0」。
//! 缺失留在类型里，匹配时进 `MissingStructure`，而不是被折叠成数值（§PY-6、ATLAS.md §2）。

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use crate::error::StructureError;
use crate::repeat::RepeatGroup;
use crate::MissingStructure;

/// 闭集里已知的数据流原语名（snake_case 线格式）。
///
/// 这是**已知名字的清单，不是能力名单**：不在这里的名字照样进入图（`NodeKind::Unnamed`），
/// 照样可被寻址、可被用户自带的模式匹配。列出来的唯一用处是让契约文本能说明常见取值。
pub const KNOWN_PRIMITIVES: [&str; 12] = [
    "contract",
    "element_wise",
    "normalize",
    "softmax",
    "gather",
    "scatter",
    "reduce",
    "lookup",
    "constant",
    "parameter",
    "activation",
    "other",
];

/// 一条数据流在做什么。由前端从计算图机械映射得到（设计 §2.5 目标形态）。
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NodeKind {
    /// 缩并 / 矩阵乘：einsum 的一条缩并轴。权重作用、注意力打分、上下文加权都是它。
    Contract,
    /// 逐元素算子：加法、乘法、拼接、reshape……具体是哪个由 `attrs.op` 记录。
    ElementWise,
    /// 归一化类（均值中心、均方根、批统计都可能，差别在 `attrs`，不在这个名字里）。
    Normalize,
    /// 沿轴归一（分布化）。
    Softmax,
    /// 按索引取。
    Gather,
    /// 按索引写散。
    Scatter,
    /// 沿轴归约。
    Reduce,
    /// 查表（离散量 → 向量）。
    Lookup,
    /// 常量/输入注入。
    Constant,
    /// 参数或缓冲。
    Parameter,
    /// 非线性激活。
    Activation,
    /// 前端自己写下 `other`：它明确说「这条流我归不进上面的原语」，原始算子名保留在 `attrs`。
    Other,
    /// 词表外的原语名，**原样保留**。
    ///
    /// **为什么不折叠成 `Other`**：折叠就把用户模型里真实存在的原语名字抹掉了，
    /// 于是「这条流是什么」永远问不出来；而报错又等于把没预见的对象挡在语言外
    /// （ATLAS.md §1.4「禁止限制能力与限制边界」、§3「未知标 unknown/missing，不强行归类」）。
    Unnamed(String),
}

impl NodeKind {
    /// 线格式名字。`Unnamed` 回写原始名字，因此导出→导入不丢信息。
    pub fn as_str(&self) -> &str {
        match self {
            Self::Contract => "contract",
            Self::ElementWise => "element_wise",
            Self::Normalize => "normalize",
            Self::Softmax => "softmax",
            Self::Gather => "gather",
            Self::Scatter => "scatter",
            Self::Reduce => "reduce",
            Self::Lookup => "lookup",
            Self::Constant => "constant",
            Self::Parameter => "parameter",
            Self::Activation => "activation",
            Self::Other => "other",
            Self::Unnamed(name) => name,
        }
    }

    /// 由线格式名字构造；不在闭集里的名字一律保留原文，不归类、不报错。
    pub fn parse(text: &str) -> Self {
        match text {
            "contract" => Self::Contract,
            "element_wise" => Self::ElementWise,
            "normalize" => Self::Normalize,
            "softmax" => Self::Softmax,
            "gather" => Self::Gather,
            "scatter" => Self::Scatter,
            "reduce" => Self::Reduce,
            "lookup" => Self::Lookup,
            "constant" => Self::Constant,
            "parameter" => Self::Parameter,
            "activation" => Self::Activation,
            "other" => Self::Other,
            other => Self::Unnamed(other.to_owned()),
        }
    }

    /// 是否是本 crate 认识的通用原语（只用于报告「这条流的名字来自哪里」，不参与匹配判定）。
    pub fn is_known_primitive(&self) -> bool {
        KNOWN_PRIMITIVES.contains(&self.as_str())
    }
}

impl Serialize for NodeKind {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_str().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for NodeKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(Self::parse(&String::deserialize(deserializer)?))
    }
}

impl JsonSchema for NodeKind {
    fn schema_name() -> String {
        "NodeKind".to_string()
    }

    /// 契约写成「字符串 + 常见取值注记」，**不写 `enum`**：写成 `enum` 就等于宣称词表封闭，
    /// 而 §2.5 要的正是词表开放——任何前端给出的原语名都必须能进契约、能过校验。
    fn json_schema(_: &mut schemars::gen::SchemaGenerator) -> schemars::schema::Schema {
        let object = schemars::schema::SchemaObject {
            instance_type: Some(schemars::schema::InstanceType::String.into()),
            metadata: Some(Box::new(schemars::schema::Metadata {
                description: Some(format!(
                    "通用数据流原语；词表开放，未知名字原样保留（不折叠成 other，也不拒绝）。常见取值：{}",
                    KNOWN_PRIMITIVES.join(" / ")
                )),
                ..Default::default()
            })),
            ..Default::default()
        };
        schemars::schema::Schema::Object(object)
    }
}

/// 节点形状的一条轴。
///
/// 三种真实情况不互相折叠：
/// * `Length`：前端只按维序给出维长（轴未命名——命名是口径的事，生产者不给就不编）；
/// * `Named` 带 `length`：命名轴且长度已知；
/// * `Named` 只有 `axis`：长度等于模型声明的某条符号轴，或**前端导不出长度**（`length: null`）。
///   省略和导不出在 `MissingStructure` 里由图自己的 `missing` 与匹配时补的条目区分。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum AxisLen {
    /// 按位置的维长（轴未命名）。
    Length(u64),
    /// 命名轴，长度可选。
    Named {
        /// 轴名。
        #[serde(default)]
        axis: Option<String>,
        /// 该轴的长度；`None` = 长度未导出。
        #[serde(default)]
        length: Option<u64>,
    },
}

impl AxisLen {
    /// 这条轴的长度事实；导不出就是 `None`，不补 1、不补 0。
    pub fn length(&self) -> Option<u64> {
        match self {
            Self::Length(value) => Some(*value),
            Self::Named { length, .. } => *length,
        }
    }

    /// 这条轴的名字（若前端命名过）。
    pub fn axis(&self) -> Option<&str> {
        match self {
            Self::Length(_) => None,
            Self::Named { axis, .. } => axis.as_deref(),
        }
    }
}

/// 模型级声明的一条轴。
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub struct AxisDecl {
    /// 轴名；前端给不出名字时为 `None`（生产者的 `_axes` 就只报维长）。**不编名字。**
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// 静态长度；符号轴长度未知时为 `None`。
    #[serde(default, alias = "len", skip_serializing_if = "Option::is_none")]
    pub length: Option<u64>,
    /// 该维长在图中出现的次数（前端能给出这个事实，保留它）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uses: Option<u64>,
}

/// IR 模型描述的一个计算节点：只说这条数据流做什么，不说它来自哪个模块名。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphNode {
    /// 图内唯一 id（由生产者编号，如 `n0`）。
    pub id: String,
    /// 数据流原语。
    pub kind: NodeKind,
    /// 输入边的源节点 id（顺序即参数位置）。
    #[serde(default)]
    pub inputs: Vec<String>,
    /// 开放属性表。**匹配只按模式声明的通用键取真值**（`op`、`axis`、`dim`…）；
    /// `target` / `graph_name` / `container` 这类溯源字段保留但不参与角色判定。
    #[serde(default)]
    pub attrs: BTreeMap<String, Value>,
    /// 命名轴形状。空表 = 前端没导出任何形状事实（匹配时是 `missing`，不是失败）。
    #[serde(default)]
    pub shape: Vec<AxisLen>,
    /// 单位（开放词表：字符串，不做本 crate 内的封闭枚举）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// 生产者留下的原始来源名（fx 节点名/模块路径）。**只做溯源，不做判据**：
    /// 匹配算法在任何地方都不读它，改名不影响识别（有测试钉住）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
}

/// 前端登记的张量事实（参数/缓冲清单）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DeclaredTensor {
    /// 名字（同样是溯源信息，不参与结构判定）。
    pub name: String,
    /// 形状。
    #[serde(default)]
    pub shape: Vec<u64>,
    /// 数据类型。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    /// 是否可训练（前端读得到才写，读不到不猜）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requires_grad: Option<bool>,
}

/// IR 模型描述：模型的前向就是这一张图（设计 §1.1）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelGraph {
    /// 固定为 `crate::SCHEMA_MODEL_GRAPH`。
    pub schema: String,
    /// 模型内容摘要（由调用方/生产者给；本 crate 不猜、不重算语义身份）。
    pub model_digest: String,
    /// 模型级声明的轴。
    #[serde(default)]
    pub axes: Vec<AxisDecl>,
    /// 全部计算节点。
    pub nodes: Vec<GraphNode>,
    /// 前端**声明**的重复组（可选）。声明会被逐点核实，核实不过进 `missing`，不默认采信。
    #[serde(default)]
    pub repeats: Vec<RepeatGroup>,
    /// 前端导不出结构信息的地方，逐条写清缺什么（§2.5「识别不了记 missing」）。
    #[serde(default)]
    pub missing: Vec<MissingStructure>,
    /// 参数清单（原样保留，长度/形状是寻址用的事实）。
    #[serde(default)]
    pub parameters: Vec<DeclaredTensor>,
    /// 缓冲清单。
    #[serde(default)]
    pub buffers: Vec<DeclaredTensor>,
    /// 生产者额外的顶层字段：任何本 crate 没预见的信息都落在这里，不被丢弃。
    #[serde(flatten, default)]
    pub extensions: BTreeMap<String, Value>,
}

impl ModelGraph {
    /// 节点 id → 下标。
    pub fn index_of(&self, id: &str) -> Option<usize> {
        self.nodes.iter().position(|node| node.id == id)
    }

    /// 按下标取节点。
    pub fn node(&self, index: usize) -> &GraphNode {
        &self.nodes[index]
    }

    /// 输入边的下标（未知 id 已由 `validate` 拒绝，故这里可 panic-free 地跳过）。
    pub fn input_indices(&self, index: usize) -> Vec<usize> {
        self.nodes[index]
            .inputs
            .iter()
            .filter_map(|id| self.index_of(id))
            .collect()
    }

    /// 结构自检：重复 id、悬空输入、自环、环。
    ///
    /// **为什么这些是错误而「缺形状」不是**：这三条意味着文档本身不是一张图，
    /// 任何下游判定都无从谈起；而形状缺失是模型的可读面有限，属于 `missing`（§2.5）。
    pub fn validate(&self) -> Result<(), StructureError> {
        let mut seen = BTreeSet::new();
        for node in &self.nodes {
            if node.id.trim().is_empty() {
                return Err(StructureError::EmptyNodeId);
            }
            if !seen.insert(node.id.as_str()) {
                return Err(StructureError::DuplicateNode(node.id.clone()));
            }
        }
        for node in &self.nodes {
            for input in &node.inputs {
                if input == &node.id {
                    return Err(StructureError::SelfInput(node.id.clone()));
                }
                if !seen.contains(input.as_str()) {
                    return Err(StructureError::UnknownInput {
                        node: node.id.clone(),
                        input: input.clone(),
                    });
                }
            }
        }
        self.topological_order()?;
        Ok(())
    }

    /// 拓扑序（输入在前）。存在环则报错——环上的「谁产生谁」不可判定，不静默断环。
    pub fn topological_order(&self) -> Result<Vec<usize>, StructureError> {
        let count = self.nodes.len();
        let mut indegree = vec![0usize; count];
        let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); count];
        for index in 0..count {
            for input in self.input_indices(index) {
                consumers[input].push(index);
                indegree[index] += 1;
            }
        }
        let mut ready: Vec<usize> = (0..count).filter(|index| indegree[*index] == 0).collect();
        ready.sort_unstable();
        let mut queue: VecDeque<usize> = ready.into_iter().collect();
        let mut order = Vec::with_capacity(count);
        while let Some(index) = queue.pop_front() {
            order.push(index);
            let mut next_ready = Vec::new();
            for &consumer in &consumers[index] {
                indegree[consumer] -= 1;
                if indegree[consumer] == 0 {
                    next_ready.push(consumer);
                }
            }
            next_ready.sort_unstable();
            queue.extend(next_ready);
        }
        if order.len() != count {
            let cyclic: Vec<String> = (0..count)
                .filter(|index| !order.contains(index))
                .map(|index| self.nodes[index].id.clone())
                .collect();
            return Err(StructureError::Cyclic(cyclic.join(" ")));
        }
        Ok(order)
    }
}
