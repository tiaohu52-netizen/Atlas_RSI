//! 类型层：常量、错误与假设空间。

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use atlas_store::StoreError;

// ---------------------------------------------------------------------------
// 常量
// ---------------------------------------------------------------------------

/// 引擎版本（写进每条实验记录 ⇒ 换引擎后旧记录可辨）。
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// 已实现解码的量化打包位宽（EXPLORE §1.1：`bits` ∈ 8/6/4/3/2）。
///
/// 这张表是**本 crate 已实现的打包口径**，不是「可定义的位宽」的全集：
/// 别的位宽（比如 5）可以定义，缺的是能按该位宽解包的后端。表内位宽在编排侧
/// 就校验是刻意的：位宽写错（比如 5）在 worker 侧会变成「悄悄按 4 跑」，那时候
/// 错误已经不可见了；在这里报错，错误在编排侧就发生。
pub const SUPPORTED_BITS: [u32; 5] = [8, 6, 4, 3, 2];

/// 因子取值里表示「不做这件事」的哨兵（EXPLORE §1.2 的例子就是 `"none"`）。
///
/// 为什么不引入独立的 null 语义：假设空间是给人手写的 JSON，
/// `"none"` 比 `null` 更好读、也更少和「值真的就是 null」混淆。
pub const NONE_MARKER: &str = "none";

// ---------------------------------------------------------------------------
// 错误
// ---------------------------------------------------------------------------

/// 探索引擎的错误。
///
/// 每一条都**明确报错、不静默跳过**（EXPLORE §3 的验收纪律）：
/// 「消融不存在的头」「量化不支持的位宽」「口径不兼容」都必须落到具体的一条上。
#[derive(Debug, thiserror::Error)]
pub enum ExploreError {
    /// 未知原语名。
    #[error("未知原语：{name}（可用：mount / swap / ablate / quantize / condition / rows）")]
    UnknownPrimitive {
        /// 认不出来的原语名。
        name: String,
    },
    /// Atlas 不认识的 dtype：接受声明，但拒绝猜字节宽度。
    #[error("不支持的 dtype：{dtype}；需要后端解释字节宽度")]
    UnsupportedDType {
        /// 原样的 dtype 名。
        dtype: String,
    },
    /// 本 crate 没有这个位宽的打包口径：拒绝，但**不宣称该位宽无定义**。
    #[error("不支持的位宽：{bits}（已实现的打包：8/6/4/3/2；其他位宽需要后端解码）")]
    UnsupportedBits {
        /// 被拒绝的位宽。
        bits: u32,
    },
    /// 消融目标不存在。
    #[error("消融目标不存在：{target}（{known}）")]
    AblateTargetMissing {
        /// 被拒绝的目标。
        target: String,
        /// 已知的同类目标（让人能立刻改对）。
        known: String,
    },
    /// 消融目标的写法认不出来。
    #[error("消融目标写法不认得：{spec}（应形如 head.<id> / heads.<start>_<end> / layer.<id>）")]
    UnknownAblateTarget {
        /// 原始写法。
        spec: String,
    },
    /// 消融范围的两端前缀不一致。
    #[error("消融范围两端不匹配：{start} 与 {end}（前缀必须相同）")]
    InvalidAblateRange {
        /// 范围起点。
        start: String,
        /// 范围终点。
        end: String,
    },
    /// 目标缺少解析所需的模型几何。
    #[error("目标 `{target}` 缺少模型几何：{missing}")]
    MissingGeometry {
        /// 原始目标。
        target: String,
        /// 缺失的几何字段。
        missing: String,
    },
    /// 几何目录里没有这一层。
    #[error("层 {layer} 不在几何目录（已知：{known}）")]
    UnknownGeometryLayer {
        /// 层号。
        layer: usize,
        /// 已知层号摘要。
        known: String,
    },
    /// 层内没有这个 head。
    #[error("层 {layer} 的 head {head} 越界（n_heads={n_heads}）")]
    UnknownGeometryHead {
        /// 层号。
        layer: usize,
        /// head 号。
        head: usize,
        /// 已知 head 数。
        n_heads: usize,
    },
    /// 模块输出宽度未知。
    #[error("模块 `{module}` 的输出宽度未知，不能生成切片")]
    ModuleWidthMissing {
        /// 模块路径。
        module: String,
    },
    /// 原语不能解析成执行级切片。
    #[error("原语 `{primitive}` 不能解析成执行级切片：{reason}")]
    UnresolvedPrimitive {
        /// 原语名。
        primitive: String,
        /// 为什么不能解析。
        reason: String,
    },
    /// head 目标写法不能被几何解析器识别。
    #[error("head 目标写法不认得：{spec}（应形如 L12H3 或 L0H0_L0H3）")]
    InvalidHeadTarget {
        /// 原始写法。
        spec: String,
    },
    /// 口径不兼容。
    #[error("口径不兼容：{field}不同（{a} vs {b}），不可相减")]
    CaliberMismatch {
        /// 不一致的字段（中文名，如「行集」）。
        field: String,
        /// A 侧的值。
        a: String,
        /// B 侧的值。
        b: String,
    },
    /// bundle key 不同。
    #[error("bundle key 不同（{a} vs {b}），不可相减")]
    KeyMismatch {
        /// A 侧的 key。
        a: String,
        /// B 侧的 key。
        b: String,
    },
    /// 形状不同。
    #[error("形状不同（{a} vs {b}），不可相减")]
    ShapeMismatch {
        /// A 侧的形状。
        a: String,
        /// B 侧的形状。
        b: String,
    },
    /// 值的长度与声明的形状对不上。
    #[error("值的长度与形状不符：声明 {expected}，实得 {actual}")]
    ValueLengthMismatch {
        /// 形状声明的字节数。
        expected: usize,
        /// 实际拿到的字节数。
        actual: usize,
    },
    /// 维度超出支持范围。
    #[error("维度不支持：{rank} 维（只支持 标量 / 向量 / 矩阵 / 3D）")]
    UnsupportedRank {
        /// 实际维数。
        rank: usize,
    },
    /// 假设空间本身不合法。
    #[error("假设空间非法：{reason}")]
    InvalidSpace {
        /// 不合法的原因。
        reason: String,
    },
    /// 假设空间太大，全排列不可用。
    #[error("假设空间过大：{size} 个点超过上限 {limit}，请改用 one-factor-at-a-time")]
    SpaceTooLarge {
        /// 全排列的点数。
        size: usize,
        /// 允许的上限。
        limit: usize,
    },
    /// 因子取值与因子角色对不上。
    #[error("因子 {factor} 的取值 {value} 与角色不符：{expectation}")]
    ValueRoleMismatch {
        /// 因子名。
        factor: String,
        /// 取值的字面形式。
        value: String,
        /// 该角色要求的取值形式。
        expectation: String,
    },
    /// 原语之间互相矛盾。
    #[error("原语互相矛盾：{reason}")]
    ConflictingPrimitives {
        /// 矛盾的原因。
        reason: String,
    },
    /// 原语参数本身不合法。
    #[error("原语参数不合法：{reason}")]
    InvalidPrimitive {
        /// 不合法的原因。
        reason: String,
    },
    /// base64 解码失败。
    #[error("base64 解码失败：{reason}")]
    Base64 {
        /// 失败原因。
        reason: String,
    },
    /// 探针名缺失（要生成 probe 请求时必须有探针）。
    #[error("缺探针名：生成 probe 请求需要 probe 字段")]
    MissingProbe,
    /// 没有待记录的实验（`record` 被调用时上一次计划没兑现）。
    #[error("没有待记录的实验：先调用 next() 拿到计划，再 record()")]
    NoPendingExperiment,
    /// 存储层错误。
    #[error("存储错误：{0}")]
    Store(#[from] StoreError),
    /// JSON 编解码错误。
    #[error("JSON 错误：{0}")]
    Json(#[from] serde_json::Error),
}

/// 本 crate 的统一返回类型。
pub type Result<T> = std::result::Result<T, ExploreError>;

// ---------------------------------------------------------------------------
// §1 假设空间
// ---------------------------------------------------------------------------

/// 因子取值：只有文本与整数两种形态。
///
/// 为什么只留两种：EXPLORE §1.2 的例子是
/// `{"name":"adapter","values":["none","lora.s2000"]}` 与 `{"name":"base_bits","values":[8,4]}`，
/// 即「挂载物/消融目标」是字符串、「位宽」是整数。
/// 再加更多类型就得开始猜「这个 JSON 到底是哪一类」了。
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FactorValue {
    /// 文本取值（挂载物名、消融目标、段名、行集名……）。
    Text(String),
    /// 整数取值（位宽等）。
    Int(i64),
}

impl FactorValue {
    /// 取文本形式。
    pub fn as_text(&self) -> Option<&str> {
        match self {
            FactorValue::Text(s) => Some(s.as_str()),
            FactorValue::Int(_) => None,
        }
    }

    /// 取整数形式。
    pub fn as_int(&self) -> Option<i64> {
        match self {
            FactorValue::Int(n) => Some(*n),
            FactorValue::Text(_) => None,
        }
    }

    /// 是否是「不做这件事」的哨兵。
    pub fn is_none_marker(&self) -> bool {
        self.as_text().map(|s| s == NONE_MARKER).unwrap_or(false)
    }
}

/// 因子取值如何翻译成干预原语。
///
/// 为什么把「怎么解读」写进因子而不是散在各处：假设空间是**声明**，
/// 解读规则是**契约**。放在一起，换人接手时不用去猜「base_bits=8 到底变 Bits 还是变 Mount」。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactorRole {
    /// 只做标注，不产生干预。
    Marker,
    /// 挂载物：取值 = adapter 名（`none` = 不挂）。
    Adapter,
    /// 角色替换：取值 = `<role>:<adapter>`（`none` = 不换）。
    SwapRole,
    /// 消融：取值 = 消融目标（`none` = 不消融）。
    Ablate,
    /// 量化位宽：取值 = 整数。
    Bits,
    /// 条件段：取值 = 段名（`none` = 不换）。
    Condition,
    /// 行集：取值 = 行集名（`none` = 不换）。
    Rowset,
}

/// 一个因子：一个名字 + 若干取值 + 一个解读角色。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Factor {
    /// 因子名（同时是假设点里的键）。
    pub name: String,
    /// 可选取值（至少一个）。
    pub values: Vec<FactorValue>,
    /// 解读角色。
    pub role: FactorRole,
}

/// 假设点：因子名 → 取值。
///
/// 用 BTreeMap 而不是 HashMap：假设点会被写进实验记录、也会当集合的键，
/// 序列化结果必须**稳定有序**，否则同一次实验两次落盘的字节不同、摘要就不同。
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct HypothesisPoint(pub BTreeMap<String, FactorValue>);

impl HypothesisPoint {
    /// 空点。
    pub fn new() -> Self {
        Self(BTreeMap::new())
    }

    /// 取某个因子的取值。
    pub fn get(&self, factor: &str) -> Option<&FactorValue> {
        self.0.get(factor)
    }

    /// 设某个因子的取值。
    pub fn set(&mut self, factor: &str, value: FactorValue) {
        self.0.insert(factor.to_string(), value);
    }

    /// 复制一份并改一个因子（基线点 ⇒ 单因子变体）。
    pub fn with(&self, factor: &str, value: FactorValue) -> Self {
        let mut next = self.clone();
        next.set(factor, value);
        next
    }

    /// 与另一个点有多少个因子不同（= 组合空间的距离）。
    pub fn differs_from(&self, other: &HypothesisPoint) -> usize {
        let mut count = 0;
        for (name, value) in &self.0 {
            if other.0.get(name) != Some(value) {
                count += 1;
            }
        }
        for name in other.0.keys() {
            if !self.0.contains_key(name) {
                count += 1;
            }
        }
        count
    }

    /// 稳定的字符串键（用于「已测过」集合）。
    pub fn key(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

impl Default for HypothesisPoint {
    fn default() -> Self {
        Self::new()
    }
}

/// 铺开序列里的一步：改哪个因子、改成什么。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpreadStep {
    /// 这一步的序号（从 0 开始）。
    pub step_index: usize,
    /// 这一步对应的假设点。
    pub point: HypothesisPoint,
    /// 被改的因子名。
    pub factor: String,
    /// 被改因子的序号（因子在空间里的位置）。
    pub factor_index: usize,
    /// 新取值。
    pub value: FactorValue,
    /// 新取值在因子取值表里的序号。
    pub value_index: usize,
    /// 该因子的基线取值。
    pub baseline_value: FactorValue,
}

/// 假设空间：若干因子。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HypothesisSpace {
    /// 因子列表（顺序 = 铺开顺序）。
    pub factors: Vec<Factor>,
}

impl HypothesisSpace {
    /// 建一个空间并校验。
    ///
    /// 校验放在**建空间**这一刻：因子的重名、空取值表、重复取值，
    /// 都会在后面变成「同一个点被测两次」这种查不出来的怪现象。
    pub fn new(factors: Vec<Factor>) -> Result<Self> {
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for factor in &factors {
            if factor.name.trim().is_empty() {
                return Err(ExploreError::InvalidSpace {
                    reason: "因子名不能为空".to_string(),
                });
            }
            if !seen.insert(factor.name.as_str()) {
                return Err(ExploreError::InvalidSpace {
                    reason: format!("因子名重复：{}", factor.name),
                });
            }
            if factor.values.is_empty() {
                return Err(ExploreError::InvalidSpace {
                    reason: format!("因子 {} 没有任何取值", factor.name),
                });
            }
            let mut values: BTreeSet<&FactorValue> = BTreeSet::new();
            for value in &factor.values {
                if !values.insert(value) {
                    return Err(ExploreError::InvalidSpace {
                        reason: format!("因子 {} 的取值重复：{:?}", factor.name, value),
                    });
                }
            }
        }
        Ok(Self { factors })
    }

    /// 找一个因子。
    pub fn factor(&self, name: &str) -> Option<&Factor> {
        self.factors.iter().find(|f| f.name == name)
    }

    /// 基线点：每个因子取它的第一个取值。
    ///
    /// 为什么是「第一个」而不是「none」：取值表里的顺序是**声明者的意图**，
    /// 第一个取值就是最可能的基线。这样基线不必在 JSON 里重复写一遍。
    pub fn baseline(&self) -> HypothesisPoint {
        let mut point = HypothesisPoint::new();
        for factor in &self.factors {
            if let Some(first) = factor.values.first() {
                point.set(&factor.name, first.clone());
            }
        }
        point
    }

    /// one-factor-at-a-time 铺开序列。
    ///
    /// 顺序是**声明顺序 × 取值顺序**：先按因子排，再按取值排。
    /// 固定顺序不是为了好看，是为了让「这一步为什么被选」能被逐条讲清。
    pub fn one_factor_at_a_time(&self) -> Vec<SpreadStep> {
        let baseline = self.baseline();
        let mut out = Vec::new();
        for (factor_index, factor) in self.factors.iter().enumerate() {
            let base_value = baseline
                .get(&factor.name)
                .cloned()
                .unwrap_or(FactorValue::Text(String::new()));
            for (value_index, value) in factor.values.iter().enumerate() {
                if *value == base_value {
                    continue;
                }
                out.push(SpreadStep {
                    step_index: out.len(),
                    point: baseline.with(&factor.name, value.clone()),
                    factor: factor.name.clone(),
                    factor_index,
                    value: value.clone(),
                    value_index,
                    baseline_value: base_value.clone(),
                });
            }
        }
        out
    }

    /// 全排列点数。
    pub fn size(&self) -> usize {
        self.factors
            .iter()
            .map(|f| f.values.len())
            .product::<usize>()
            .max(1)
    }

    /// 全排列（受上限保护）。
    ///
    /// 为什么有上限：EXPLORE §1.2 说「全排列只在空间 ≤ N 时做穷举」。
    /// 空间一大，全排列的代价是**真的**要跑那么多次 worker 调用，
    /// 所以这里直接拒绝，让人回到 one-factor-at-a-time。
    pub fn full_cartesian(&self, limit: usize) -> Result<Vec<HypothesisPoint>> {
        let total = self.size();
        if total > limit {
            return Err(ExploreError::SpaceTooLarge { size: total, limit });
        }
        let mut out = vec![HypothesisPoint::new()];
        for factor in &self.factors {
            let mut next = Vec::new();
            for point in &out {
                for value in &factor.values {
                    next.push(point.with(&factor.name, value.clone()));
                }
            }
            out = next;
        }
        Ok(out)
    }
}
