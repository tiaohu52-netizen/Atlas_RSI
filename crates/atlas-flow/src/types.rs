//! 计划的类型定义、诊断与 receipt。

use std::str::FromStr;

use serde::de::Error as DeError;
use serde::{Deserialize, Deserializer, Serialize};

/// 计划 schema 标识。
pub const SCHEMA_PLAN: &str = "atlas.plan/1";

/// 校验回执 schema 标识。
pub const SCHEMA_RECEIPT: &str = "atlas.plan.receipt/1";

/// 计划通过校验后建议的执行入口。
pub const RUN_FLOW_COMMAND: &str = "atlas_runtime.commands.run_flow";

// ---------------------------------------------------------------------------
// 诊断
// ---------------------------------------------------------------------------

/// 诊断级别。只有 `Error` 会让计划被拒绝；`Warning` 不影响 `status`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    /// 拒绝计划的错误。
    Error,
    /// 不拒绝计划、但需要使用者注意的问题。
    Warning,
}

/// 一条稳定的校验诊断。
///
/// 序列化到 receipt 的 `checks` 时只保留 `code` / `stage` / `subject` / `message`；
/// `severity` 仅用于内部判定是否拒绝。
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Diagnostic {
    /// 稳定错误码，例如 `budget/exceeded`。
    pub code: String,
    /// 检查阶段：`schema` / `params` / `graph` / `status` / `budget` / `parse`。
    pub stage: String,
    /// 受影响的节点 id、参数路径或 `-`。
    pub subject: String,
    /// 人类可读说明。
    pub message: String,
    /// 诊断级别（不进入 receipt JSON）。
    #[serde(skip)]
    pub severity: Severity,
}

impl Diagnostic {
    pub(crate) fn error(
        code: &str,
        stage: &str,
        subject: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code: code.to_string(),
            stage: stage.to_string(),
            subject: subject.into(),
            message: message.into(),
            severity: Severity::Error,
        }
    }

    pub(crate) fn warning(
        code: &str,
        stage: &str,
        subject: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code: code.to_string(),
            stage: stage.to_string(),
            subject: subject.into(),
            message: message.into(),
            severity: Severity::Warning,
        }
    }
}

// ---------------------------------------------------------------------------
// 计划 IR（严格反序列化）
// ---------------------------------------------------------------------------

/// 顶层计划。未知字段在 plan/meta/node 各层都会被拒绝。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// 必须等于 [`SCHEMA_PLAN`]。
    pub schema: String,
    /// 计划元数据。
    pub meta: Meta,
    /// 节点列表，schema 要求至少一个。
    pub nodes: Vec<PlanNode>,
}

/// 计划元数据。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Meta {
    /// 标题。
    pub title: String,
    /// 可选描述。
    #[serde(default)]
    pub description: Option<String>,
    /// 被测量的模型。
    pub model: ModelRef,
    /// 语料标识。
    pub corpus: CorpusRef,
    /// 随机种子。
    pub seed: i64,
    /// 预算。
    pub budget: Budget,
}

/// 模型引用。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelRef {
    /// 模型 id。
    pub id: String,
    /// 权重哈希。
    pub weight_hash: String,
}

/// 语料引用。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorpusRef {
    /// 语料 id。
    pub id: String,
    /// 语料指纹。
    pub fingerprint: String,
}

/// 执行预算。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    /// 允许的 forward 总量上限。
    pub max_forward: u64,
    /// 可选的时间上限（秒）。
    #[serde(default)]
    pub max_seconds: Option<u64>,
}

/// 计划节点：`op` 决定 `params` 的具体类型。
#[derive(Debug, Clone)]
pub struct PlanNode {
    /// 节点 id。
    pub id: String,
    /// 操作类型。
    pub op: OpKind,
    /// 已类型化的参数。
    pub params: OpParams,
    /// 输入引用。
    pub inputs: Vec<InputRef>,
    /// 输出端口。
    pub outputs: Vec<OutputPort>,
    /// forward 成本。
    pub cost: Cost,
    /// 声明状态。
    pub status: NodeStatus,
    /// 缺失/阻塞原因。
    pub reason: Option<String>,
}

impl<'de> Deserialize<'de> for PlanNode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawNode {
            id: String,
            op: String,
            params: serde_json::Value,
            inputs: Vec<InputRef>,
            outputs: Vec<OutputPort>,
            cost: Cost,
            status: NodeStatus,
            #[serde(default)]
            reason: Option<String>,
        }

        let raw = RawNode::deserialize(deserializer)?;
        let op_name = raw.op.clone();
        let op = OpKind::from_str(&raw.op)
            .map_err(|_| D::Error::custom(format!("unknown op `{op_name}`")))?;
        // 用相邻标记枚举复用 serde 的类型检查：缺失/未知参数都会在这里失败。
        let params: OpParams = serde_json::from_value(serde_json::json!({
            "op": raw.op,
            "params": raw.params,
        }))
        .map_err(|e| D::Error::custom(format!("invalid params for op `{op_name}`: {e}")))?;

        Ok(Self {
            id: raw.id,
            op,
            params,
            inputs: raw.inputs,
            outputs: raw.outputs,
            cost: raw.cost,
            status: raw.status,
            reason: raw.reason,
        })
    }
}

/// 节点操作类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpKind {
    /// 加载数据集。
    LoadBatches,
    /// 测量指标。
    MeasureMetric,
    /// 干预。
    Intervene,
    /// 比较两组指标。
    Compare,
    /// 依据比较结果做决策。
    Decide,
    /// n-gram 覆盖率统计。
    NgramStats,
}

impl OpKind {
    /// schema 中的操作名。
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LoadBatches => "load_batches",
            Self::MeasureMetric => "measure_metric",
            Self::Intervene => "intervene",
            Self::Compare => "compare",
            Self::Decide => "decide",
            Self::NgramStats => "ngram_stats",
        }
    }

    /// 该 op 所有输出端口必须具有的类型。
    pub fn output_type(self) -> PortType {
        match self {
            Self::LoadBatches | Self::Intervene => PortType::Dataset,
            Self::NgramStats => PortType::Coverage,
            Self::MeasureMetric => PortType::MetricSeries,
            Self::Compare => PortType::Delta,
            Self::Decide => PortType::Decision,
        }
    }

    /// 该 op 需要的输入个数。
    pub fn input_arity(self) -> usize {
        match self {
            Self::LoadBatches => 0,
            Self::Compare => 2,
            Self::NgramStats | Self::MeasureMetric | Self::Intervene | Self::Decide => 1,
        }
    }

    pub(crate) fn accepts_input_type(self, ty: PortType) -> bool {
        match self {
            Self::LoadBatches => false,
            Self::NgramStats | Self::MeasureMetric | Self::Intervene => ty == PortType::Dataset,
            Self::Compare => ty == PortType::MetricSeries,
            Self::Decide => matches!(ty, PortType::Delta | PortType::Coverage),
        }
    }
}

impl FromStr for OpKind {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "load_batches" => Ok(Self::LoadBatches),
            "measure_metric" => Ok(Self::MeasureMetric),
            "intervene" => Ok(Self::Intervene),
            "compare" => Ok(Self::Compare),
            "decide" => Ok(Self::Decide),
            "ngram_stats" => Ok(Self::NgramStats),
            _ => Err(()),
        }
    }
}

impl<'de> Deserialize<'de> for OpKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Self::from_str(&s).map_err(|_| D::Error::custom(format!("unknown op `{s}`")))
    }
}

/// 各操作的类型化参数。
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", content = "params")]
pub enum OpParams {
    /// `load_batches` 参数。
    #[serde(rename = "load_batches")]
    LoadBatches(LoadBatchesParams),
    /// `measure_metric` 参数。
    #[serde(rename = "measure_metric")]
    MeasureMetric(MeasureMetricParams),
    /// `intervene` 参数。
    #[serde(rename = "intervene")]
    Intervene(InterveneParams),
    /// `compare` 参数。
    #[serde(rename = "compare")]
    Compare(CompareParams),
    /// `decide` 参数。
    #[serde(rename = "decide")]
    Decide(DecideParams),
    /// `ngram_stats` 参数。
    #[serde(rename = "ngram_stats")]
    NgramStats(NgramStatsParams),
}

/// `load_batches`：从语料加载训练/留出 batch。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadBatchesParams {
    /// 训练 batch 数。
    pub n_train: u64,
    /// 留出 batch 数。
    pub n_holdout: u64,
    /// batch 大小。
    pub batch: u64,
    /// 序列长度。
    pub seq_len: u64,
    /// 可选评估 batch 数。
    #[serde(default)]
    pub n_eval_batches: Option<u64>,
}

/// `measure_metric`：在数据集上计算指标表达式。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasureMetricParams {
    /// 递归指标表达式。
    pub expr: Expr,
}

/// `intervene`：对模块的指定切片施加干预。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InterveneParams {
    /// 模块名。
    pub module: String,
    /// 干预位置。
    #[serde(rename = "where")]
    pub at: Where,
    /// 半开区间 `[lo, hi)`。
    pub slice: [u64; 2],
    /// 干预原语。
    pub primitive: Primitive,
    /// `scale` 原语的缩放系数。
    #[serde(default)]
    pub scale: Option<f64>,
}

/// 干预发生在模块的输入还是输出。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Where {
    /// 输入。
    Input,
    /// 输出。
    Output,
}

/// 干预原语。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Primitive {
    /// 置零。
    Ablate,
    /// 缩放。
    Scale,
    /// 用均值替换。
    MeanAblate,
    /// 打乱。
    Shuffle,
    /// 投影移除。
    ProjectOut,
}

/// `compare`：配对检验 + bootstrap。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompareParams {
    /// 比较方法。
    pub method: CompareMethod,
    /// bootstrap 次数。
    pub bootstrap: u64,
    /// 显著性阈值。
    pub alpha: f64,
}

/// 比较方法（当前仅支持配对 t 检验）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum CompareMethod {
    /// `paired_t`。
    #[serde(rename = "paired_t")]
    PairedT,
}

/// `decide`：依据 Delta 或覆盖率做决策。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecideParams {
    /// 决策规则。
    pub rule: DecideRule,
    /// 允许的最小绝对效应量。
    pub min_abs_delta: f64,
}

/// 决策规则。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum DecideRule {
    /// p < alpha 且 |delta| >= min_abs_delta。
    #[serde(rename = "p_lt_alpha_and_abs_delta_ge")]
    PValueAndDelta,
    /// 未见覆盖率 >= min_abs_delta。
    #[serde(rename = "coverage_unseen_ge")]
    CoverageUnseen,
}

/// `ngram_stats`：统计 n-gram 覆盖率。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NgramStatsParams {
    /// n（1..=5）。
    pub n: u64,
    /// 可选词表上限。
    #[serde(default)]
    pub max_vocab: Option<u64>,
}

/// 输入引用：上游节点 + 输出端口。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputRef {
    /// 上游节点 id。
    pub node: String,
    /// 上游输出端口名。
    pub port: String,
}

/// 输出端口声明。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputPort {
    /// 端口名。
    pub port: String,
    /// 端口类型。
    #[serde(rename = "type")]
    pub ty: PortType,
}

/// 端口类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub enum PortType {
    /// 数据集。
    #[serde(rename = "Dataset")]
    Dataset,
    /// 指标序列。
    #[serde(rename = "MetricSeries")]
    MetricSeries,
    /// 比较差值。
    #[serde(rename = "Delta")]
    Delta,
    /// 决策结果。
    #[serde(rename = "Decision")]
    Decision,
    /// 覆盖率。
    #[serde(rename = "Coverage")]
    Coverage,
}

impl PortType {
    /// schema 中的类型名。
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dataset => "Dataset",
            Self::MetricSeries => "MetricSeries",
            Self::Delta => "Delta",
            Self::Decision => "Decision",
            Self::Coverage => "Coverage",
        }
    }
}

/// 节点 forward 成本。
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cost {
    /// forward 次数。
    pub forward: u64,
}

/// 节点声明状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum NodeStatus {
    /// 可执行。
    Ready,
    /// 数据/依赖缺失。
    Missing,
    /// 明确阻塞。
    Blocked,
}

impl NodeStatus {
    /// schema 中的状态名。
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Missing => "missing",
            Self::Blocked => "blocked",
        }
    }
}

// ---------------------------------------------------------------------------
// 指标表达式（对应 $defs.expr）
// ---------------------------------------------------------------------------

/// 递归指标表达式：原子、一元运算或二元运算。
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Expr {
    /// 原子读取。
    Atom(ExprAtom),
    /// 一元运算。
    Unary(ExprUnary),
    /// 二元运算。
    Binary(ExprBinary),
}

/// 原子：`act` / `param` / `grad` / `update` + 模块 + 可选切片。
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExprAtom {
    /// 原子种类。
    pub atom: AtomKind,
    /// 模块名。
    pub module: String,
    /// 可选维度切片。
    #[serde(default)]
    pub slice: Option<ExprSlice>,
}

/// 原子种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AtomKind {
    /// 激活。
    Act,
    /// 参数。
    Param,
    /// 梯度。
    Grad,
    /// 更新量。
    Update,
}

/// 表达式中的维度切片。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExprSlice {
    /// 半开区间 `[lo, hi)`。
    pub dim: [u64; 2],
}

/// 一元运算。
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExprUnary {
    /// 运算名。
    pub op: UnaryOp,
    /// 参数表达式。
    pub arg: Box<Expr>,
}

/// 一元运算种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnaryOp {
    /// RMS。
    Rms,
    /// L2 范数。
    L2,
    /// 平均绝对值。
    MeanAbs,
    /// 熵。
    Entropy,
    /// 有效秩。
    EffectiveRank,
    /// 谱间隙。
    SpectralGap,
}

/// 二元运算。
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExprBinary {
    /// 运算名。
    pub op: BinaryOp,
    /// 左表达式。
    pub a: Box<Expr>,
    /// 右表达式。
    pub b: Box<Expr>,
}

/// 二元运算种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BinaryOp {
    /// 余弦相似度。
    Cos,
    /// 比值。
    Ratio,
}

// ---------------------------------------------------------------------------
// Receipt
// ---------------------------------------------------------------------------

/// 机器可读校验回执。
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Receipt {
    /// 回执 schema。
    pub schema: String,
    /// 输入字节的 sha256（小写 hex）。
    pub plan_sha256: String,
    /// 校验结论。
    pub status: ReceiptStatus,
    /// 全部诊断（含 warning）。
    pub checks: Vec<Diagnostic>,
    /// 每个节点的有效状态。
    pub nodes: Vec<NodeReceipt>,
    /// 预算使用情况。
    pub budget: BudgetReceipt,
    /// 仅在计划有效且提供了路径时非空。
    pub next_action: Option<NextAction>,
}

/// 回执结论。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "lowercase")]
pub enum ReceiptStatus {
    /// 计划可执行。
    Valid,
    /// 计划被拒绝。
    Rejected,
}

/// 回执中的节点摘要（`status` 为传播后的有效状态）。
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct NodeReceipt {
    /// 节点 id。
    pub id: String,
    /// 操作名。
    pub op: String,
    /// 有效状态。
    pub status: NodeStatus,
    /// 原因（声明原因或依赖阻塞说明）。
    pub reason: Option<String>,
}

/// 预算摘要。
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct BudgetReceipt {
    /// 上限。
    pub limit_forward: u64,
    /// 执行集（有效 ready 节点）的 forward 总量。
    pub used_forward: u64,
}

/// 下一步执行建议。
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct NextAction {
    /// 运行时命令。
    pub command: String,
    /// 命令参数。
    pub arguments: NextActionArgs,
}

/// 下一步命令参数。
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct NextActionArgs {
    /// 计划文件路径。
    pub plan: String,
}
