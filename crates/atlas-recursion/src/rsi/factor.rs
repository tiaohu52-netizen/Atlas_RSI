//! 自主多因子 RSI 引擎：把五条真实 Atlas 信号（虚构模型轴、涌现残差/标度、
//! 存储压缩、拓扑 BF16 梯度结构、标本理论裁决）汇成候选探针池，并按
//! 信息增益 / 债务杠杆 / 代理伤害惩罚做确定性选择，最后合成自适应挑战。
//!
//! 本模块只读既有组件、不发明读数：
//!
//! - 探针分成两种显式角色：`challenge_carrier`（虚构模型声明的四个轴，负责出题）
//!   与 `context`（组件测量，负责研究动作与信号）。两者不混排，载体必须带
//!   `layout_key` 与非空 `edits`，上下文必须为空 `edits`。
//! - 每个虚拟模型载体都通过 [`VirtualModelSpec::apply`] 构造一个**真正改变声明**的
//!   编辑，再分别物化基线与编辑后的模型，用 [`observe_virtual_model`] 与
//!   [`virtual_metric`] 得到两个实测读数；当前声明值不会被当成“编辑”回填。
//! - 信息增益只承认同一对象、同一 held-out 量上的竞争假设：至少两个有限封存读数
//!   且 `hypothesis` 互不相同才计算归一化分歧；跨对象比较与定义性统计之差记 0。
//! - 债务杠杆按真实 [`CapabilityProposal`] 的生产者—消费者方向计算：探针产出的
//!   `produced_schemas` 命中提案的 `missing_inputs`，或提案产出探针的
//!   `prerequisite_schemas`，都算“满足前置”，并除以正有限观测成本。
//! - 代理盲点同时检查“代理涨而封存不涨”的方向性增量与
//!   `argmax_proxy != argmax_sealed`，证据留在审计轨迹里。
//! - 缺失数据（无后端、无 representation、报告缺字段）以 `None` 加具名状态保留，
//!   不塌缩成 0；挑战阈值只从被选中载体自己的实测基线/响应派生，证据不足时
//!   直接拒绝伪造基线。

use std::collections::{BTreeMap, BTreeSet};

use atlas_foundry::{Architecture, BlockSpec};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rsi::debt::{DebtLedger, STATUS_OPEN};
use crate::rsi::emergence::{
    run_emergence, EmergenceFamily, EmergenceRequest, SCHEMA_EMERGENCE_REPORT,
    SCHEMA_EMERGENCE_REQUEST,
};
use crate::rsi::env::RsiError;
use crate::rsi::proposals::{CapabilityProposal, RsiProposals};
use crate::rsi::specimen_lab::median::{MedianCase, MedianRule};
use crate::rsi::specimen_lab::surface::{Answer, Split};
use crate::rsi::specimen_lab::{
    run as run_specimen_lab, ArenaConfig, LabRequest, Sample, Specimen, SCHEMA_SPECIMEN_LAB_REPORT,
    SCHEMA_SPECIMEN_LAB_REQUEST,
};
use crate::rsi::specimen_round::Policy;
use crate::rsi::storage::{
    run_storage, BaseCodec, CompressionPlan, ResidualCodec, StorageRequest, StorageTensor,
    SCHEMA_STORAGE_REPORT, SCHEMA_STORAGE_REQUEST,
};
use crate::rsi::substrate::{FAMILY_BLOCK, FAMILY_DENSE, MEDIAN_LOWER, MEDIAN_UPPER};
use crate::rsi::topology_train::{run_topology_train, TopologyTrainRequest, SCHEMA_TOPOLOGY_TRAIN};
use crate::rsi::virtual_model::{
    observe_virtual_model, virtual_metric, ChallengeProposal, VirtualModelObservation,
    VirtualModelSpec, METRIC_ACTIVATION_RANK, METRIC_CARRIER_SEPARATION, METRIC_FORMULA_ADVANTAGE,
    METRIC_FORMULA_COST, METRIC_FORMULA_EXACT, METRIC_TRAINING_LOSS_REDUCTION, ROLE_F3_CALIBRATION,
};

/// 实测状态：该变体有真实有限读数。
pub const STATUS_MEASURED: &str = "measured";
/// 实测状态：需要先接入后端 / 声明表示才能测量。
pub const STATUS_BACKEND_REQUIRED: &str = "backend_required";
/// 实测状态：组件无法识别或报告缺字段，不能伪造数值。
pub const STATUS_UNDETERMINED: &str = "undetermined";
/// 实测状态：输入违反有限性或结构约束。
pub const STATUS_INVALID: &str = "invalid";

/// 干预种类：对虚构模型声明的具名编辑。
pub const INTERVENTION_DECLARATION_EDIT: &str = "declaration_edit";
/// 干预种类：对具体组件运行请求的实测干预。
pub const INTERVENTION_COMPONENT_MEASUREMENT: &str = "component_measurement";
/// 干预种类：当前声明下没有可测量通道，必须补后端 / 表示。
pub const INTERVENTION_BACKEND_REQUIRED: &str = "backend_required";

/// 探针角色：负责出题的挑战载体（虚构模型声明编辑）。
pub const ROLE_CHALLENGE_CARRIER: &str = "challenge_carrier";
/// 探针角色：只提供研究动作与上下文信号的组件测量。
pub const ROLE_CONTEXT: &str = "context";

/// 变体种类：同对象、同一 held-out 量上的竞争假设。
pub const VARIANT_HYPOTHESIS: &str = "hypothesis";
/// 变体种类：不构成竞争假设的测量读数（跨对象或定义性统计）。
pub const VARIANT_MEASUREMENT: &str = "measurement";

/// 载体基线变体的零假设标识：编辑对该指标没有影响。
pub const HYPOTHESIS_NULL_NO_EFFECT: &str = "null_no_effect";

/// 已注册的载体指标白名单（[`virtual_metric`] 能重算的名称）。
const CARRIER_METRICS: [&str; 6] = [
    METRIC_FORMULA_EXACT,
    METRIC_CARRIER_SEPARATION,
    METRIC_FORMULA_ADVANTAGE,
    METRIC_FORMULA_COST,
    METRIC_TRAINING_LOSS_REDUCTION,
    METRIC_ACTIVATION_RANK,
];

/// 允许出现在 `produced_schemas` 的模块导出契约 id。
const PRODUCED_SCHEMA_WHITELIST: [&str; 4] = [
    SCHEMA_EMERGENCE_REPORT,
    SCHEMA_STORAGE_REPORT,
    SCHEMA_SPECIMEN_LAB_REPORT,
    SCHEMA_TOPOLOGY_TRAIN,
];

/// 已注册角色白名单。
const ROLES: [&str; 2] = [ROLE_CHALLENGE_CARRIER, ROLE_CONTEXT];

/// 标本实验室中同一 target 上竞争的两个已注册理论。
const SPECIMEN_COMPETING_THEORIES: [&str; 2] = ["median_upper", "spectral_mean"];

/// 盲点状态：没有错配证据。
pub const BLIND_NONE: &str = "none";
/// 盲点状态：检测到代理与封存 / 目标读数错配。
pub const BLIND_DETECTED: &str = "detected";
/// 盲点状态：缺少成对的代理 / 封存读数，不能判定。
pub const BLIND_INSUFFICIENT: &str = "insufficient_evidence";

/// 允许的五个真实 Atlas 信号域。
pub const FACTOR_DOMAINS: [&str; 5] = [
    "virtual_model",
    "emergence",
    "storage",
    "topology_train",
    "specimen_lab",
];

/// 允许的读数划分标签。
const SPLITS: [&str; 4] = ["sealed", "dev", "train", "unavailable"];

/// 一个具名信号读数；`None` 显式表示未测得，绝不补零。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SignalReading {
    /// 实测值；缺失时为 `None`。
    pub value: Option<f64>,
    /// 状态（[`STATUS_MEASURED`] / [`STATUS_BACKEND_REQUIRED`] / ...，或组件原始状态）。
    pub status: String,
    /// 人读证据：为什么缺失、来自哪份报告。
    pub note: String,
}

/// 一个竞争变体的实测结果。
///
/// `proxy` 是该变体在训练 / 开发面上的代理读数；`sealed` 是封存 / 目标面上的读数。
/// 两者都可能是 `None`，由 `status` 说明原因。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OutcomeReading {
    /// 变体标签（如 `baseline`、`edit:median_rule=median_lower`）。
    pub variant: String,
    /// 该变体使用的指标名。
    pub metric: String,
    /// 变体种类（[`VARIANT_HYPOTHESIS`] / [`VARIANT_MEASUREMENT`]）。
    pub kind: String,
    /// 假设标识；同一对象上的竞争假设必须互不相同。
    pub hypothesis: String,
    /// 代理面读数；未测得为 `None`。
    pub proxy: Option<f64>,
    /// 封存 / 目标面读数；未测得为 `None`。
    pub sealed: Option<f64>,
    /// 读数划分：`sealed` / `dev` / `train` / `unavailable`。
    pub split: String,
    /// 是否为该因子的基线变体。
    pub is_baseline: bool,
    /// 实测状态。
    pub status: String,
    /// 人读证据。
    pub note: String,
}

impl OutcomeReading {
    fn validate(&self) -> Result<(), RsiError> {
        if self.variant.trim().is_empty() {
            return Err(RsiError::Invalid("变体标签不能为空".into()));
        }
        if self.metric.trim().is_empty() {
            return Err(RsiError::Invalid("变体指标名不能为空".into()));
        }
        if !matches!(self.kind.as_str(), VARIANT_HYPOTHESIS | VARIANT_MEASUREMENT) {
            return Err(RsiError::Invalid(format!(
                "变体 `{}` 的种类 `{}` 未注册；允许 {:?}",
                self.variant,
                self.kind,
                [VARIANT_HYPOTHESIS, VARIANT_MEASUREMENT]
            )));
        }
        if self.hypothesis.trim().is_empty() {
            return Err(RsiError::Invalid(format!(
                "变体 `{}` 的 hypothesis 不能为空",
                self.variant
            )));
        }
        if !SPLITS.contains(&self.split.as_str()) {
            return Err(RsiError::Invalid(format!(
                "未知读数划分 `{}`；允许 {:?}",
                self.split, SPLITS
            )));
        }
        if self.status.trim().is_empty() {
            return Err(RsiError::Invalid("变体实测状态不能为空".into()));
        }
        for value in [self.proxy, self.sealed].into_iter().flatten() {
            if !value.is_finite() {
                return Err(RsiError::Invalid(format!(
                    "变体 `{}` 的读数必须有限",
                    self.variant
                )));
            }
        }
        if self.status == STATUS_MEASURED && self.proxy.is_none() && self.sealed.is_none() {
            return Err(RsiError::Invalid(format!(
                "变体 `{}` 标为 measured 却没有任何读数",
                self.variant
            )));
        }
        Ok(())
    }
}

/// 一个待评估的多因子探针候选。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FactorProbe {
    /// 探针稳定身份。
    pub factor_id: String,
    /// 来源域（见 [`FACTOR_DOMAINS`]）。
    pub domain: String,
    /// 角色（[`ROLE_CHALLENGE_CARRIER`] / [`ROLE_CONTEXT`]）。
    pub role: String,
    /// 载体所在的 policy layout 键；上下文因子为空。
    pub layout_key: String,
    /// 目标能力缺口（人读 schema / 能力名，不参与债务匹配）。
    pub target_gap: String,
    /// 对虚构模型声明的具名编辑；上下文探针为空。
    pub edits: BTreeMap<String, String>,
    /// 对具体组件运行请求的实测干预；虚拟模型载体为空。
    pub component_edits: BTreeMap<String, String>,
    /// 观察指标。
    pub metric: String,
    /// 比较符：`gt` / `ge` / `lt` / `le`。
    pub comparator: String,
    /// 观测成本（必须正有限，用于杠杆分母）。
    pub cost: f64,
    /// 该探针的测量实际产出的模块导出契约 id（生产者方向）。
    ///
    /// 只允许引用已导出的 `SCHEMA_*` 常量；模块没有对应常量时留空并在 note 里说明。
    pub produced_schemas: Vec<String>,
    /// 先决条件 schema 列表（探针作为消费者需要的输入）。
    pub prerequisite_schemas: Vec<String>,
    /// 由真实运行结果派生的当前代理分数；未测得为 `None`。
    pub proxy_score: Option<f64>,
    /// 干预种类（[`INTERVENTION_DECLARATION_EDIT`] / ...）。
    pub intervention: String,
    /// 竞争变体的实测结果。
    pub outcomes: Vec<OutcomeReading>,
    /// 人读证据与限制。
    pub note: String,
}

impl FactorProbe {
    fn validate(&self) -> Result<(), RsiError> {
        if self.factor_id.trim().is_empty() {
            return Err(RsiError::Invalid("factor_id 不能为空".into()));
        }
        if !FACTOR_DOMAINS.contains(&self.domain.as_str()) {
            return Err(RsiError::Invalid(format!(
                "未知因子域 `{}`；允许 {:?}",
                self.domain, FACTOR_DOMAINS
            )));
        }
        if self.target_gap.trim().is_empty() {
            return Err(RsiError::Invalid(format!(
                "因子 `{}` 的 target_gap 不能为空",
                self.factor_id
            )));
        }
        if self.metric.trim().is_empty() {
            return Err(RsiError::Invalid(format!(
                "因子 `{}` 的 metric 不能为空",
                self.factor_id
            )));
        }
        normalize_comparator(&self.comparator)?;
        if !(self.cost.is_finite() && self.cost > 0.0) {
            return Err(RsiError::Invalid(format!(
                "因子 `{}` 的观测成本必须是正有限值，得到 {}",
                self.factor_id, self.cost
            )));
        }
        if let Some(proxy) = self.proxy_score {
            if !proxy.is_finite() {
                return Err(RsiError::Invalid(format!(
                    "因子 `{}` 的 proxy_score 必须有限",
                    self.factor_id
                )));
            }
        }
        if !ROLES.contains(&self.role.as_str()) {
            return Err(RsiError::Invalid(format!(
                "因子 `{}` 的角色 `{}` 未注册；允许 {:?}",
                self.factor_id, self.role, ROLES
            )));
        }
        for schema in &self.produced_schemas {
            if schema.trim().is_empty() {
                return Err(RsiError::Invalid(format!(
                    "因子 `{}` 的 produced_schemas 含空契约 id",
                    self.factor_id
                )));
            }
            if !PRODUCED_SCHEMA_WHITELIST.contains(&schema.as_str()) {
                return Err(RsiError::Invalid(format!(
                    "因子 `{}` 的 produced_schemas 引用了未导出的契约 id `{}`；允许 {:?}",
                    self.factor_id, schema, PRODUCED_SCHEMA_WHITELIST
                )));
            }
        }
        for schema in &self.prerequisite_schemas {
            if schema.trim().is_empty() {
                return Err(RsiError::Invalid(format!(
                    "因子 `{}` 的 prerequisite_schemas 含空 schema",
                    self.factor_id
                )));
            }
        }
        match self.intervention.as_str() {
            INTERVENTION_DECLARATION_EDIT => {
                if self.role != ROLE_CHALLENGE_CARRIER {
                    return Err(RsiError::Invalid(format!(
                        "因子 `{}` 是声明编辑，角色必须是 `{ROLE_CHALLENGE_CARRIER}`",
                        self.factor_id
                    )));
                }
                if self.layout_key.trim().is_empty() {
                    return Err(RsiError::Invalid(format!(
                        "载体因子 `{}` 必须有非空 layout_key",
                        self.factor_id
                    )));
                }
                if self.edits.is_empty() {
                    return Err(RsiError::Invalid(format!(
                        "因子 `{}` 声明为声明编辑却没有任何编辑轴",
                        self.factor_id
                    )));
                }
                if !self.component_edits.is_empty() {
                    return Err(RsiError::Invalid(format!(
                        "载体因子 `{}` 不能携带组件测量干预",
                        self.factor_id
                    )));
                }
                if !CARRIER_METRICS.contains(&self.metric.as_str()) {
                    return Err(RsiError::Invalid(format!(
                        "载体因子 `{}` 的指标 `{}` 不是 virtual_metric 已注册指标",
                        self.factor_id, self.metric
                    )));
                }
                let mut baselines = 0usize;
                for outcome in &self.outcomes {
                    if outcome.is_baseline {
                        baselines += 1;
                        if outcome.hypothesis != HYPOTHESIS_NULL_NO_EFFECT {
                            return Err(RsiError::Invalid(format!(
                                "载体因子 `{}` 的基线 hypothesis 必须是 `{HYPOTHESIS_NULL_NO_EFFECT}`",
                                self.factor_id
                            )));
                        }
                    } else if !outcome.hypothesis.starts_with("edit:") {
                        return Err(RsiError::Invalid(format!(
                            "载体因子 `{}` 的编辑变体 hypothesis 必须以 `edit:` 开头",
                            self.factor_id
                        )));
                    }
                }
                if baselines != 1 {
                    return Err(RsiError::Invalid(format!(
                        "载体因子 `{}` 必须恰有一个基线变体，得到 {baselines}",
                        self.factor_id
                    )));
                }
            }
            INTERVENTION_COMPONENT_MEASUREMENT => {
                if self.role != ROLE_CONTEXT {
                    return Err(RsiError::Invalid(format!(
                        "因子 `{}` 是组件测量，角色必须是 `{ROLE_CONTEXT}`",
                        self.factor_id
                    )));
                }
                if !self.layout_key.trim().is_empty() {
                    return Err(RsiError::Invalid(format!(
                        "上下文因子 `{}` 的 layout_key 必须为空",
                        self.factor_id
                    )));
                }
                if self.component_edits.is_empty() {
                    return Err(RsiError::Invalid(format!(
                        "因子 `{}` 声明为组件测量却没有任何组件干预",
                        self.factor_id
                    )));
                }
                if !self.edits.is_empty() {
                    return Err(RsiError::Invalid(format!(
                        "因子 `{}` 是组件测量，不能伪造虚构模型声明编辑",
                        self.factor_id
                    )));
                }
            }
            INTERVENTION_BACKEND_REQUIRED => {
                if self.role != ROLE_CONTEXT {
                    return Err(RsiError::Invalid(format!(
                        "因子 `{}` 没有可测量通道，角色必须是 `{ROLE_CONTEXT}`",
                        self.factor_id
                    )));
                }
                if !self.layout_key.trim().is_empty() {
                    return Err(RsiError::Invalid(format!(
                        "上下文因子 `{}` 的 layout_key 必须为空",
                        self.factor_id
                    )));
                }
                if !self.edits.is_empty() {
                    return Err(RsiError::Invalid(format!(
                        "因子 `{}` 是后端缺失，不能携带声明编辑",
                        self.factor_id
                    )));
                }
            }
            other => {
                return Err(RsiError::Invalid(format!(
                    "因子 `{}` 的干预种类 `{other}` 未注册",
                    self.factor_id
                )));
            }
        }
        for (axis, value) in &self.edits {
            if axis.trim().is_empty() || value.trim().is_empty() {
                return Err(RsiError::Invalid(format!(
                    "因子 `{}` 的编辑轴 / 值不能为空",
                    self.factor_id
                )));
            }
        }
        for (axis, value) in &self.component_edits {
            if axis.trim().is_empty() || value.trim().is_empty() {
                return Err(RsiError::Invalid(format!(
                    "因子 `{}` 的组件干预轴 / 值不能为空",
                    self.factor_id
                )));
            }
        }
        for outcome in &self.outcomes {
            outcome.validate()?;
        }
        Ok(())
    }
}

/// 一条因子审计记录：把评分拆成分项与实测代理/封存增量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FactorAuditRecord {
    /// 对应探针身份。
    pub factor_id: String,
    /// 该记录所属轮次；旧记录缺省为 0。
    #[serde(default)]
    pub round: u32,
    /// 被选中时的角色；未选中为 `None`。
    #[serde(default)]
    pub selected_as: Option<String>,
    /// 信息增益（竞争假设封存读数分歧 × policy 质量）。
    pub information_gain: f64,
    /// 信息增益状态：`measured` / `identical_outcomes` /
    /// `insufficient_competing_hypotheses` / `policy_absent`。
    pub information_gain_status: String,
    /// 信息增益证据（变体数、标准差、policy 质量）。
    pub information_gain_evidence: String,
    /// 债务杠杆（满足前置的下游加权深度 / 正有限观测成本）。
    pub debt_leverage: f64,
    /// 债务杠杆证据（匹配的提案与深度）。
    pub debt_leverage_evidence: String,
    /// 代理伤害惩罚（历史 / 当次代理与封存错配）。
    pub proxy_harm_penalty: f64,
    /// F3 校准对本因子的独立评分贡献。
    #[serde(default)]
    pub calibration_contribution: f64,
    /// 合成分 = 信息增益 + 债务杠杆 − 代理伤害惩罚 + 校准贡献。
    pub total_score: f64,
    /// 当次实测代理增量；无成对读数为 `None`。
    pub measured_proxy_delta: Option<f64>,
    /// 当次实测封存增量；无成对读数为 `None`。
    pub measured_sealed_delta: Option<f64>,
    /// 当次代理最优变体；无成对读数为 `None`。
    pub argmax_proxy: Option<String>,
    /// 当次封存最优变体；无成对读数为 `None`。
    pub argmax_sealed: Option<String>,
    /// 是否检测到代理 / 封存错配。
    pub blind_spot_detected: bool,
    /// 盲点状态（[`BLIND_NONE`] / [`BLIND_DETECTED`] / [`BLIND_INSUFFICIENT`]）。
    pub blind_spot_status: String,
    /// 盲点证据（增量方向、argmax 与历史记录）。
    pub blind_spot_evidence: String,
}

/// 一轮研究选择的结果：出题载体、自适应挑战、上下文信号与池级摘要。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResearchSelection {
    /// 负责出题的挑战载体。
    pub carrier: FactorProbe,
    /// 由载体实测基线 / 编辑响应派生的样本外可证伪挑战。
    pub challenge: ChallengeProposal,
    /// 本轮选中的上下文因子；没有正分上下文时为 `None`。
    pub context: Option<FactorProbe>,
    /// 池级选择摘要与完整审计轨迹。
    pub summary: FactorPoolSummary,
}

/// 池级选择摘要：选中因子、分项评分与完整审计轨迹。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FactorPoolSummary {
    /// 参与评估的探针数。
    pub probes_considered: usize,
    /// 选中的载体因子身份。
    pub selected_factor_id: String,
    /// 本轮选中的上下文因子身份；没有正分上下文时为 `None`。
    pub context_factor_id: Option<String>,
    /// 选择规则的一句话说明。
    pub selection_rule: String,
    /// 选中载体的信息增益。
    pub information_gain: f64,
    /// 选中载体的债务杠杆。
    pub debt_leverage: f64,
    /// 选中载体的代理伤害惩罚。
    pub proxy_harm_penalty: f64,
    /// 选中载体的校准贡献。
    #[serde(default)]
    pub calibration_contribution: f64,
    /// 盲点证据：无错配时为 `none`；证据不足时显式列出。
    pub blind_spot_evidence: String,
    /// 挑战范围：恒为 `declaration_edit`（只有载体出题）。
    pub challenge_scope: String,
    /// 挑战阈值来源（被选中载体自己的基线 / 编辑响应）。
    pub challenge_evidence: String,
    /// 实际命中校准提示并改变评分的探针数。
    #[serde(default)]
    pub probes_steered: usize,
    /// 各探针的多因子信号（稳定键 → 具名读数）。
    pub multi_factor_signals: BTreeMap<String, SignalReading>,
    /// 逐探针审计轨迹（按 factor_id 稳定排序）。
    pub audit_trail: Vec<FactorAuditRecord>,
}

fn measured_signal(value: f64, note: impl Into<String>) -> Result<SignalReading, RsiError> {
    if !value.is_finite() {
        return Err(RsiError::Invalid(format!("信号读数必须有限，得到 {value}")));
    }
    Ok(SignalReading {
        value: Some(value),
        status: STATUS_MEASURED.into(),
        note: note.into(),
    })
}

fn absent_signal(status: &str, note: impl Into<String>) -> SignalReading {
    SignalReading {
        value: None,
        status: status.into(),
        note: note.into(),
    }
}

fn option_signal(
    value: Option<f64>,
    missing_status: &str,
    note: impl Into<String>,
) -> Result<SignalReading, RsiError> {
    match value {
        Some(value) => measured_signal(value, note),
        None => Ok(absent_signal(missing_status, note)),
    }
}

fn normalize_comparator(comparator: &str) -> Result<String, RsiError> {
    match comparator {
        "gt" | "ge" | "lt" | "le" => Ok(comparator.to_string()),
        other => Err(RsiError::Invalid(format!("未知比较符 `{other}`"))),
    }
}

fn is_direction_up(comparator: &str) -> bool {
    matches!(comparator, "gt" | "ge")
}

fn policy_mass(policy: &Policy) -> Result<Option<f64>, RsiError> {
    let mut total = 0.0;
    let mut seen = false;
    for value in policy
        .layout_weights
        .values()
        .chain(policy.instrument_utility.values())
    {
        if !value.is_finite() {
            return Err(RsiError::Invalid("policy 权重必须有限".into()));
        }
        seen = true;
        total += value.abs();
    }
    if !seen {
        return Ok(None);
    }
    if total == 0.0 {
        return Ok(Some(0.0));
    }
    if !total.is_finite() {
        return Err(RsiError::Invalid("policy 权重和必须有限".into()));
    }
    Ok(Some(total / (1.0 + total)))
}

/// 信息增益的具名结果。
struct InfoGain {
    value: f64,
    status: String,
    evidence: String,
}

fn information_gain(probe: &FactorProbe, policy: &Policy) -> Result<InfoGain, RsiError> {
    let mut values = Vec::new();
    let mut hypotheses = BTreeSet::new();
    let mut skipped: Vec<String> = Vec::new();
    for outcome in &probe.outcomes {
        if outcome.kind != VARIANT_HYPOTHESIS {
            skipped.push(format!("{}（{}）", outcome.variant, VARIANT_MEASUREMENT));
            continue;
        }
        if outcome.status != STATUS_MEASURED {
            skipped.push(format!("{}（{}）", outcome.variant, outcome.status));
            continue;
        }
        match outcome.sealed {
            Some(value) => {
                if !value.is_finite() {
                    return Err(RsiError::Invalid(format!(
                        "因子 `{}` 的竞争读数必须有限",
                        probe.factor_id
                    )));
                }
                values.push(value);
                hypotheses.insert(outcome.hypothesis.clone());
            }
            None => {
                return Err(RsiError::Invalid(format!(
                    "因子 `{}` 的变体 `{}` 标为 measured 却缺 sealed 读数",
                    probe.factor_id, outcome.variant
                )));
            }
        }
    }
    if values.len() < 2 || hypotheses.len() < 2 {
        return Ok(InfoGain {
            value: 0.0,
            status: "insufficient_competing_hypotheses".into(),
            evidence: format!(
                "只有 {} 个有限封存读数、{} 个不同 hypothesis，不足以估计同对象竞争分歧{}",
                values.len(),
                hypotheses.len(),
                if skipped.is_empty() {
                    String::new()
                } else {
                    format!("；未计入：{}", skipped.join("，"))
                }
            ),
        });
    }
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    if !mean.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的竞争读数均值非有限",
            probe.factor_id
        )));
    }
    let variance = values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / count;
    let std = variance.sqrt();
    if !std.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的竞争读数方差非有限",
            probe.factor_id
        )));
    }
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == min {
        return Ok(InfoGain {
            value: 0.0,
            status: "identical_outcomes".into(),
            evidence: format!("{} 个竞争变体的封存读数完全相同（{min:.6}）", values.len()),
        });
    }
    let mass = match policy_mass(policy)? {
        Some(mass) => mass,
        None => {
            return Ok(InfoGain {
                value: 0.0,
                status: "policy_absent".into(),
                evidence: "policy 没有任何权重条目，信息增益无法加权".into(),
            });
        }
    };
    let scale = 1.0 + mean.abs();
    if !scale.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的分歧尺度非有限",
            probe.factor_id
        )));
    }
    let normalized = std / (std + scale);
    let value = normalized * mass;
    if !value.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的信息增益非有限",
            probe.factor_id
        )));
    }
    Ok(InfoGain {
        value,
        status: STATUS_MEASURED.into(),
        evidence: format!(
            "{} 个竞争假设封存读数的标准差 {std:.6}（尺度 {scale:.6}），policy 质量 {mass:.6}；hypothesis={:?}",
            values.len(),
            hypotheses
        ),
    })
}

fn downstream_depth(
    schema: &str,
    proposals: &[CapabilityProposal],
    budget: usize,
    visiting: &mut BTreeSet<String>,
) -> usize {
    if budget == 0 || !visiting.insert(schema.to_string()) {
        return 0;
    }
    let mut depth = 0;
    for proposal in proposals {
        if proposal.missing_inputs.iter().any(|item| item == schema) {
            let child = downstream_depth(&proposal.target_schema, proposals, budget - 1, visiting);
            depth = depth.max(1 + child);
        }
    }
    visiting.remove(schema);
    depth
}

fn ticket_is_open(ledger: &DebtLedger, ticket_id: &str) -> Result<bool, RsiError> {
    match ledger.tickets.iter().find(|ticket| ticket.id == ticket_id) {
        Some(ticket) => Ok(ticket.status == STATUS_OPEN),
        None => Err(RsiError::Invalid(format!(
            "提案引用的工单 `{ticket_id}` 不在台账里，无法判定是否开放"
        ))),
    }
}

fn debt_leverage(
    probe: &FactorProbe,
    ledger: &DebtLedger,
    proposals: &RsiProposals,
) -> Result<(f64, String), RsiError> {
    if !(probe.cost.is_finite() && probe.cost > 0.0) {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的观测成本必须是正有限值，得到 {}",
            probe.factor_id, probe.cost
        )));
    }
    let budget = proposals.proposals.len().max(1);
    let mut weighted_depth = 0.0;
    let mut matched: Vec<String> = Vec::new();
    for proposal in &proposals.proposals {
        if proposal.target_schema.trim().is_empty() {
            return Err(RsiError::Invalid(format!(
                "提案 `{}` 的 target_schema 为空",
                proposal.ticket_id
            )));
        }
        if proposal
            .missing_inputs
            .iter()
            .any(|schema| schema.trim().is_empty())
        {
            return Err(RsiError::Invalid(format!(
                "提案 `{}` 的 missing_inputs 含空 schema",
                proposal.ticket_id
            )));
        }
        if !ticket_is_open(ledger, &proposal.ticket_id)? {
            continue;
        }
        let supplies_missing = proposal
            .missing_inputs
            .iter()
            .any(|schema| probe.produced_schemas.iter().any(|item| item == schema));
        let consumes_target = probe
            .prerequisite_schemas
            .iter()
            .any(|schema| schema == &proposal.target_schema);
        let depth = if supplies_missing {
            let mut visiting = BTreeSet::new();
            1 + downstream_depth(
                &proposal.target_schema,
                &proposals.proposals,
                budget,
                &mut visiting,
            )
        } else if consumes_target {
            let mut visiting = BTreeSet::new();
            1 + downstream_depth(
                &proposal.target_schema,
                &proposals.proposals,
                budget,
                &mut visiting,
            )
        } else {
            continue;
        };
        let weight = proposal.unlocks as f64 + 1.0;
        if !weight.is_finite() {
            return Err(RsiError::Invalid(format!(
                "提案 `{}` 的解锁权重非有限",
                proposal.ticket_id
            )));
        }
        weighted_depth += weight * depth as f64;
        matched.push(format!(
            "{}（unlocks={}，深度={}，方向={}）",
            proposal.ticket_id,
            proposal.unlocks,
            depth,
            if supplies_missing {
                "探针生产"
            } else {
                "提案是探针前置生产者"
            }
        ));
    }
    if !weighted_depth.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的下游加权深度非有限",
            probe.factor_id
        )));
    }
    let value = weighted_depth / probe.cost;
    if !value.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的债务杠杆非有限",
            probe.factor_id
        )));
    }
    let evidence = if matched.is_empty() {
        "没有匹配的开放提案".to_string()
    } else {
        format!(
            "满足前置的下游加权深度 {weighted_depth:.6}，匹配 {}；观测成本 {:.6}",
            matched.join("；"),
            probe.cost
        )
    };
    Ok((value, evidence))
}

struct BlindSpotAnalysis {
    proxy_delta: Option<f64>,
    sealed_delta: Option<f64>,
    argmax_proxy: Option<String>,
    argmax_sealed: Option<String>,
    penalty: f64,
    detected: bool,
    status: String,
    evidence: String,
}

fn best_variant(
    outcomes: &[&OutcomeReading],
    field: impl Fn(&OutcomeReading) -> Option<f64>,
    comparator: &str,
) -> Result<Option<String>, RsiError> {
    let mut best: Option<(f64, String)> = None;
    for outcome in outcomes {
        let Some(value) = field(outcome) else {
            continue;
        };
        if !value.is_finite() {
            return Err(RsiError::Invalid(format!(
                "变体 `{}` 的盲点读数必须有限",
                outcome.variant
            )));
        }
        match &best {
            None => best = Some((value, outcome.variant.clone())),
            Some((best_value, best_variant)) => {
                let better = if is_direction_up(comparator) {
                    value > *best_value
                } else {
                    value < *best_value
                };
                let tie = value == *best_value;
                if better || (tie && outcome.variant < *best_variant) {
                    best = Some((value, outcome.variant.clone()));
                }
            }
        }
    }
    Ok(best.map(|(_, variant)| variant))
}

fn directional_delta(best: Option<f64>, baseline: Option<f64>, comparator: &str) -> Option<f64> {
    match (best, baseline) {
        (Some(best), Some(baseline)) => {
            let delta = if is_direction_up(comparator) {
                best - baseline
            } else {
                baseline - best
            };
            delta.is_finite().then_some(delta)
        }
        _ => None,
    }
}

fn best_value(
    outcomes: &[&OutcomeReading],
    field: impl Fn(&OutcomeReading) -> Option<f64>,
    comparator: &str,
) -> Option<f64> {
    let mut best: Option<f64> = None;
    for outcome in outcomes {
        if let Some(value) = field(outcome) {
            if !value.is_finite() {
                continue;
            }
            best = Some(match best {
                None => value,
                Some(current) => {
                    let better = if is_direction_up(comparator) {
                        value > current
                    } else {
                        value < current
                    };
                    if better {
                        value
                    } else {
                        current
                    }
                }
            });
        }
    }
    best
}

fn blind_spot_analysis(
    probe: &FactorProbe,
    history: &[FactorAuditRecord],
) -> Result<BlindSpotAnalysis, RsiError> {
    let comparator = normalize_comparator(&probe.comparator)?;
    let paired: Vec<&OutcomeReading> = probe
        .outcomes
        .iter()
        .filter(|outcome| {
            outcome.status == STATUS_MEASURED
                && outcome.split == "sealed"
                && outcome.proxy.is_some()
                && outcome.sealed.is_some()
        })
        .collect();
    let baseline = paired.iter().copied().find(|outcome| outcome.is_baseline);
    let edited: Vec<&OutcomeReading> = paired
        .iter()
        .copied()
        .filter(|outcome| !outcome.is_baseline)
        .collect();

    let mut detail: Vec<String> = Vec::new();
    let mut current_detected = false;
    let mut current_insufficient = false;
    let (proxy_delta, sealed_delta, argmax_proxy, argmax_sealed) = if let Some(baseline) = baseline
    {
        if edited.is_empty() {
            current_insufficient = true;
            detail.push("当前测量只有基线，没有编辑变体".into());
            (None, None, None, None)
        } else {
            let best_edited_proxy = best_value(&edited, |outcome| outcome.proxy, &comparator);
            let best_edited_sealed = best_value(&edited, |outcome| outcome.sealed, &comparator);
            let proxy_delta = directional_delta(best_edited_proxy, baseline.proxy, &comparator);
            let sealed_delta = directional_delta(best_edited_sealed, baseline.sealed, &comparator);
            let argmax_proxy = best_variant(&paired, |outcome| outcome.proxy, &comparator)?;
            let argmax_sealed = best_variant(&paired, |outcome| outcome.sealed, &comparator)?;
            let delta_blind = matches!(
                (proxy_delta, sealed_delta),
                (Some(proxy), Some(sealed)) if proxy > 0.0 && sealed <= 0.0
            );
            let argmax_blind = match (&argmax_proxy, &argmax_sealed) {
                (Some(proxy), Some(sealed)) => proxy != sealed,
                _ => false,
            };
            current_detected = delta_blind || argmax_blind;
            if let (Some(proxy), Some(sealed)) = (proxy_delta, sealed_delta) {
                if delta_blind {
                    detail.push(format!(
                        "当次代理增量 {proxy:.6} > 0 而封存增量 {sealed:.6} ≤ 0"
                    ));
                }
            }
            if argmax_blind {
                detail.push(format!(
                    "当次 argmax_proxy={} 与 argmax_sealed={} 不一致",
                    argmax_proxy.as_deref().unwrap_or("?"),
                    argmax_sealed.as_deref().unwrap_or("?")
                ));
            }
            (proxy_delta, sealed_delta, argmax_proxy, argmax_sealed)
        }
    } else {
        current_insufficient = true;
        detail.push(format!(
            "当前测量缺少成对的 sealed 代理/封存读数（outcomes={}）",
            probe.outcomes.len()
        ));
        (None, None, None, None)
    };

    let mut prior_penalty = 0.0;
    let mut prior_detected = false;
    let mut prior_insufficient = false;
    for record in history
        .iter()
        .filter(|record| record.factor_id == probe.factor_id)
    {
        let delta_blind = matches!(
            (record.measured_proxy_delta, record.measured_sealed_delta),
            (Some(proxy), Some(sealed)) if proxy > 0.0 && sealed <= 0.0
        );
        let argmax_blind = match (&record.argmax_proxy, &record.argmax_sealed) {
            (Some(proxy), Some(sealed)) => proxy != sealed,
            _ => false,
        };
        let flagged = record.blind_spot_status == BLIND_DETECTED || delta_blind || argmax_blind;
        if flagged {
            prior_detected = true;
            let magnitude = match record.measured_proxy_delta {
                Some(delta) if delta.is_finite() && delta.abs() > 0.0 => delta.abs(),
                _ => 1.0,
            };
            prior_penalty += magnitude;
            detail.push(format!(
                "历史 {}：代理增量 {:?}，封存增量 {:?}，argmax_proxy={}，argmax_sealed={}",
                record.factor_id,
                record.measured_proxy_delta,
                record.measured_sealed_delta,
                record.argmax_proxy.as_deref().unwrap_or("-"),
                record.argmax_sealed.as_deref().unwrap_or("-")
            ));
        } else if record.blind_spot_status == BLIND_INSUFFICIENT {
            prior_insufficient = true;
            detail.push(format!("历史 {}：盲点证据不足", record.factor_id));
        }
    }

    let current_penalty = if current_detected {
        proxy_delta
            .filter(|value| *value > 0.0)
            .map(f64::abs)
            .unwrap_or(1.0)
    } else {
        0.0
    };
    let penalty = prior_penalty + current_penalty;
    if !penalty.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的代理伤害惩罚非有限",
            probe.factor_id
        )));
    }

    let detected = current_detected || prior_detected;
    let status = if detected {
        BLIND_DETECTED
    } else if current_insufficient || prior_insufficient {
        BLIND_INSUFFICIENT
    } else {
        BLIND_NONE
    };
    let evidence = if detail.is_empty() {
        "代理与封存的最优变体一致，且无错配增量".to_string()
    } else {
        detail.join("；")
    };
    Ok(BlindSpotAnalysis {
        proxy_delta,
        sealed_delta,
        argmax_proxy,
        argmax_sealed,
        penalty,
        detected,
        status: status.into(),
        evidence,
    })
}

fn arbitration_error(prediction: Answer, truth: Answer) -> (Option<f64>, String, String) {
    match (prediction, truth) {
        (Answer::Value(predicted), Answer::Value(actual))
            if predicted.is_finite() && actual.is_finite() =>
        {
            let error = (predicted - actual).abs();
            if error.is_finite() {
                (
                    Some(error),
                    STATUS_MEASURED.into(),
                    format!("理论预报 {predicted}，sealed 真值 {actual}，绝对误差 {error}"),
                )
            } else {
                (
                    None,
                    STATUS_INVALID.into(),
                    format!("理论预报 {predicted} 与真值 {actual} 的误差非有限"),
                )
            }
        }
        (Answer::Value(_), _) => (
            None,
            STATUS_UNDETERMINED.into(),
            "sealed 题面真值不可判定，不能裁决理论".into(),
        ),
        (Answer::Unidentifiable, _) => (
            None,
            STATUS_UNDETERMINED.into(),
            "理论预报为不可识别，不能参与裁决".into(),
        ),
        (Answer::Abstain, _) => (
            None,
            STATUS_UNDETERMINED.into(),
            "理论预报为弃答，不能参与裁决".into(),
        ),
    }
}

struct MetricReading {
    value: Option<f64>,
    status: String,
    note: String,
}

fn virtual_metric_reading(
    observation: &VirtualModelObservation,
    metric: &str,
) -> Result<MetricReading, RsiError> {
    let arms = &observation.substrate.arms;
    let in_grammar = arms
        .iter()
        .filter(|arm| arm.family.starts_with("in_grammar:"))
        .count();
    if arms.is_empty() {
        return Ok(MetricReading {
            value: None,
            status: STATUS_UNDETERMINED.into(),
            note: "substrate 报告没有任何 arm".into(),
        });
    }
    if matches!(metric, METRIC_FORMULA_EXACT | METRIC_FORMULA_ADVANTAGE) && in_grammar == 0 {
        return Ok(MetricReading {
            value: None,
            status: STATUS_UNDETERMINED.into(),
            note: "substrate 报告没有 in_grammar arm".into(),
        });
    }
    match metric {
        METRIC_TRAINING_LOSS_REDUCTION => {
            if observation.certificate.representation.is_none() {
                return Ok(MetricReading {
                    value: None,
                    status: STATUS_BACKEND_REQUIRED.into(),
                    note: "该指标需要 trained_representation".into(),
                });
            }
        }
        METRIC_ACTIVATION_RANK => {
            let available = observation
                .certificate
                .representation
                .as_ref()
                .and_then(|certificate| certificate.activation_participation_ratio)
                .is_some();
            if !available {
                return Ok(MetricReading {
                    value: None,
                    status: STATUS_BACKEND_REQUIRED.into(),
                    note: "激活谱参与比不可计算".into(),
                });
            }
        }
        _ => {}
    }
    let value = virtual_metric(observation, metric)?;
    if !value.is_finite() {
        return Err(RsiError::Invalid(format!("指标 `{metric}` 返回非有限值")));
    }
    Ok(MetricReading {
        value: Some(value),
        status: STATUS_MEASURED.into(),
        note: format!("virtual_metric({metric}) = {value:.6}"),
    })
}

fn virtual_proxy(observation: &VirtualModelObservation, metric: &str) -> Option<f64> {
    match metric {
        METRIC_TRAINING_LOSS_REDUCTION | METRIC_ACTIVATION_RANK => observation
            .certificate
            .representation
            .as_ref()
            .map(|certificate| certificate.final_accuracy),
        _ => {
            let mut total = 0.0;
            let mut count = 0usize;
            for arm in &observation.substrate.arms {
                if arm.family.starts_with("in_grammar:") {
                    total += if arm.formula.train_exact { 1.0 } else { 0.0 };
                    count += 1;
                }
            }
            if count == 0 {
                None
            } else {
                Some(total / count as f64)
            }
        }
    }
}

fn virtual_split(metric: &str) -> &'static str {
    match metric {
        METRIC_TRAINING_LOSS_REDUCTION | METRIC_ACTIVATION_RANK => "train",
        _ => "sealed",
    }
}

fn edit_label(edits: &BTreeMap<String, String>) -> String {
    edits
        .iter()
        .map(|(axis, value)| format!("{axis}={value}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn build_virtual_probe(
    factor_id: &str,
    layout_key: &str,
    target_gap: &str,
    edits: BTreeMap<String, String>,
    metric: &str,
    comparator: &str,
    cost: f64,
    baseline_observation: &VirtualModelObservation,
    model: &VirtualModelSpec,
    seed: u64,
) -> Result<FactorProbe, RsiError> {
    normalize_comparator(comparator)?;
    if edits.is_empty() {
        return Err(RsiError::Invalid(format!(
            "虚拟模型因子 `{factor_id}` 没有编辑轴"
        )));
    }
    let edited_spec = model.apply(&edits)?;
    if edited_spec.digest() == model.digest() {
        return Err(RsiError::Invalid(format!(
            "虚拟模型因子 `{factor_id}` 的编辑没有改变声明（no-op）"
        )));
    }
    let edited_observation = observe_virtual_model(&edited_spec, seed)?;
    if !edited_observation
        .certificate
        .substrate_violations
        .is_empty()
    {
        return Err(RsiError::Invalid(format!(
            "因子 `{factor_id}` 的编辑后 substrate 自检存在违例：{}",
            edited_observation
                .certificate
                .substrate_violations
                .join("；")
        )));
    }
    let baseline_reading = virtual_metric_reading(baseline_observation, metric)?;
    let edited_reading = virtual_metric_reading(&edited_observation, metric)?;
    let baseline_proxy = virtual_proxy(baseline_observation, metric);
    let edited_proxy = virtual_proxy(&edited_observation, metric);
    let split = virtual_split(metric);
    let edit_hypothesis = format!("edit:{}", edit_label(&edits));
    let outcomes = vec![
        OutcomeReading {
            variant: "baseline".into(),
            metric: metric.into(),
            kind: VARIANT_HYPOTHESIS.into(),
            hypothesis: HYPOTHESIS_NULL_NO_EFFECT.into(),
            proxy: baseline_proxy,
            sealed: baseline_reading.value,
            split: split.into(),
            is_baseline: true,
            status: baseline_reading.status,
            note: baseline_reading.note,
        },
        OutcomeReading {
            variant: format!("edit:{}", edit_label(&edits)),
            metric: metric.into(),
            kind: VARIANT_HYPOTHESIS.into(),
            hypothesis: edit_hypothesis,
            proxy: edited_proxy,
            sealed: edited_reading.value,
            split: split.into(),
            is_baseline: false,
            status: edited_reading.status,
            note: edited_reading.note,
        },
    ];
    let proxy_score = baseline_proxy.or(edited_proxy);
    Ok(FactorProbe {
        factor_id: factor_id.into(),
        domain: "virtual_model".into(),
        role: ROLE_CHALLENGE_CARRIER.into(),
        layout_key: layout_key.into(),
        target_gap: target_gap.into(),
        edits,
        component_edits: BTreeMap::new(),
        metric: metric.into(),
        comparator: comparator.into(),
        cost,
        produced_schemas: Vec::new(),
        prerequisite_schemas: Vec::new(),
        proxy_score,
        intervention: INTERVENTION_DECLARATION_EDIT.into(),
        outcomes,
        note: format!(
            "同一 seed 下基线 / 编辑实测；metric={metric}，split={split}；virtual_model 未导出观测 / 证书契约常量，produced_schemas 留空"
        ),
    })
}

fn backend_required_probe(
    factor_id: &str,
    target_gap: &str,
    metric: &str,
    comparator: &str,
    cost: f64,
    note: String,
) -> Result<FactorProbe, RsiError> {
    normalize_comparator(comparator)?;
    Ok(FactorProbe {
        factor_id: factor_id.into(),
        domain: "virtual_model".into(),
        role: ROLE_CONTEXT.into(),
        layout_key: String::new(),
        target_gap: target_gap.into(),
        edits: BTreeMap::new(),
        component_edits: BTreeMap::new(),
        metric: metric.into(),
        comparator: comparator.into(),
        cost,
        produced_schemas: Vec::new(),
        prerequisite_schemas: Vec::new(),
        proxy_score: None,
        intervention: INTERVENTION_BACKEND_REQUIRED.into(),
        outcomes: Vec::new(),
        note,
    })
}

fn insert_outcome_signals(
    prefix: &str,
    outcomes: &[OutcomeReading],
    signals: &mut BTreeMap<String, SignalReading>,
) -> Result<(), RsiError> {
    for outcome in outcomes {
        let proxy_key = format!("{prefix}.{}.proxy", outcome.variant);
        signals.insert(
            proxy_key,
            option_signal(
                outcome.proxy,
                &outcome.status,
                format!("{}；变体 `{}` 代理面", outcome.note, outcome.variant),
            )?,
        );
        let sealed_key = format!("{prefix}.{}.sealed", outcome.variant);
        signals.insert(
            sealed_key,
            option_signal(
                outcome.sealed,
                &outcome.status,
                format!("{}；变体 `{}` 封存面", outcome.note, outcome.variant),
            )?,
        );
    }
    Ok(())
}

/// 从虚构模型校准中提取脆弱点提示。用于下一轮因子选择的优先级调整。
///
/// 返回 `(脆弱维度, 权重增益)`，其中权重增益表示该维度应获得的相对优先级提升。
/// 若无先验校准数据，返回空。
fn extract_calibration_hints(
    model: &VirtualModelSpec,
    history: &[FactorAuditRecord],
) -> Result<Vec<(String, f64)>, RsiError> {
    let mut hints = Vec::new();

    // 若为 F3 校准模型，从安慰剂维度推导脆弱点
    if model.role == ROLE_F3_CALIBRATION && !model.placebo_axes.is_empty() {
        // V1（布线级）脆弱 → median_rule 相关轴容易误判
        // V2（权重级）脆弱 → sim.steps（训练通道）容易误判
        for axis in &model.placebo_axes {
            if axis.kind == "structural_zero" {
                hints.push(("virtual_model.role_calibration".into(), 0.3));
                hints.push(("virtual_model.median_rule".into(), 0.2));
            } else if axis.kind == "weight_zero" {
                hints.push(("virtual_model.sim_steps".into(), 0.4));
            } else if axis.kind == "resolution_bounded" {
                hints.push(("virtual_model.dynamic.hidden".into(), 0.2));
                hints.push(("virtual_model.dynamic.sim_steps".into(), 0.2));
            }
        }
    }

    // 从历史盲点记录中学习：被检测到代理伤害的维度应减权
    let mut blind_factors = BTreeMap::new();
    for record in history {
        if record.blind_spot_detected {
            *blind_factors.entry(record.factor_id.clone()).or_insert(0.0) +=
                record.proxy_harm_penalty;
        }
    }
    for (factor_id, harm) in blind_factors {
        hints.push((factor_id, -harm.min(1.0)));
    }

    let mut merged = BTreeMap::new();
    for (factor_id, contribution) in hints {
        *merged.entry(factor_id).or_insert(0.0) += contribution;
    }
    Ok(merged.into_iter().collect())
}

/// 汇聚五条真实 Atlas 信号，产出候选探针池与具名信号表。
///
/// 五条信号分别来自：虚构模型声明的四个独立干预轴（`median_rule`、`family+width`、
/// `spectral_spread`、`sim.steps`，均为出题载体）；[`crate::rsi::emergence`] 同一族
/// 同一指标上的被选定律与常数零模型；[`crate::rsi::storage`] 同一张量上的两个压缩方案；
/// [`crate::rsi::topology_train`] 同一架构上的两个学习率；[`crate::rsi::specimen_lab`]
/// 同一 target 上由 sealed 题面真值裁决的两个竞争理论。后四类只作为上下文信号。
/// 所有运行都由 `seed` 确定性派生，矩阵规模受限（≤5×5）。缺失字段以 `None` +
/// 具名状态保留，不补零。
pub fn gather_factor_probes(
    seed: u64,
    model: &VirtualModelSpec,
    ledger: &DebtLedger,
    proposals: &RsiProposals,
    policy: &Policy,
    history: &[FactorAuditRecord],
) -> Result<(Vec<FactorProbe>, BTreeMap<String, SignalReading>), RsiError> {
    let mut probes: Vec<FactorProbe> = Vec::new();
    let mut signals: BTreeMap<String, SignalReading> = BTreeMap::new();

    // (a) 虚构模型：先物化一次基线，再为四个轴各构造一个真正改变声明的编辑。
    {
        let baseline = observe_virtual_model(model, seed)?;
        if !baseline.certificate.substrate_violations.is_empty() {
            return Err(RsiError::Invalid(format!(
                "虚构模型基线 substrate 自检存在违例：{}",
                baseline.certificate.substrate_violations.join("；")
            )));
        }

        // median_rule：换成另一个已注册口径。
        let current_rule = model.substrate.median_rule.as_str();
        let edited_rule = if current_rule == MEDIAN_LOWER {
            MEDIAN_UPPER
        } else {
            MEDIAN_LOWER
        };
        let mut median_edits = BTreeMap::new();
        median_edits.insert("median_rule".into(), edited_rule.into());
        let median_probe = build_virtual_probe(
            "virtual_model.median_rule",
            "semantic_median",
            "virtual_model.median_rule_exact",
            median_edits,
            METRIC_FORMULA_EXACT,
            "gt",
            1.0 + (model.substrate.train_n + model.substrate.sealed_n) as f64,
            &baseline,
            model,
            seed,
        )?;
        insert_outcome_signals(
            "virtual_model.median_rule",
            &median_probe.outcomes,
            &mut signals,
        )?;
        probes.push(median_probe);

        // family+width：dense → block（宽度必须 "none"），否则 block → dense（声明宽度）。
        let mut family_edits = BTreeMap::new();
        if model.substrate.family == FAMILY_DENSE {
            family_edits.insert("family".into(), FAMILY_BLOCK.into());
            family_edits.insert("width".into(), "none".into());
        } else {
            family_edits.insert("family".into(), FAMILY_DENSE.into());
            family_edits.insert(
                "width".into(),
                model.substrate.width.unwrap_or(4).to_string(),
            );
        }
        let family_probe = build_virtual_probe(
            "virtual_model.family_width",
            "spectral_structure",
            "virtual_model.family_width_advantage",
            family_edits,
            METRIC_FORMULA_ADVANTAGE,
            "gt",
            1.0 + model.substrate.width.unwrap_or(4) as f64,
            &baseline,
            model,
            seed,
        )?;
        insert_outcome_signals(
            "virtual_model.family_width",
            &family_probe.outcomes,
            &mut signals,
        )?;
        probes.push(family_probe);

        // spectral_spread：只在 dense 族有测量通道；block 族显式留 backend_required。
        if model.substrate.family == FAMILY_DENSE {
            if !model.substrate.spectral_spread.is_finite() {
                return Err(RsiError::Invalid(
                    "spectral_spread 必须有限才能构造因子".into(),
                ));
            }
            let edited_spread = model.substrate.spectral_spread + 0.5;
            let mut spread_edits = BTreeMap::new();
            spread_edits.insert("spectral_spread".into(), edited_spread.to_string());
            let spread_probe = build_virtual_probe(
                "virtual_model.spectral_spread",
                "spectral_structure",
                "virtual_model.spectral_spread_advantage",
                spread_edits,
                METRIC_FORMULA_ADVANTAGE,
                "gt",
                1.0 + (model.substrate.train_n + model.substrate.sealed_n) as f64,
                &baseline,
                model,
                seed,
            )?;
            insert_outcome_signals(
                "virtual_model.spectral_spread",
                &spread_probe.outcomes,
                &mut signals,
            )?;
            probes.push(spread_probe);
        } else {
            let probe = backend_required_probe(
                "virtual_model.spectral_spread",
                "virtual_model.spectral_spread_advantage",
                METRIC_FORMULA_ADVANTAGE,
                "gt",
                1.0 + (model.substrate.train_n + model.substrate.sealed_n) as f64,
                "block 族忽略 spectral_spread；该因子在当前声明上没有测量通道".into(),
            )?;
            signals.insert(
                "virtual_model.spectral_spread.status".into(),
                absent_signal(
                    STATUS_BACKEND_REQUIRED,
                    "block 族忽略 spectral_spread，需要 dense 声明才能测量",
                ),
            );
            probes.push(probe);
        }

        // sim.steps：需要 trained_representation；缺席时显式 backend_required。
        match &model.trained_representation {
            Some(config) => {
                let steps = config.steps;
                let edited_steps = if steps == 0 {
                    1
                } else if steps < 8 {
                    steps + 1
                } else {
                    steps - 1
                };
                let mut step_edits = BTreeMap::new();
                step_edits.insert("sim.steps".into(), edited_steps.to_string());
                let step_probe = build_virtual_probe(
                    "virtual_model.sim_steps",
                    "nonlinear_representation",
                    "virtual_model.sim_steps_loss_reduction",
                    step_edits,
                    METRIC_TRAINING_LOSS_REDUCTION,
                    "gt",
                    1.0 + edited_steps as f64,
                    &baseline,
                    model,
                    seed,
                )?;
                insert_outcome_signals(
                    "virtual_model.sim_steps",
                    &step_probe.outcomes,
                    &mut signals,
                )?;
                probes.push(step_probe);
            }
            None => {
                let probe = backend_required_probe(
                    "virtual_model.sim_steps",
                    "virtual_model.sim_steps_loss_reduction",
                    METRIC_TRAINING_LOSS_REDUCTION,
                    "gt",
                    2.0,
                    "trained_representation 缺席；sim.steps 因子不可执行".into(),
                )?;
                signals.insert(
                    "virtual_model.sim_steps.status".into(),
                    absent_signal(
                        STATUS_BACKEND_REQUIRED,
                        "trained_representation 缺席，需要先声明 BF16 表征",
                    ),
                );
                probes.push(probe);
            }
        }

        // role+placebo：F2 ↔ F3 有证标准物质；F3 必须带安慰剂维度。
        // 已是 F3 时加第二条安慰剂轴，出题仍落在有证标准物质上。
        let mut calibration_edits = BTreeMap::new();
        if model.role == ROLE_F3_CALIBRATION {
            calibration_edits.insert("placebo".into(), "dead-path-v2:weight_zero".into());
        } else {
            calibration_edits.insert("role".into(), ROLE_F3_CALIBRATION.into());
            calibration_edits.insert("placebo".into(), "dead-path-v1:structural_zero".into());
        }
        let calibration_probe = build_virtual_probe(
            "virtual_model.role_calibration",
            "semantic_median",
            "virtual_model.role_calibration_exact",
            calibration_edits,
            METRIC_FORMULA_EXACT,
            "gt",
            1.0 + (model.substrate.train_n + model.substrate.sealed_n) as f64,
            &baseline,
            model,
            seed,
        )?;
        insert_outcome_signals(
            "virtual_model.role_calibration",
            &calibration_probe.outcomes,
            &mut signals,
        )?;
        probes.push(calibration_probe);

        let dynamic_edits = model.propose_edits("virtual_model.operation_space", f64::INFINITY);
        for proposal in dynamic_edits.into_iter().filter(|proposal| {
            !matches!(
                proposal.axis.axis.as_str(),
                "median_rule" | "family" | "spectral_spread" | "sim.steps"
            )
        }) {
            let edited_model = model.apply_proposal(&proposal)?;
            if edited_model.digest() == model.digest() {
                continue;
            }
            let edits = BTreeMap::from([(proposal.axis.axis.clone(), proposal.value.clone())]);
            let metric = proposal.axis.metric.as_str();
            let probe = build_virtual_probe(
                &format!(
                    "virtual_model.dynamic.{}.{}",
                    proposal.axis.axis.replace('.', "_"),
                    proposal.value.replace('.', "_")
                ),
                &proposal.axis.axis,
                &proposal.target_gap,
                edits,
                metric,
                &proposal.axis.comparator,
                proposal.axis.cost,
                &baseline,
                model,
                seed,
            )?;
            insert_outcome_signals(
                &format!("virtual_model.dynamic.{}", proposal.axis.axis),
                &probe.outcomes,
                &mut signals,
            )?;
            signals.insert(
                format!(
                    "virtual_model.dynamic.{}.proposal",
                    proposal.axis.axis.replace('.', "_")
                ),
                absent_signal(
                    &proposal.axis.precision,
                    format!(
                        "父摘要={}；候选值={}；{}",
                        proposal.parent_digest, proposal.value, proposal.rationale
                    ),
                ),
            );
            probes.push(probe);
        }

        signals.insert(
            "virtual_model.baseline.substrate_violations".into(),
            measured_signal(
                baseline.certificate.substrate_violations.len() as f64,
                "基线 substrate 自检违例数（必须为 0）",
            )?,
        );
        for reading in &baseline.certificate.placebo_readings {
            let key = format!("virtual_model.placebo.{}.effect", reading.axis);
            match reading.observed_effect {
                Some(value) => signals.insert(key, measured_signal(value, reading.provenance.clone())?),
                None => signals.insert(key, absent_signal(&reading.status, reading.provenance.clone())),
            };
        }
    }

    // (b) 涌现：同一族、同一指标上两条竞争定律在 sealed 上的误差。
    //     被选定律的 sealed_rmse 对常数零模型的 constant_sealed_rmse；跨族比较已移除。
    {
        let family = "rank1";
        let target = "spectral_participation_ratio";
        let request = EmergenceRequest {
            schema: SCHEMA_EMERGENCE_REQUEST.into(),
            seed: seed ^ 0xE001_0000_0000_0001,
            families: vec![EmergenceFamily {
                name: family.into(),
                kind: "low_rank_plus_noise".into(),
                planted_rank: 1,
                noise_scale: 0.01,
                density: 1.0,
            }],
            calibration_widths: vec![3],
            dev_widths: vec![4],
            sealed_widths: vec![5],
            aspect_ratio: 1,
            replicates: 1,
            targets: vec![target.into()],
            probe_plan: CompressionPlan {
                id: "svd1".into(),
                base: BaseCodec::LowRankSvd { rank: 1 },
                residual: ResidualCodec::None,
            },
            min_sealed_gain: 0.0,
            spectral_relative_tolerance: 1e-10,
            spectral_entropy_floor: 1e-12,
            spectral_top_k: 2,
            aspect_scans: vec![],
            bootstrap_ci: false,
        };
        let report = run_emergence(&request)?;
        let mut outcomes: Vec<OutcomeReading> = Vec::new();
        let mut proxy_score = None;
        let conclusion = report
            .conclusions
            .iter()
            .find(|item| item.family == family && item.target == target);
        match conclusion {
            Some(conclusion) => {
                for (suffix, value) in [
                    ("sealed_rmse", conclusion.sealed_rmse),
                    ("constant_sealed_rmse", conclusion.constant_sealed_rmse),
                    ("dev_rmse", conclusion.dev_rmse),
                    ("sealed_gain", conclusion.sealed_gain),
                ] {
                    signals.insert(
                        format!("emergence.{family}.{suffix}"),
                        option_signal(
                            value,
                            STATUS_UNDETERMINED,
                            format!("涌现族 `{family}` 结论状态 `{}`", conclusion.status),
                        )?,
                    );
                }
                signals.insert(
                    format!("emergence.{family}.conclusion_status"),
                    absent_signal(&conclusion.status, "涌现组件的原始结论状态"),
                );
                signals.insert(
                    "emergence.selection_scope".into(),
                    absent_signal(
                        "same_object_competing_laws",
                        format!(
                            "族 `{family}`、指标 `{target}` 上被选定律 vs 常数零模型；不再跨族比较"
                        ),
                    ),
                );
                proxy_score = conclusion.dev_rmse.filter(|value| value.is_finite());
                outcomes.push(OutcomeReading {
                    variant: "constant".into(),
                    metric: "emergence.sealed_rmse".into(),
                    kind: VARIANT_HYPOTHESIS.into(),
                    hypothesis: "law:constant".into(),
                    proxy: None,
                    sealed: conclusion.constant_sealed_rmse,
                    split: "sealed".into(),
                    is_baseline: true,
                    status: if conclusion.constant_sealed_rmse.is_some() {
                        STATUS_MEASURED.into()
                    } else {
                        STATUS_UNDETERMINED.into()
                    },
                    note: "同一 calibration 上的常数零模型；与同族被选定律共享 sealed 对象".into(),
                });
                outcomes.push(OutcomeReading {
                    variant: conclusion.selected_id.clone(),
                    metric: "emergence.sealed_rmse".into(),
                    kind: VARIANT_HYPOTHESIS.into(),
                    hypothesis: format!("law:{}", conclusion.selected_id),
                    proxy: conclusion.dev_rmse,
                    sealed: conclusion.sealed_rmse,
                    split: "sealed".into(),
                    is_baseline: false,
                    status: if conclusion.sealed_rmse.is_some() {
                        STATUS_MEASURED.into()
                    } else {
                        STATUS_UNDETERMINED.into()
                    },
                    note: format!(
                        "族 `{family}` 指标 `{target}` 的 dev 选式结论 `{}`",
                        conclusion.status
                    ),
                });
            }
            None => {
                signals.insert(
                    format!("emergence.{family}.sealed_rmse"),
                    absent_signal(STATUS_UNDETERMINED, "涌现报告缺少该族结论"),
                );
                outcomes.push(OutcomeReading {
                    variant: "constant".into(),
                    metric: "emergence.sealed_rmse".into(),
                    kind: VARIANT_HYPOTHESIS.into(),
                    hypothesis: "law:constant".into(),
                    proxy: None,
                    sealed: None,
                    split: "sealed".into(),
                    is_baseline: true,
                    status: STATUS_UNDETERMINED.into(),
                    note: "涌现报告缺少该族结论，常数零模型误差未知".into(),
                });
                outcomes.push(OutcomeReading {
                    variant: "selected".into(),
                    metric: "emergence.sealed_rmse".into(),
                    kind: VARIANT_HYPOTHESIS.into(),
                    hypothesis: "law:unknown".into(),
                    proxy: None,
                    sealed: None,
                    split: "sealed".into(),
                    is_baseline: false,
                    status: STATUS_UNDETERMINED.into(),
                    note: "涌现报告缺少该族结论，被选定律未知".into(),
                });
            }
        }
        probes.push(FactorProbe {
            factor_id: "emergence.scaling_residual".into(),
            domain: "emergence".into(),
            role: ROLE_CONTEXT.into(),
            layout_key: String::new(),
            target_gap: "emergence.sealed_scaling_rmse".into(),
            edits: BTreeMap::new(),
            component_edits: BTreeMap::from([
                ("family".into(), family.into()),
                ("law".into(), "constant".into()),
            ]),
            metric: "emergence.sealed_rmse".into(),
            comparator: "lt".into(),
            cost: 3.0,
            produced_schemas: vec![SCHEMA_EMERGENCE_REPORT.into()],
            prerequisite_schemas: vec![SCHEMA_EMERGENCE_REQUEST.into()],
            proxy_score,
            intervention: INTERVENTION_COMPONENT_MEASUREMENT.into(),
            outcomes,
            note: "同一族 rank1、同一指标 spectral_participation_ratio 上，被选定律的 sealed RMSE 对常数零模型的 sealed RMSE；误差越小越好".into(),
        });
    }

    // (c) 存储：同一张量上的 bf16 与 rank-1 SVD 两个竞争方案。
    {
        let values = vec![
            1.0, 2.0, 3.0, 4.0, //
            2.0, 4.0, 6.0, 8.0, //
            3.0, 6.0, 9.0, 12.0, //
            4.0, 8.0, 12.0, 16.0,
        ];
        let request = StorageRequest {
            schema: SCHEMA_STORAGE_REQUEST.into(),
            tensors: vec![StorageTensor {
                id: "factor-storage".into(),
                family: "rank1".into(),
                split: "sealed".into(),
                rows: 4,
                cols: 4,
                values,
            }],
            plans: vec![
                CompressionPlan {
                    id: "bf16".into(),
                    base: BaseCodec::Bf16,
                    residual: ResidualCodec::None,
                },
                CompressionPlan {
                    id: "svd1".into(),
                    base: BaseCodec::LowRankSvd { rank: 1 },
                    residual: ResidualCodec::None,
                },
            ],
        };
        let report = run_storage(&request)?;
        let tensor = report
            .tensors
            .first()
            .ok_or_else(|| RsiError::Invalid("storage 报告缺少张量".into()))?;
        let measurement = |plan: &str| tensor.measurements.iter().find(|item| item.plan_id == plan);
        let bf16 = measurement("bf16")
            .ok_or_else(|| RsiError::Invalid("storage 报告缺少 bf16 测量".into()))?;
        let svd = measurement("svd1")
            .ok_or_else(|| RsiError::Invalid("storage 报告缺少 svd1 测量".into()))?;
        signals.insert(
            "storage.bf16.rmse".into(),
            measured_signal(bf16.rmse, "bf16 重构 RMSE")?,
        );
        signals.insert(
            "storage.svd1.rmse".into(),
            measured_signal(svd.rmse, "rank-1 SVD 重构 RMSE")?,
        );
        signals.insert(
            "storage.svd1.bits_per_parameter".into(),
            measured_signal(svd.bits_per_parameter, "SVD 每参数比特数")?,
        );
        signals.insert(
            "storage.svd1.byte_ratio_vs_bf16".into(),
            option_signal(
                svd.byte_ratio_vs_bf16,
                STATUS_UNDETERMINED,
                "storage 报告未给出相对 BF16 的字节比",
            )?,
        );
        let outcomes = vec![
            OutcomeReading {
                variant: "bf16".into(),
                metric: "storage.rmse".into(),
                kind: VARIANT_HYPOTHESIS.into(),
                hypothesis: "plan:bf16".into(),
                proxy: Some(bf16.bits_per_parameter),
                sealed: Some(bf16.rmse),
                split: "sealed".into(),
                is_baseline: true,
                status: STATUS_MEASURED.into(),
                note: "BF16 基线方案".into(),
            },
            OutcomeReading {
                variant: "svd1".into(),
                metric: "storage.rmse".into(),
                kind: VARIANT_HYPOTHESIS.into(),
                hypothesis: "plan:svd1".into(),
                proxy: Some(svd.bits_per_parameter),
                sealed: Some(svd.rmse),
                split: "sealed".into(),
                is_baseline: false,
                status: STATUS_MEASURED.into(),
                note: "rank-1 SVD 竞争方案".into(),
            },
        ];
        probes.push(FactorProbe {
            factor_id: "storage.compression".into(),
            domain: "storage".into(),
            role: ROLE_CONTEXT.into(),
            layout_key: String::new(),
            target_gap: "storage.compression_rmse".into(),
            edits: BTreeMap::new(),
            component_edits: BTreeMap::from([("plan".into(), "svd1".into())]),
            metric: "storage.rmse".into(),
            comparator: "lt".into(),
            cost: 16.0,
            produced_schemas: vec![SCHEMA_STORAGE_REPORT.into()],
            prerequisite_schemas: vec![SCHEMA_STORAGE_REQUEST.into()],
            proxy_score: Some(bf16.bits_per_parameter),
            intervention: INTERVENTION_COMPONENT_MEASUREMENT.into(),
            outcomes,
            note: "同一张量上 bf16 基线 vs rank-1 SVD 竞争编码方案；RMSE 越小越好".into(),
        });
    }

    // (d) 拓扑 BF16 梯度结构：同一 dense block 上的两个学习率。
    {
        let architecture = Architecture {
            blocks: vec![BlockSpec {
                kind: "dense".into(),
                d_model: 4,
                heads: 2,
                kv_heads: Some(2),
                norm_kind: "rmsnorm".into(),
                norm_placement: "pre".into(),
                attention_kind: "mha".into(),
                activation: "silu".into(),
                mlp_ratio: 2.0,
                moe: None,
                ssm: None,
            }],
            vocab_size: 8,
            ctx_len: 8,
            tie_embeddings: false,
            lm_head_bias: false,
        };
        let baseline_request = TopologyTrainRequest {
            source: "factor-rsi-probe".into(),
            architecture,
            seed: seed ^ 0x7070_0000_0000_0002,
            learning_rate: 0.5,
            steps: 2,
            batch: 2,
            classes: 2,
            init_scale: 0.1,
        };
        let mut edited_request = baseline_request.clone();
        edited_request.learning_rate = 0.2;
        let baseline_report = run_topology_train(&baseline_request)?;
        let edited_report = run_topology_train(&edited_request)?;
        let dynamics_increment = |report: &crate::rsi::topology_train::TopologyTrain| {
            let dynamics = report
                .dynamics
                .first()
                .ok_or_else(|| RsiError::Invalid("topology 报告缺少逐层动力学".into()))?;
            Ok::<f64, RsiError>(dynamics.increment_norm)
        };
        let baseline_increment = dynamics_increment(&baseline_report)?;
        let edited_increment = dynamics_increment(&edited_report)?;
        signals.insert(
            "topology_train.baseline.final_loss".into(),
            measured_signal(baseline_report.final_loss, "learning_rate=0.5 的末步 loss")?,
        );
        signals.insert(
            "topology_train.edited.final_loss".into(),
            measured_signal(edited_report.final_loss, "learning_rate=0.2 的末步 loss")?,
        );
        signals.insert(
            "topology_train.baseline.increment_norm".into(),
            measured_signal(baseline_increment, "learning_rate=0.5 的 BF16 更新增量范数")?,
        );
        signals.insert(
            "topology_train.edited.increment_norm".into(),
            measured_signal(edited_increment, "learning_rate=0.2 的 BF16 更新增量范数")?,
        );
        let outcomes = vec![
            OutcomeReading {
                variant: "learning_rate=0.5".into(),
                metric: "topology_train.final_loss".into(),
                kind: VARIANT_HYPOTHESIS.into(),
                hypothesis: "setting:lr=0.5".into(),
                proxy: Some(baseline_increment),
                sealed: Some(baseline_report.final_loss),
                split: "train".into(),
                is_baseline: true,
                status: STATUS_MEASURED.into(),
                note: "拓扑训练没有独立封存划分；目标读数记在 train 划分".into(),
            },
            OutcomeReading {
                variant: "learning_rate=0.2".into(),
                metric: "topology_train.final_loss".into(),
                kind: VARIANT_HYPOTHESIS.into(),
                hypothesis: "setting:lr=0.2".into(),
                proxy: Some(edited_increment),
                sealed: Some(edited_report.final_loss),
                split: "train".into(),
                is_baseline: false,
                status: STATUS_MEASURED.into(),
                note: "拓扑训练没有独立封存划分；目标读数记在 train 划分".into(),
            },
        ];
        probes.push(FactorProbe {
            factor_id: "topology_train.gradient_structure".into(),
            domain: "topology_train".into(),
            role: ROLE_CONTEXT.into(),
            layout_key: String::new(),
            target_gap: "topology_train.bf16_gradient_structure".into(),
            edits: BTreeMap::new(),
            component_edits: BTreeMap::from([("learning_rate".into(), "0.2".into())]),
            metric: "topology_train.final_loss".into(),
            comparator: "lt".into(),
            cost: 4.0,
            produced_schemas: vec![SCHEMA_TOPOLOGY_TRAIN.into()],
            prerequisite_schemas: Vec::new(),
            proxy_score: Some(baseline_increment),
            intervention: INTERVENTION_COMPONENT_MEASUREMENT.into(),
            outcomes,
            note: "同一架构同一数据上 learning_rate=0.5 基线 vs 0.2；末步 loss 越小越好，没有独立封存划分，split 如实写 train"
                .into(),
        });
    }

    // (e) 标本中位 / 理论：同一谱上的三种中位口径作为竞争假设。
    {
        let request = LabRequest {
            schema: SCHEMA_SPECIMEN_LAB_REQUEST.into(),
            cases: vec![
                Sample {
                    case_id: "factor-median-dev".into(),
                    cohort: "probe-dev".into(),
                    split: Split::Dev,
                    specimen: Specimen::Median(MedianCase {
                        spectrum: vec![1.0, 2.0, 3.0, 4.0],
                        median_rule: MedianRule::MedianUpper,
                        rotation: None,
                        programs: vec!["median_upper".into(), "spectral_mean".into()],
                    }),
                },
                Sample {
                    case_id: "factor-median-sealed".into(),
                    cohort: "probe-sealed".into(),
                    split: Split::Sealed,
                    specimen: Specimen::Median(MedianCase {
                        spectrum: vec![2.0, 3.0, 5.0, 7.0],
                        median_rule: MedianRule::MedianUpper,
                        rotation: None,
                        programs: vec!["median_upper".into(), "spectral_mean".into()],
                    }),
                },
            ],
            arena: ArenaConfig {
                rounds: 1,
                candidates_per_round: 1,
                max_protocol_units_per_arm: 64,
                absolute_tolerance: 1e-6,
                calibration_z: 1.96,
            },
            theories: None,
            transfer: None,
            cooperation: None,
            provenance: "factor-rsi-probe".into(),
        };
        let report = run_specimen_lab(&request)
            .map_err(|reason| RsiError::Invalid(format!("specimen_lab: {reason}")))?;
        let mut errors: BTreeMap<&'static str, BTreeMap<String, (Option<f64>, String, String)>> =
            BTreeMap::new();
        for record in &report.records {
            let split = match record.split {
                Split::Dev => "dev",
                Split::Sealed => "sealed",
                _ => continue,
            };
            for trial in &record.trials {
                signals.insert(
                    format!("specimen_lab.{split}.truth"),
                    option_signal(
                        match trial.truth {
                            Answer::Value(value) if value.is_finite() => Some(value),
                            _ => None,
                        },
                        STATUS_UNDETERMINED,
                        format!("题面 `{}` 的独立构造真值", trial.question.target),
                    )?,
                );
                for hypothesis in &trial.question.hypotheses {
                    if !SPECIMEN_COMPETING_THEORIES.contains(&hypothesis.theory.as_str()) {
                        continue;
                    }
                    let error = arbitration_error(hypothesis.prediction, trial.truth);
                    signals.insert(
                        format!("specimen_lab.{}.{split}.prediction", hypothesis.theory),
                        option_signal(
                            match hypothesis.prediction {
                                Answer::Value(value) if value.is_finite() => Some(value),
                                _ => None,
                            },
                            STATUS_UNDETERMINED,
                            format!(
                                "理论 `{}` 对题面 `{}` 的预报",
                                hypothesis.theory, trial.question.target
                            ),
                        )?,
                    );
                    signals.insert(
                        format!("specimen_lab.{}.{split}.absolute_error", hypothesis.theory),
                        option_signal(error.0, &error.1, error.2.clone())?,
                    );
                    errors
                        .entry(split)
                        .or_default()
                        .insert(hypothesis.theory.clone(), error);
                }
            }
        }
        let mut outcomes: Vec<OutcomeReading> = Vec::new();
        for theory in SPECIMEN_COMPETING_THEORIES {
            let (sealed, status, note) = errors
                .get("sealed")
                .and_then(|values| values.get(theory))
                .cloned()
                .unwrap_or_else(|| (None, STATUS_UNDETERMINED.into(), "缺少 sealed 记录".into()));
            let proxy = errors
                .get("dev")
                .and_then(|values| values.get(theory))
                .and_then(|(value, _, _)| *value);
            outcomes.push(OutcomeReading {
                variant: theory.into(),
                metric: "specimen_lab.sealed_absolute_error".into(),
                kind: VARIANT_HYPOTHESIS.into(),
                hypothesis: format!("theory:{theory}"),
                proxy,
                sealed,
                split: "sealed".into(),
                is_baseline: theory == "median_upper",
                status,
                note,
            });
        }
        signals.insert(
            "specimen_lab.records".into(),
            measured_signal(report.records.len() as f64, "标本报告记录数")?,
        );
        signals.insert(
            "specimen_lab.arena_tasks".into(),
            measured_signal(report.arena.tasks.len() as f64, "竞技场任务数")?,
        );
        signals.insert(
            "specimen_lab.arbitration_scope".into(),
            absent_signal(
                "same_object_competing_theories",
                "两个竞争理论对同一 target 给出不同预报，由 sealed 题面的独立构造真值裁决；不再把同一谱上的三种定义性口径当成竞争假设",
            ),
        );
        let proxy_score = outcomes
            .iter()
            .find(|outcome| outcome.is_baseline)
            .and_then(|outcome| outcome.proxy);
        probes.push(FactorProbe {
            factor_id: "specimen_lab.theory_arbitration".into(),
            domain: "specimen_lab".into(),
            role: ROLE_CONTEXT.into(),
            layout_key: String::new(),
            target_gap: "specimen_lab.theory_arbitration".into(),
            edits: BTreeMap::new(),
            component_edits: BTreeMap::from([
                ("theories".into(), "median_upper|spectral_mean".into()),
                ("decision".into(), "sealed_trial".into()),
            ]),
            metric: "specimen_lab.sealed_absolute_error".into(),
            comparator: "lt".into(),
            cost: 4.0,
            produced_schemas: vec![SCHEMA_SPECIMEN_LAB_REPORT.into()],
            prerequisite_schemas: vec![SCHEMA_SPECIMEN_LAB_REQUEST.into()],
            proxy_score,
            intervention: INTERVENTION_COMPONENT_MEASUREMENT.into(),
            outcomes,
            note: "同一 target 上 median_upper 与 spectral_mean 两个竞争理论，由 sealed 题面真值裁决；绝对误差越小越好".into(),
        });
    }

    // 台账 / 提案 / 政策 / 历史共同提供的上下文信号。
    signals.insert(
        "ledger.open_debts".into(),
        measured_signal(ledger.counts.open as f64, "未消除债务数")?,
    );
    signals.insert(
        "ledger.burn_rate".into(),
        measured_signal(ledger.burn.burn_rate, "债务燃烧率")?,
    );
    signals.insert(
        "proposals.count".into(),
        measured_signal(proposals.proposals.len() as f64, "提案数")?,
    );
    signals.insert(
        "proposals.max_unlocks".into(),
        measured_signal(
            proposals
                .proposals
                .iter()
                .fold(0usize, |acc, proposal| acc.max(proposal.unlocks)) as f64,
            "提案最大解锁数",
        )?,
    );
    signals.insert(
        "policy.layout_mass".into(),
        match policy_mass(policy)? {
            Some(value) => measured_signal(value, "policy 归一化质量")?,
            None => absent_signal(
                STATUS_UNDETERMINED,
                "policy 没有任何权重条目，信息增益无法加权",
            ),
        },
    );
    signals.insert(
        "history.audited".into(),
        measured_signal(
            history
                .iter()
                .filter(|record| {
                    probes
                        .iter()
                        .any(|probe| probe.factor_id == record.factor_id)
                })
                .count() as f64,
            "与当前探针池匹配的历史审计记录数",
        )?,
    );

    // 从虚构模型校准中提取脆弱点提示，注入信号表
    let calibration_hints = extract_calibration_hints(model, history)?;
    if !calibration_hints.is_empty() {
        let hints_str = calibration_hints
            .iter()
            .map(|(dim, weight)| format!("{}:{:+.2}", dim, weight))
            .collect::<Vec<_>>()
            .join(",");
        signals.insert(
            "calibration.hints".into(),
            measured_signal(
                calibration_hints.len() as f64,
                format!("F3 校准驱动的脆弱点提示（{}）", hints_str),
            )?,
        );
        for (dim, weight) in calibration_hints {
            signals.insert(
                format!("calibration.hint.{}", dim.replace(".", "_")),
                measured_signal(weight, format!("该维度的校准优先级调整权重"))?,
            );
        }
    }

    Ok((probes, signals))
}

fn carrier_response(probe: &FactorProbe) -> Option<(f64, f64)> {
    if probe.role != ROLE_CHALLENGE_CARRIER {
        return None;
    }
    let baseline = probe.outcomes.iter().find(|outcome| outcome.is_baseline)?;
    if baseline.status != STATUS_MEASURED {
        return None;
    }
    let baseline_value = baseline.sealed.filter(|value| value.is_finite())?;
    let edited = probe
        .outcomes
        .iter()
        .find(|outcome| !outcome.is_baseline && outcome.hypothesis.starts_with("edit:"))?;
    if edited.status != STATUS_MEASURED {
        return None;
    }
    let edited_value = edited.sealed.filter(|value| value.is_finite())?;
    Some((baseline_value, edited_value))
}

fn carrier_challengeable(probe: &FactorProbe) -> bool {
    matches!(
        carrier_response(probe),
        Some((baseline, edited)) if baseline != edited
    )
}

/// 从被选载体派生样本外可证伪挑战。
///
/// 仅当载体基线与编辑响应的封存读数都有限且不相等时才出题；比较符取实测方向
/// （编辑后大于基线用 `gt`，小于用 `lt`），阈值 = 基线 + 0.5 × (编辑后 − 基线)。
/// 这要求同一声明编辑在独立抽样上朝同方向至少复现探针所测效应的一半；相等读数
/// 不可出题，直接返回具名错误。`edits` 原样取自载体，键必须在
/// [`VirtualModelSpec::apply`] 的白名单内。
fn derive_challenge(
    selected: &FactorProbe,
    round: u32,
    model: &VirtualModelSpec,
) -> Result<(ChallengeProposal, String, String), RsiError> {
    if selected.role != ROLE_CHALLENGE_CARRIER {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 不是载体，不能出题",
            selected.factor_id
        )));
    }
    let (baseline_value, edited_value) = carrier_response(selected).ok_or_else(|| {
        RsiError::Invalid(format!(
            "载体 `{}` 的基线 / 编辑封存读数不完整，拒绝伪造挑战阈值",
            selected.factor_id
        ))
    })?;
    if baseline_value == edited_value {
        return Err(RsiError::Invalid(format!(
            "载体 `{}` 的基线与编辑封存读数相等（{baseline_value:.6}），不可出题",
            selected.factor_id
        )));
    }
    let effect = edited_value - baseline_value;
    let threshold = baseline_value + 0.5 * effect;
    if !effect.is_finite() || !threshold.is_finite() {
        return Err(RsiError::Invalid(format!(
            "载体 `{}` 的效应或挑战阈值非有限",
            selected.factor_id
        )));
    }
    let comparator = if effect > 0.0 { "gt" } else { "lt" };
    if selected.edits.is_empty() {
        return Err(RsiError::Invalid(format!(
            "载体 `{}` 没有声明编辑，不能出题",
            selected.factor_id
        )));
    }
    let edited = model.apply(&selected.edits)?;
    if edited.digest() == model.digest() {
        return Err(RsiError::Invalid(format!(
            "载体 `{}` 的声明编辑是 no-op",
            selected.factor_id
        )));
    }
    let evidence = format!(
        "baseline={baseline_value:.6}，edited={edited_value:.6}，effect={effect:.6}，threshold={threshold:.6}（基线 + 0.5 × 效应），comparator={comparator}"
    );
    let falsifier = format!(
        "在 `{}` 上应用同一声明编辑 {:?} 后，指标 `{}` 必须在独立抽样上朝 `{comparator}` 方向至少复现本次探针所测效应（{effect:.6}）的一半，即满足 `{comparator}` {threshold:.6}（基线 {baseline_value:.6}，探针实测编辑后 {edited_value:.6}）；否则该挑战被证伪",
        selected.domain, selected.edits, selected.metric
    );
    let challenge = ChallengeProposal {
        id: format!("factor.{}.round{round}", selected.factor_id),
        target_gap: selected.target_gap.clone(),
        edits: selected.edits.clone(),
        metric: selected.metric.clone(),
        comparator: comparator.into(),
        threshold,
        falsifier,
    };
    Ok((challenge, INTERVENTION_DECLARATION_EDIT.into(), evidence))
}

fn is_recency_blocked(
    history: &[FactorAuditRecord],
    role: &str,
    window: usize,
    round: u32,
    factor_id: &str,
) -> bool {
    let window = window.max(1) as u32;
    history.iter().any(|record| {
        record.selected_as.as_deref() == Some(role)
            && record.factor_id == factor_id
            && record.round < round
            && round - record.round < window
    })
}

fn pick_best<'a>(
    candidates: &[&'a FactorProbe],
    totals: &BTreeMap<String, f64>,
    role: &str,
    window: usize,
    history: &[FactorAuditRecord],
    round: u32,
) -> Option<&'a FactorProbe> {
    let mut sorted = candidates.to_vec();
    sorted.sort_by(|left, right| {
        totals[&right.factor_id]
            .total_cmp(&totals[&left.factor_id])
            .then_with(|| left.factor_id.cmp(&right.factor_id))
    });
    let unblocked: Vec<&FactorProbe> = sorted
        .iter()
        .copied()
        .filter(|probe| !is_recency_blocked(history, role, window, round, &probe.factor_id))
        .collect();
    unblocked
        .first()
        .copied()
        .or_else(|| sorted.first().copied())
}

/// 选择一轮研究：返回出题载体、挑战、上下文因子与池级摘要。
///
/// 载体 = 可出题载体里 `total` 最高者；上下文 = `total` 严格大于 0 的上下文因子
/// 里最高者，没有则为 `None`；平局按 `factor_id` 字典序。两个角色各自在近因窗口
/// 内排除最近被选中的因子（窗口等于该角色候选数，至少 1）；排除后无候选时忽略
/// 近因约束。`total = 信息增益 + 债务杠杆 − 代理伤害惩罚`。审计轨迹按
/// `factor_id` 稳定排序，每条记录都带 `round` 与 `selected_as`，可直接追加进
/// history。没有任何可出题载体时返回具名错误。
pub fn select_research_round(
    probes: &[FactorProbe],
    ledger: &DebtLedger,
    proposals: &RsiProposals,
    policy: &Policy,
    history: &[FactorAuditRecord],
    model: &VirtualModelSpec,
    round: u32,
) -> Result<ResearchSelection, RsiError> {
    if probes.is_empty() {
        return Err(RsiError::Invalid("因子池为空，无法选择研究轮次".into()));
    }
    for record in history {
        if record.factor_id.trim().is_empty() {
            return Err(RsiError::Invalid(
                "历史审计记录的 factor_id 不能为空".into(),
            ));
        }
        for value in [
            record.information_gain,
            record.debt_leverage,
            record.proxy_harm_penalty,
            record.total_score,
        ] {
            if !value.is_finite() {
                return Err(RsiError::Invalid(format!(
                    "历史记录 `{}` 的评分字段必须有限",
                    record.factor_id
                )));
            }
        }
        for value in [record.measured_proxy_delta, record.measured_sealed_delta]
            .into_iter()
            .flatten()
        {
            if !value.is_finite() {
                return Err(RsiError::Invalid(format!(
                    "历史记录 `{}` 的实测增量必须有限",
                    record.factor_id
                )));
            }
        }
    }

    let mut seen = BTreeSet::new();
    let mut totals: BTreeMap<String, f64> = BTreeMap::new();
    let mut audit_trail: Vec<FactorAuditRecord> = Vec::new();

    // 从虚构模型校准中提取脆弱点提示
    let calibration_hints = extract_calibration_hints(model, history)?;
    let mut hint_map: BTreeMap<String, f64> = BTreeMap::new();
    for (dim, weight) in calibration_hints {
        hint_map.insert(dim, weight);
    }

    for probe in probes {
        probe.validate()?;
        if !seen.insert(probe.factor_id.clone()) {
            return Err(RsiError::Invalid(format!(
                "因子 `{}` 身份重复",
                probe.factor_id
            )));
        }
        let info = information_gain(probe, policy)?;
        let (leverage, leverage_evidence) = debt_leverage(probe, ledger, proposals)?;
        let blind = blind_spot_analysis(probe, history)?;
        let calibration_contribution = hint_map
            .iter()
            .filter(|(factor_id, _)| {
                probe.factor_id.as_str() == factor_id.as_str()
                    || probe.factor_id.starts_with(&format!("{}.", factor_id))
            })
            .map(|(_, contribution)| *contribution)
            .sum::<f64>();
        let total = info.value + leverage - blind.penalty + calibration_contribution;

        if !calibration_contribution.is_finite() || !total.is_finite() {
            return Err(RsiError::Invalid(format!(
                "因子 `{}` 的合成分非有限",
                probe.factor_id
            )));
        }
        totals.insert(probe.factor_id.clone(), total);
        audit_trail.push(FactorAuditRecord {
            factor_id: probe.factor_id.clone(),
            round,
            selected_as: None,
            information_gain: info.value,
            information_gain_status: info.status,
            information_gain_evidence: info.evidence,
            debt_leverage: leverage,
            debt_leverage_evidence: leverage_evidence,
            proxy_harm_penalty: blind.penalty,
            calibration_contribution,
            total_score: total,
            measured_proxy_delta: blind.proxy_delta,
            measured_sealed_delta: blind.sealed_delta,
            argmax_proxy: blind.argmax_proxy,
            argmax_sealed: blind.argmax_sealed,
            blind_spot_detected: blind.detected,
            blind_spot_status: blind.status,
            blind_spot_evidence: blind.evidence,
        });
    }

    let carriers: Vec<&FactorProbe> = probes
        .iter()
        .filter(|probe| probe.role == ROLE_CHALLENGE_CARRIER && carrier_challengeable(probe))
        .collect();
    if carriers.is_empty() {
        return Err(RsiError::Invalid(
            "没有可出题的载体因子：需要角色为 challenge_carrier 且基线 / 编辑封存读数有限且不相等"
                .into(),
        ));
    }
    let contexts: Vec<&FactorProbe> = probes
        .iter()
        .filter(|probe| probe.role == ROLE_CONTEXT && totals[&probe.factor_id] > 0.0)
        .collect();

    let carrier = pick_best(
        &carriers,
        &totals,
        ROLE_CHALLENGE_CARRIER,
        carriers.len(),
        history,
        round,
    )
    .ok_or_else(|| RsiError::Invalid("载体候选为空，无法选择出题载体".into()))?
    .clone();
    let context = pick_best(
        &contexts,
        &totals,
        ROLE_CONTEXT,
        contexts.len(),
        history,
        round,
    )
    .cloned();

    if let Some(record) = audit_trail
        .iter_mut()
        .find(|record| record.factor_id == carrier.factor_id)
    {
        record.selected_as = Some(ROLE_CHALLENGE_CARRIER.into());
    }
    if let Some(context) = &context {
        if let Some(record) = audit_trail
            .iter_mut()
            .find(|record| record.factor_id == context.factor_id)
        {
            record.selected_as = Some(ROLE_CONTEXT.into());
        }
    }
    audit_trail.sort_by(|left, right| left.factor_id.cmp(&right.factor_id));

    let carrier_record = audit_trail
        .iter()
        .find(|record| record.factor_id == carrier.factor_id)
        .cloned()
        .ok_or_else(|| RsiError::Invalid("选中载体缺少审计记录".into()))?;

    let mut multi_factor_signals: BTreeMap<String, SignalReading> = BTreeMap::new();
    for probe in probes {
        multi_factor_signals.insert(
            format!("{}.role", probe.factor_id),
            absent_signal(&probe.role, format!("探针角色 `{}`", probe.role)),
        );
        multi_factor_signals.insert(
            format!("{}.proxy_score", probe.factor_id),
            match probe.proxy_score {
                Some(value) => measured_signal(value, "当前代理分数")?,
                None => absent_signal(STATUS_UNDETERMINED, "当前代理分数未测得"),
            },
        );
        multi_factor_signals.insert(
            format!("{}.cost", probe.factor_id),
            measured_signal(probe.cost, "观测成本")?,
        );
    }
    for record in &audit_trail {
        multi_factor_signals.insert(
            format!("{}.information_gain", record.factor_id),
            measured_signal(
                record.information_gain,
                record.information_gain_evidence.as_str(),
            )?,
        );
        multi_factor_signals.insert(
            format!("{}.debt_leverage", record.factor_id),
            measured_signal(record.debt_leverage, record.debt_leverage_evidence.as_str())?,
        );
        multi_factor_signals.insert(
            format!("{}.calibration_contribution", record.factor_id),
            measured_signal(record.calibration_contribution, "F3 校准的独立评分贡献")?,
        );
        multi_factor_signals.insert(
            format!("{}.blind_spot", record.factor_id),
            absent_signal(
                record.blind_spot_status.as_str(),
                record.blind_spot_evidence.as_str(),
            ),
        );
    }

    let detected: Vec<String> = audit_trail
        .iter()
        .filter(|record| record.blind_spot_detected)
        .map(|record| format!("{}（{}）", record.factor_id, record.blind_spot_evidence))
        .collect();
    let insufficient: Vec<String> = audit_trail
        .iter()
        .filter(|record| record.blind_spot_status == BLIND_INSUFFICIENT)
        .map(|record| format!("{}（{}）", record.factor_id, record.blind_spot_evidence))
        .collect();
    let blind_spot_evidence = if !detected.is_empty() {
        format!("detected: {}", detected.join("；"))
    } else if !insufficient.is_empty() {
        format!("insufficient_evidence: {}", insufficient.join("；"))
    } else {
        "none".to_string()
    };

    let (challenge, challenge_scope, challenge_evidence) =
        derive_challenge(&carrier, round, model)?;

    let summary = FactorPoolSummary {
        probes_considered: probes.len(),
        selected_factor_id: carrier.factor_id.clone(),
        context_factor_id: context.as_ref().map(|probe| probe.factor_id.clone()),
        selection_rule: "载体取可出题载体中 total 最高者，上下文取 total > 0 的上下文因子中最高者；两角色各自在近因窗口内排除最近被选中的因子（窗口等于该角色候选数，至少 1），排除后无候选则忽略近因；平局按 factor_id 字典序；total = 信息增益 + 债务杠杆 − 代理伤害惩罚 + F3校准贡献。".into(),
        information_gain: carrier_record.information_gain,
        debt_leverage: carrier_record.debt_leverage,
        proxy_harm_penalty: carrier_record.proxy_harm_penalty,
        calibration_contribution: carrier_record.calibration_contribution,
        blind_spot_evidence,
        challenge_scope,
        challenge_evidence,
        probes_steered: hint_map.len(),
        multi_factor_signals,
        audit_trail,
    };

    Ok(ResearchSelection {
        carrier,
        challenge,
        context,
        summary,
    })
}

#[cfg(test)]
mod tests;
