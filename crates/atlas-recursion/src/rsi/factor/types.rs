//! 因子记录类型：信号读数、竞争变体读数、探针候选、审计记录、轮次选择结果与池级摘要，
//! 以及各自的不变量校验。

use super::*;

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
    pub(super) fn validate(&self) -> Result<(), RsiError> {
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
    pub(super) fn validate(&self) -> Result<(), RsiError> {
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
