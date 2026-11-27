//! 探索调度器。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use atlas_core::Digest;

use super::*;

// ---------------------------------------------------------------------------
// §6 调度器
// ---------------------------------------------------------------------------

/// 预算（EXPLORE §1.4：停止条件之一）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    /// 最多跑多少个实验。
    pub max_experiments: u64,
    /// 最多花多少 GPU 秒（`None` = 不限）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_gpu_sec: Option<u64>,
}

impl Budget {
    /// 只按实验数限。
    pub fn new(max_experiments: u64) -> Self {
        Self {
            max_experiments,
            max_gpu_sec: None,
        }
    }

    /// 同时限 GPU 秒。
    pub fn with_gpu(max_experiments: u64, max_gpu_sec: u64) -> Self {
        Self {
            max_experiments,
            max_gpu_sec: Some(max_gpu_sec),
        }
    }
}

/// 调度器的可调项。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SchedulerConfig {
    /// 边际增益低于它就停（只作用于局部搜索阶段）。
    pub min_marginal_gain: f64,
    /// 是否允许局部搜索。
    pub enable_local_search: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            // 默认 0：等价于「只要还有候选就继续」，让预算成为唯一硬闸。
            min_marginal_gain: 0.0,
            enable_local_search: true,
        }
    }
}

/// 停止的原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// 预算用尽。
    BudgetExhausted,
    /// 边际增益低于阈值。
    LowMarginalGain,
    /// 假设空间已穷尽。
    SpaceExhausted,
}

impl StopReason {
    /// 人话（写进轨迹的 `why`）。
    pub fn message(&self) -> &'static str {
        match self {
            StopReason::BudgetExhausted => "已达预算",
            StopReason::LowMarginalGain => "边际增益低于阈值",
            StopReason::SpaceExhausted => "假设空间已穷尽",
        }
    }
}

/// 实验结果回灌（worker 跑完之后交给调度器的东西）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentOutcome {
    /// 标量读数（调度器用它算方差与增益）。
    pub score: f64,
    /// 实验臂（空则用原语推导的臂名）。
    #[serde(default)]
    pub arms: Vec<String>,
    /// 快照摘要。
    #[serde(default)]
    pub snapshot_digests: Vec<Digest>,
    /// 差分摘要。
    #[serde(default)]
    pub deltas: Vec<Digest>,
    /// GPU 秒。
    pub gpu_sec: u64,
    /// 评测行数。
    pub rows: u64,
    /// 创建时间。
    pub created: String,
}

/// 下一个实验的完整计划（可回放）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NextExperiment {
    /// 第几步。
    pub step: u64,
    /// 实验 id。
    pub id: String,
    /// 假设点。
    pub point: HypothesisPoint,
    /// 原语组合。
    pub primitives: Vec<Primitive>,
    /// 为什么选它。
    pub why: String,
    /// 发给 worker 的请求。
    pub request: InterventionRequest,
}

/// 候选实验。
#[derive(Debug, Clone, PartialEq)]
struct Candidate {
    /// 假设点。
    point: HypothesisPoint,
    /// 被改的因子。
    factor: String,
    /// 阶段。
    phase: Phase,
    /// 期望边际增益（信息增益的朴素近似）。
    gain: f64,
    /// 为什么选它（**必须留痕**：每一步选了哪个点、为什么，轨迹才可回放）。
    why: String,
}

/// 候选所在的阶段。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// 参照点（基线）—— 差分的另一头，必须先有它。
    Baseline,
    /// 一次一因子铺开。
    Spread,
    /// 在最优点上做局部搜索。
    Local,
}

/// 调度器的状态（可查、可回放）。
#[derive(Debug, Clone, Default)]
pub struct SchedulerState {
    /// 已计划的步数。
    pub step: u64,
    /// 已完成的实验记录。
    pub experiments: Vec<ExperimentRecord>,
    /// 因子 → 取值 → 该取值下观测到的分数。
    pub readings: BTreeMap<String, BTreeMap<FactorValue, Vec<f64>>>,
    /// 已测过的假设点（按插入顺序）。
    pub visited_order: Vec<String>,
    /// 已测过的假设点（点 → 点本身）。
    pub points: BTreeMap<String, HypothesisPoint>,
    /// 已测过的假设点（点 → 分数）。
    pub scores: BTreeMap<String, f64>,
    /// 已花掉的 GPU 秒。
    pub spent_gpu_sec: u64,
    /// 停止原因。
    pub stopped: Option<StopReason>,
    /// 停止的人话原因。
    pub stop_why: String,
    /// 上一次计划出来的实验（等 `record` 兑现）。
    pending: Option<NextExperiment>,
}

/// 确定性 PRNG（SplitMix64）。
///
/// 为什么不引 rand：调度器的随机性只用来**打破并列**，
/// 而「同 seed ⇒ 同序列」是回放的前提。把 PRNG 自己写出来，
/// 这个前提就不依赖任何外部 crate 的版本与实现。
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// 用种子初始化。
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// 下一个 u64。
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// 取一个小于 n 的数（范围 0 到 n-1）。
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        (self.next_u64() % n as u64) as usize
    }
}

/// 探索调度器。
///
/// 算法（EXPLORE §1.4 的朴素版）：
/// 1. **铺开**：按 one-factor-at-a-time 顺序把每个因子的每个取值测一遍；
/// 2. **局部搜索**：在分数最高的点上改一个因子，改哪个因子由「该因子的读数方差最大」决定；
/// 3. **停**：预算用尽 / 边际增益低于阈值 / 空间穷尽。
///
/// 同 seed ⇒ 同序列：所有并列都用同一个 PRNG 打破，
/// 而 PRNG 的状态只由 seed 与已发生的并列次数决定 ⇒ 序列可回放。
#[derive(Debug, Clone)]
pub struct Scheduler {
    space: HypothesisSpace,
    seed: u64,
    budget: Budget,
    config: SchedulerConfig,
    base: InterventionRequest,
    catalog: TargetCatalog,
    rng: SplitMix64,
    state: SchedulerState,
}

impl Scheduler {
    /// 建一个调度器。
    pub fn new(
        space: HypothesisSpace,
        seed: u64,
        budget: Budget,
        config: SchedulerConfig,
        base: InterventionRequest,
    ) -> Self {
        Self {
            space,
            seed,
            budget,
            config,
            base,
            catalog: TargetCatalog::default(),
            rng: SplitMix64::new(seed),
            state: SchedulerState::default(),
        }
    }

    /// 设置可消融对象目录（不给就用空目录 ⇒ 任何消融都会被拒）。
    pub fn with_catalog(mut self, catalog: TargetCatalog) -> Self {
        self.catalog = catalog;
        self
    }

    /// 假设空间。
    pub fn space(&self) -> &HypothesisSpace {
        &self.space
    }

    /// 种子。
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// 状态。
    pub fn state(&self) -> &SchedulerState {
        &self.state
    }

    /// 已完成的实验记录。
    pub fn experiments(&self) -> &[ExperimentRecord] {
        &self.state.experiments
    }

    /// 停止原因。
    pub fn stop_reason(&self) -> Option<StopReason> {
        self.state.stopped
    }

    /// 停止的人话原因。
    pub fn stop_why(&self) -> &str {
        &self.state.stop_why
    }

    /// 规划下一个实验；`None` 表示已停。
    ///
    /// 规划**不消耗预算**（预算在 `record` 之后才算），
    /// 这样「计划 → 跑 → 记录」的节奏和真实执行一致。
    pub fn next_experiment(&mut self) -> Result<Option<NextExperiment>> {
        if self.state.stopped.is_some() {
            return Ok(None);
        }
        if self.budget_exhausted() {
            self.stop(StopReason::BudgetExhausted);
            return Ok(None);
        }
        let candidates = self.candidates()?;
        if candidates.is_empty() {
            self.stop(StopReason::SpaceExhausted);
            return Ok(None);
        }
        let local_phase = candidates
            .iter()
            .all(|candidate| candidate.phase == Phase::Local);
        if local_phase {
            // 边际增益闸只作用在局部搜索阶段：铺开阶段还没有方差可谈，
            // 那时候用它会把「还没测过」误判成「没有价值」。
            let best_gain = candidates
                .iter()
                .map(|candidate| candidate.gain)
                .fold(f64::NEG_INFINITY, f64::max);
            if best_gain < self.config.min_marginal_gain {
                self.stop(StopReason::LowMarginalGain);
                return Ok(None);
            }
        }
        let Some(chosen) = self.pick(candidates) else {
            self.stop(StopReason::SpaceExhausted);
            return Ok(None);
        };
        let primitives = self.primitives_for(&chosen.point)?;
        // 消融目标必须在目录里真的存在：不查目录就发出去，
        // worker 侧多半是「静默跳过」，那在探索里会伪装成一个阴性结果。
        PrimitiveSet(primitives.clone()).validate(&self.catalog)?;
        let request = PrimitiveSet(primitives.clone()).fold_into(&self.base)?;
        self.state.step += 1;
        let next = NextExperiment {
            step: self.state.step,
            id: format!("exp-{:04}", self.state.step),
            point: chosen.point,
            primitives,
            why: chosen.why,
            request,
        };
        self.state.pending = Some(next.clone());
        Ok(Some(next))
    }

    /// 把实验结果记下来（回灌观测）。
    pub fn record(&mut self, outcome: ExperimentOutcome) -> Result<ExperimentRecord> {
        let pending = self
            .state
            .pending
            .take()
            .ok_or(ExploreError::NoPendingExperiment)?;
        let arms = if outcome.arms.is_empty() {
            PrimitiveSet(pending.primitives.clone()).arm_labels()
        } else {
            outcome.arms.clone()
        };
        let mut record = ExperimentRecord::new(
            pending.id.clone(),
            pending.point.clone(),
            arms,
            Evidence {
                snapshot_digests: outcome.snapshot_digests.clone(),
                deltas: outcome.deltas.clone(),
            },
            pending.why.clone(),
            Cost {
                gpu_sec: outcome.gpu_sec,
                rows: outcome.rows,
            },
            outcome.created.clone(),
        );
        record.step = Some(pending.step);
        record.primitives = Some(pending.primitives.clone());
        record.request = Some(pending.request.to_protocol_value());

        let key = pending.point.key();
        if !self.state.visited_order.contains(&key) {
            self.state.visited_order.push(key.clone());
        }
        self.state.points.insert(key.clone(), pending.point.clone());
        self.state.scores.insert(key.clone(), outcome.score);
        for (factor, value) in &pending.point.0 {
            self.state
                .readings
                .entry(factor.clone())
                .or_default()
                .entry(value.clone())
                .or_default()
                .push(outcome.score);
        }
        self.state.spent_gpu_sec += outcome.gpu_sec;
        self.state.experiments.push(record.clone());
        Ok(record)
    }

    /// 预算是否用尽。
    fn budget_exhausted(&self) -> bool {
        if self.state.experiments.len() as u64 >= self.budget.max_experiments {
            return true;
        }
        match self.budget.max_gpu_sec {
            Some(limit) => self.state.spent_gpu_sec >= limit,
            None => false,
        }
    }

    /// 标记停止并记原因。
    fn stop(&mut self, reason: StopReason) {
        self.state.stopped = Some(reason);
        self.state.stop_why = format!(
            "{}：实验 {}/{}，GPU {} 秒",
            reason.message(),
            self.state.experiments.len(),
            self.budget.max_experiments,
            self.state.spent_gpu_sec
        );
    }

    /// 候选实验。
    fn candidates(&mut self) -> Result<Vec<Candidate>> {
        let baseline = self.space.baseline();
        // 阶段零：参照点。差分是「两次测量之差」，没有参照点就没有差分，
        // 所以基线必须**先测**（哪怕它在 store 里已有快照，也要在这里被记成一次测量，
        // 否则它不进入 readings，方差就永远算不出来）。
        let baseline_key = baseline.key();
        if !self.state.points.contains_key(&baseline_key) {
            return Ok(vec![Candidate {
                point: baseline,
                factor: String::new(),
                phase: Phase::Baseline,
                gain: 0.0,
                why: "基线：所有因子取基线取值，作为差分的参照点".to_string(),
            }]);
        }
        // 阶段一：铺开（顺序 = 声明顺序 × 取值顺序）。
        let mut spread = Vec::new();
        for step in self.space.one_factor_at_a_time() {
            let key = step.point.key();
            if self.state.points.contains_key(&key) {
                continue;
            }
            let why = format!(
                "铺开（one-factor-at-a-time）：第 {} 个因子 {} 取第 {} 个值 {}（基线 {}，其余因子保持基线）",
                step.factor_index + 1,
                step.factor,
                step.value_index + 1,
                describe_value(&step.value),
                describe_value(&step.baseline_value)
            );
            spread.push(Candidate {
                point: step.point,
                factor: step.factor,
                phase: Phase::Spread,
                gain: 0.0,
                why,
            });
        }
        if !spread.is_empty() {
            return Ok(spread);
        }
        if !self.config.enable_local_search {
            return Ok(Vec::new());
        }
        // 阶段二：局部搜索（改最优点上的一个因子）。
        let Some(best) = self.best_point() else {
            return Ok(Vec::new());
        };
        let n_factors = self.space.factors.len().max(1);
        let mut by_factor: Vec<(String, Vec<Candidate>)> = Vec::new();
        for factor in &self.space.factors {
            let mut items = Vec::new();
            for value in &factor.values {
                let point = best.with(&factor.name, value.clone());
                let key = point.key();
                if key == best.key() || self.state.points.contains_key(&key) {
                    continue;
                }
                let distance = point.differs_from(&best) as f64 / n_factors as f64;
                let gain = self.factor_variance(&factor.name) * distance;
                items.push(Candidate {
                    point,
                    factor: factor.name.clone(),
                    phase: Phase::Local,
                    gain,
                    why: String::new(),
                });
            }
            if !items.is_empty() {
                by_factor.push((factor.name.clone(), items));
            }
        }
        if by_factor.is_empty() {
            return Ok(Vec::new());
        }
        // 选方差最大的因子；并列 ⇒ 按 seed 择一（这就是 seed 唯一的用处）。
        let variances: Vec<f64> = by_factor
            .iter()
            .map(|(name, _)| self.factor_variance(name))
            .collect();
        let max_variance = variances.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let tied: Vec<usize> = variances
            .iter()
            .enumerate()
            .filter(|(_, variance)| (*variance - max_variance).abs() < 1e-12)
            .map(|(index, _)| index)
            .collect();
        let chosen_index = if tied.len() <= 1 {
            tied.first().copied().unwrap_or(0)
        } else {
            self.rng.below(tied.len())
        };
        // 注意：并列名单要在取出候选**之前**算好 —— 取出后 by_factor 的下标会变。
        let tied_names: Vec<String> = tied
            .iter()
            .map(|index| by_factor[*index].0.clone())
            .collect();
        let tie_note = if tied.len() > 1 {
            format!(
                "（{} 的读数方差并列最大 v={:.6}，按 seed {} 择一）",
                tied_names.join(" 与 "),
                max_variance,
                self.seed
            )
        } else {
            format!("（读数方差最大 v={max_variance:.6}）")
        };
        let (_, items) = by_factor.swap_remove(chosen_index);
        let mut out = Vec::new();
        for mut item in items {
            item.why = format!(
                "局部搜索：在最优点 {} 上改因子 {} 为 {}{}，期望边际增益 {:.6}",
                best.key(),
                item.factor,
                describe_value(
                    &item
                        .point
                        .get(&item.factor)
                        .cloned()
                        .unwrap_or(FactorValue::Int(0))
                ),
                tie_note,
                item.gain
            );
            out.push(item);
        }
        Ok(out)
    }

    /// 从候选里挑一个（铺开阶段取第一个；局部搜索阶段取增益最大的）。
    fn pick(&mut self, candidates: Vec<Candidate>) -> Option<Candidate> {
        if candidates.is_empty() {
            return None;
        }
        let is_local = candidates[0].phase == Phase::Local;
        if !is_local {
            return candidates.into_iter().next();
        }
        let mut best: Option<Candidate> = None;
        for candidate in candidates {
            let replace = match &best {
                None => true,
                Some(current) => candidate.gain > current.gain,
            };
            if replace {
                best = Some(candidate);
            }
        }
        best
    }

    /// 分数最高的已测点（并列时取**先测的**那个，保证确定性）。
    fn best_point(&self) -> Option<HypothesisPoint> {
        let mut best: Option<(String, f64)> = None;
        for key in &self.state.visited_order {
            let score = self.state.scores.get(key).copied().unwrap_or(f64::NAN);
            let better = match &best {
                None => true,
                Some((_, best_score)) => score > *best_score,
            };
            if better {
                best = Some((key.clone(), score));
            }
        }
        best.and_then(|(key, _)| self.state.points.get(&key).cloned())
    }

    /// 某因子的读数方差：按取值分组求均值，再求这些均值的总体方差。
    ///
    /// 为什么按取值分组：一个因子的「响应」= 换这个因子会让分数动多少。
    /// 直接把所有点混在一起算方差会把「点之间的差异」也算进来。
    fn factor_variance(&self, factor: &str) -> f64 {
        let Some(groups) = self.state.readings.get(factor) else {
            return 0.0;
        };
        let means: Vec<f64> = groups
            .values()
            .map(|scores| {
                if scores.is_empty() {
                    0.0
                } else {
                    // 组内均值**消费** `atlas.estimator_mean`，不在这里再写 sum/n。
                    crate::measure::mean_of(scores)
                }
            })
            .collect();
        if means.is_empty() {
            return 0.0;
        }
        let mean = crate::measure::mean_of(&means);
        // 方差这一步暂时保留在本地：公式库只有 `population_std`（标准差），
        // 没有标量方差公式；再平方就是自己造算术。缺口登记见本轮报告。
        means
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / means.len() as f64
    }

    /// 假设点 ⇒ 原语组合。
    pub fn primitives_for(&self, point: &HypothesisPoint) -> Result<Vec<Primitive>> {
        let mut out = Vec::new();
        for factor in &self.space.factors {
            let Some(value) = point.get(&factor.name) else {
                continue;
            };
            if let Some(primitive) = primitive_for(factor, value)? {
                out.push(primitive);
            }
        }
        Ok(out)
    }
}

/// 因子取值 ⇒ 原语（`None` = 这个取值不产生干预）。
fn primitive_for(factor: &Factor, value: &FactorValue) -> Result<Option<Primitive>> {
    match factor.role {
        FactorRole::Marker => Ok(None),
        FactorRole::Adapter => {
            if value.is_none_marker() {
                return Ok(None);
            }
            let adapter = value
                .as_text()
                .ok_or_else(|| ExploreError::ValueRoleMismatch {
                    factor: factor.name.clone(),
                    value: describe_value(value),
                    expectation: "挂载物名（字符串）".to_string(),
                })?;
            Ok(Some(Primitive::mount(adapter)))
        }
        FactorRole::SwapRole => {
            if value.is_none_marker() {
                return Ok(None);
            }
            let text = value
                .as_text()
                .ok_or_else(|| ExploreError::ValueRoleMismatch {
                    factor: factor.name.clone(),
                    value: describe_value(value),
                    expectation: "角色替换写法 `<role>:<adapter>`（字符串）".to_string(),
                })?;
            let (role, adapter) =
                text.split_once(':')
                    .ok_or_else(|| ExploreError::ValueRoleMismatch {
                        factor: factor.name.clone(),
                        value: text.to_string(),
                        expectation: "角色替换写法 `<role>:<adapter>`".to_string(),
                    })?;
            Ok(Some(Primitive::swap(role, adapter)))
        }
        FactorRole::Ablate => {
            if value.is_none_marker() {
                return Ok(None);
            }
            let target = value
                .as_text()
                .ok_or_else(|| ExploreError::ValueRoleMismatch {
                    factor: factor.name.clone(),
                    value: describe_value(value),
                    expectation: "消融目标（字符串）".to_string(),
                })?;
            Ok(Some(Primitive::ablate(target)))
        }
        FactorRole::Bits => {
            let number = value
                .as_int()
                .ok_or_else(|| ExploreError::ValueRoleMismatch {
                    factor: factor.name.clone(),
                    value: describe_value(value),
                    expectation: "位宽（整数）".to_string(),
                })?;
            if number < 0 || number > u32::MAX as i64 {
                return Err(ExploreError::ValueRoleMismatch {
                    factor: factor.name.clone(),
                    value: describe_value(value),
                    expectation: "位宽（1..=32 的整数）".to_string(),
                });
            }
            Ok(Some(Primitive::quantize(number as u32, None)?))
        }
        FactorRole::Condition => {
            if value.is_none_marker() {
                return Ok(None);
            }
            let segment = value
                .as_text()
                .ok_or_else(|| ExploreError::ValueRoleMismatch {
                    factor: factor.name.clone(),
                    value: describe_value(value),
                    expectation: "条件段名（字符串）".to_string(),
                })?;
            Ok(Some(Primitive::condition(segment, None)))
        }
        FactorRole::Rowset => {
            if value.is_none_marker() {
                return Ok(None);
            }
            let rowset = value
                .as_text()
                .ok_or_else(|| ExploreError::ValueRoleMismatch {
                    factor: factor.name.clone(),
                    value: describe_value(value),
                    expectation: "行集名（字符串）".to_string(),
                })?;
            Ok(Some(Primitive::rows(rowset, None)))
        }
    }
}

/// 取值的人话形式（写进 `why`）。
fn describe_value(value: &FactorValue) -> String {
    match value {
        FactorValue::Text(text) => text.clone(),
        FactorValue::Int(number) => number.to_string(),
    }
}
