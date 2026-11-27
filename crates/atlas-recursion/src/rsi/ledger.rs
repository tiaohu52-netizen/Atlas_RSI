//! 记录 RSI 逐轮结果并计算报告中的 C1、C4 和 C5。
//!
//! C1 检查是否有接受的轮次提高封存成绩。C4 比较预设的随机和贪心策略，
//! 给两者相同提案数量。贪心预评分的计算量需另看。C5 比较逐轮增益及其趋势。
//! 报告内嵌实验请求和固定的数据，由 `rsi_report_violations` 复算。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::instrument::instrument_invalidation_violations;
use crate::proposal::{
    improvement_proposal_violations, improvement_verdict_violations, EVIDENCE_REFUTED,
    EVIDENCE_SATISFIED, VERDICT_ACCEPTED_FOR_REVIEW, VERDICT_REJECTED,
};
use crate::rsi::env::{RsiCapture, RsiEnv, RsiError, RsiRoundOutcome, RsiSplitSizes};
use crate::rsi::judge::{
    calibrate_judge, compute_judge_gain, judge_calibration_violations, judge_gain_violations,
    RsiJudgeCalibration, RsiJudgeGain,
};
use crate::rsi::policy::{
    RsiGreedyPolicy, RsiImprover, RsiRandomPolicy, POLICY_GREEDY, POLICY_RANDOM,
};
use crate::rsi::tasks::{program_names, RsiInstrument};
use crate::rsi::verdict::{EVIDENCE_DEV_GATE, EVIDENCE_SEALED_RATCHET};

/// 请求契约 id。
pub const SCHEMA_RSI_REQUEST: &str = "atlas.rsi_request/1";
/// 报告契约 id。
pub const SCHEMA_RSI_REPORT: &str = "atlas.rsi_report/1";
/// 元效用账本契约 id。
pub const SCHEMA_RSI_META_UTILITY: &str = "atlas.rsi_meta_utility/1";

/// 一次 RSI 实验的完整请求；报告只靠它复算。
///
/// `capture` 是**一次取数据**的产物：题面与种植真值都在里面。此后没有
/// 第二次取数，也没有模型加载；`run_rsi` 只用这份捕获起环境。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiRequest {
    /// 一次捕获的题面与真值。
    pub capture: RsiCapture,
    /// 轮数。
    pub rounds: u32,
    /// 每轮候选预算。
    pub candidates_per_round: u32,
    /// 主链策略（`greedy` / `random`）。
    pub main_policy: String,
    /// 起始冠军：缺省是从一个程序都没有的起点开始；多阶段课程把上一阶段冠军带过来。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub starting: Option<RsiInstrument>,
}

impl RsiRequest {
    /// 取一次数据并固定回路参数。
    pub fn capture(seed: u64, difficulty: u32, split: RsiSplitSizes) -> Result<Self, RsiError> {
        Ok(Self {
            capture: RsiCapture::capture(seed, difficulty, split)?,
            rounds: 3,
            candidates_per_round: 6,
            main_policy: POLICY_GREEDY.into(),
            starting: None,
        })
    }

    /// 取一次数据并固定回路参数（合成 BF16 模型训练快照）。
    pub fn capture_sim(
        seed: u64,
        difficulty: u32,
        split: RsiSplitSizes,
    ) -> Result<Self, RsiError> {
        Ok(Self {
            capture: RsiCapture::capture_sim(seed, difficulty, split)?,
            rounds: 3,
            candidates_per_round: 6,
            main_policy: POLICY_GREEDY.into(),
            starting: None,
        })
    }

    /// 结构校验。
    pub fn validate(&self) -> Result<(), RsiError> {
        if self.rounds == 0 || self.rounds > 64 {
            return Err(RsiError::Invalid(format!(
                "轮数 {} 越界（允许 1..=64）",
                self.rounds
            )));
        }
        if self.candidates_per_round == 0 || self.candidates_per_round > 64 {
            return Err(RsiError::Invalid(format!(
                "候选预算 {} 越界（允许 1..=64）",
                self.candidates_per_round
            )));
        }
        if self.main_policy != POLICY_GREEDY && self.main_policy != POLICY_RANDOM {
            return Err(RsiError::Invalid(format!(
                "未知主链策略 `{}`（只允许 {POLICY_GREEDY} / {POLICY_RANDOM}）",
                self.main_policy
            )));
        }
        self.capture.validate()
    }
}

/// 一条策略链的完整账本。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiChain {
    /// 策略名。
    pub policy: String,
    /// 逐轮裁决。
    pub rounds: Vec<RsiRoundOutcome>,
    /// 逐轮链摘要：每轮账本摘要挂到上一条链摘要上。
    pub links: Vec<RsiChainLink>,
    /// 链尾摘要（第 1 轮的 `prior_link` 是起始仪器摘要）。
    pub chain_digest: String,
    /// 链首冠军的配置摘要（起点可能是空仪器，也可能是上一阶段冠军）。
    pub starting_champion_digest: String,
    /// 末端冠军（换代产出的可执行测量仪器本体：一组 Atlas 公式链）。
    pub champion: crate::rsi::tasks::RsiInstrument,
    /// 末端冠军的 sealed 通过率。
    pub sealed_best: f64,
}

/// 链上的一环：轮次账本摘要与上一条链摘要的链接。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiChainLink {
    /// 轮次。
    pub round: u64,
    /// 本轮账本摘要（整轮对象的重算值）。
    pub round_digest: String,
    /// 上一条链摘要；第 1 轮是起始仪器摘要。
    pub prior_link: String,
    /// 本条链摘要 = `sha256(prior_link | round_digest)`。
    pub link: String,
}

/// 收敛读数：候选空间是否已被末端冠军完全覆盖。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiConvergence {
    /// 末端冠军已启用全部候选程序 ⇔ 固定点。
    pub converged: bool,
    /// 末端冠军尚未启用的候选程序数。
    pub unexplored_programs: usize,
    /// 最后一次被 sealed 接受的轮次（0 = 从未）。
    pub last_accepted_round: u64,
    /// 链尾连续无增益的轮数。
    pub tail_without_gain: u32,
    /// 人话见证：由账本与冠军配置派生。
    pub witness: String,
}

/// C1：递归的第一步——是否真的有一轮让能力上升。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiC1 {
    /// 是否成立。
    pub established: bool,
    /// sealed 真正上升的轮数。
    pub rounds_with_gain: u32,
    /// 第一次上升发生在第几轮（0 = 没有）。
    pub first_round: u64,
}

/// C4：improver 换代是否产出更好的后继。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiC4 {
    /// 是否成立。
    pub established: bool,
    /// 上一代（随机）的 sealed 最好成绩。
    pub baseline_sealed: f64,
    /// 新一代（主链）的 sealed 最好成绩。
    pub main_sealed: f64,
    /// 差值。
    pub delta: f64,
}

/// C5：增益是否跨轮复合。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiC5 {
    /// 每一轮增益都严格为正。
    pub compounded: bool,
    /// 逐轮增益的线性斜率非负（不衰减）。
    pub non_decaying: bool,
    /// 逐轮增益（回滚轮为 0）。
    pub gains: Vec<f64>,
    /// 增益对轮次的线性斜率。
    pub slope: f64,
}

/// 元效用账本：把「改进本身划不划算」写成可复算读数。
///
/// 对应 STOP 的 meta-utility 与 DGM 的「改进能力」口径：不只看冠军涨了多少，
/// 还看为此评分了多少候选、跑了多少轮。每一项都从主链账本重算，不接受外部数字。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiMetaUtility {
    /// 契约 id。
    pub schema: String,
    /// 被度量的策略链（当前等于主链 policy）。
    pub policy: String,
    /// 轮数。
    pub rounds: u32,
    /// sealed 接受的轮数。
    pub accepted_rounds: u32,
    /// 接受率 = `accepted_rounds / rounds`。
    pub acceptance_rate: f64,
    /// 整条链实际评分的候选总数。
    pub candidates_evaluated: usize,
    /// 首轮轮首到末轮轮末的 sealed 通过率增益。
    pub sealed_gain: f64,
    /// 每个被评分候选贡献的 sealed 增益。
    pub gain_per_candidate: f64,
    /// 每轮贡献的 sealed 增益。
    pub gain_per_round: f64,
    /// 人话见证：全部由账本派生。
    pub witness: String,
    /// 账本摘要。
    pub digest: String,
}

/// 一份可复算的 RSI 报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiReport {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: RsiRequest,
    /// 上一代（随机）链。
    pub baseline: RsiChain,
    /// 主链。
    pub main: RsiChain,
    /// C1 判据。
    pub c1: RsiC1,
    /// C4 判据。
    pub c4: RsiC4,
    /// C5 判据。
    pub c5: RsiC5,
    /// 元效用账本：接受率、每候选增益、每轮增益。
    pub meta_utility: RsiMetaUtility,
    /// 收敛读数（主链末端冠军对候选空间的覆盖）。
    pub convergence: RsiConvergence,
    /// 对构造的正负例运行封存集判定规则的结果。
    pub judge: RsiJudgeCalibration,
    /// 判定面增益：已知好接受率与已知坏误收率之差。
    pub judge_gain: RsiJudgeGain,
    /// 封存集摘要（锁住真值面）。
    pub sealed_digest: String,
    /// 报告摘要。
    pub report_digest: String,
}

/// 跑一条策略链。
pub fn run_chain(request: &RsiRequest, policy_name: &str) -> Result<RsiChain, RsiError> {
    request.validate()?;
    if policy_name != POLICY_RANDOM && policy_name != POLICY_GREEDY {
        return Err(RsiError::Invalid(format!("未知策略 `{policy_name}`")));
    }
    let starting = request
        .starting
        .clone()
        .unwrap_or_else(RsiInstrument::starting);
    let mut env =
        RsiEnv::from_capture_with_starting(request.capture.clone(), starting.clone())?;
    let mut improver: Box<dyn RsiImprover> = if policy_name == POLICY_RANDOM {
        Box::new(RsiRandomPolicy::new(request.capture.seed, true))
    } else {
        Box::new(RsiGreedyPolicy::new())
    };
    let mut accepted: Vec<crate::rsi::env::RsiEdit> = Vec::new();
    let mut rejected: Vec<crate::rsi::env::RsiEdit> = Vec::new();
    let mut rounds = Vec::new();
    let mut links = Vec::new();
    let mut prior_link = starting.digest();
    for round in 1..=request.rounds as u64 {
        env.begin_round();
        let observation = env.observation(round, &accepted, &rejected);
        let edits = improver.propose(&observation, request.candidates_per_round as usize);
        let selection = env.try_edits(&edits)?;
        rejected.extend(selection.rejected.clone());
        let outcome = env.end_round(round)?;
        if let Some((edit, _)) = &selection.accepted {
            if outcome.accepted {
                accepted.push(edit.clone());
            } else {
                rejected.push(edit.clone());
            }
        }
        let round_digest = sha256_text(&canonical(&outcome));
        let link = sha256_text(&format!("{prior_link}|{round_digest}"));
        links.push(RsiChainLink {
            round,
            round_digest,
            prior_link: prior_link.clone(),
            link: link.clone(),
        });
        prior_link = link;
        rounds.push(outcome);
    }
    let sealed_best = rounds
        .last()
        .ok_or_else(|| RsiError::Invalid("链至少需要一轮账本".into()))?
        .sealed_after;
    let champion = env.champion().clone();
    Ok(RsiChain {
        policy: policy_name.into(),
        rounds,
        links,
        chain_digest: prior_link,
        starting_champion_digest: starting.digest(),
        champion,
        sealed_best,
    })
}

/// 跑完整实验：随机基线 + 主链，产出三张判据。
pub fn run_rsi(request: &RsiRequest) -> Result<RsiReport, RsiError> {
    request.validate()?;
    // 用构造的正负例检查规则，报告不满足 sound 时停止发布。
    let judge = calibrate_judge(&request.capture)?;
    if !judge.sound() {
        return Err(RsiError::Invalid(format!(
            "裁判自校准未通过（known_good={}，known_bad={}，false_accept={}，false_reject={}，vacuous={}）：裁判不得上岗",
            judge.known_good, judge.known_bad, judge.false_accept, judge.false_reject, judge.vacuous
        )));
    }
    let judge_gain = compute_judge_gain(&judge);
    let baseline = run_chain(request, POLICY_RANDOM)?;
    let main = run_chain(request, &request.main_policy)?;

    let gain_rounds: Vec<&RsiRoundOutcome> = main
        .rounds
        .iter()
        .filter(|round| round.accepted && round.sealed_after > round.sealed_before)
        .collect();
    let c1 = RsiC1 {
        established: !gain_rounds.is_empty(),
        rounds_with_gain: gain_rounds.len() as u32,
        // 显式结构默认（discipline 裁定）：无增益轮 ⇒ 尚无首轮增益，记 0 并由
        // established=false 声明未确立。
        first_round: match gain_rounds.first() {
            Some(round) => round.round,
            None => 0,
        },
    };

    let c4 = RsiC4 {
        established: main.sealed_best > baseline.sealed_best,
        baseline_sealed: baseline.sealed_best,
        main_sealed: main.sealed_best,
        delta: main.sealed_best - baseline.sealed_best,
    };

    let gains: Vec<f64> = main
        .rounds
        .iter()
        .map(|round| round.sealed_after - round.sealed_before)
        .collect();
    let slope = least_squares_slope(&gains);
    let c5 = RsiC5 {
        compounded: gains.len() >= 2 && gains.iter().all(|gain| *gain > 0.0),
        non_decaying: gains.len() >= 2 && slope >= -1e-12,
        gains,
        slope,
    };

    // sealed 摘要直接来自捕获：不重新生成任务族，也不读任何外部后端。
    let sealed_digest = request.capture.sealed.digest();
    let convergence = compute_convergence(&main);
    let meta_utility = compute_meta_utility(&main);

    let mut report = RsiReport {
        schema: SCHEMA_RSI_REPORT.into(),
        request: request.clone(),
        baseline,
        main,
        c1,
        c4,
        c5,
        meta_utility,
        convergence,
        judge,
        judge_gain,
        sealed_digest,
        report_digest: String::new(),
    };
    report.report_digest = sha256_text(&canonical(&report));
    Ok(report)
}

/// 从主链账本算元效用读数；不读任何账本之外的数字。
pub fn compute_meta_utility(chain: &RsiChain) -> RsiMetaUtility {
    let rounds = chain.rounds.len() as u32;
    let accepted_rounds = chain
        .rounds
        .iter()
        .filter(|round| round.accepted)
        .count() as u32;
    let candidates_evaluated: usize = chain
        .rounds
        .iter()
        .map(|round| round.candidates_evaluated)
        .sum();
    // 显式结构默认（discipline 裁定）：空链 ⇒ 尚无基线前值，记 0.0；增益结论由
    // 链级 established/acceptance 位声明，不靠该值成立。
    let sealed_first = match chain.rounds.first() {
        Some(round) => round.sealed_before,
        None => 0.0,
    };
    let sealed_gain = chain.sealed_best - sealed_first;
    let acceptance_rate = if rounds == 0 {
        0.0
    } else {
        accepted_rounds as f64 / rounds as f64
    };
    let gain_per_candidate = if candidates_evaluated == 0 {
        0.0
    } else {
        sealed_gain / candidates_evaluated as f64
    };
    let gain_per_round = if rounds == 0 {
        0.0
    } else {
        sealed_gain / rounds as f64
    };
    let witness = format!(
        "主链 {} 轮，接受 {} 轮（接受率 {acceptance_rate:.4}）；评分候选 {} 个；首轮 sealed {sealed_first:.4} → 末端 {:.4}（增益 {sealed_gain:.4}）；每候选 {gain_per_candidate:.6}，每轮 {gain_per_round:.6}",
        rounds, accepted_rounds, candidates_evaluated, chain.sealed_best,
    );
    let mut meta = RsiMetaUtility {
        schema: SCHEMA_RSI_META_UTILITY.into(),
        policy: chain.policy.clone(),
        rounds,
        accepted_rounds,
        acceptance_rate,
        candidates_evaluated,
        sealed_gain,
        gain_per_candidate,
        gain_per_round,
        witness,
        digest: String::new(),
    };
    meta.digest = sha256_text(&canonical(&meta));
    meta
}

/// 校验元效用账本：每一项都必须能从同一份主链账本重算出来。
pub fn meta_utility_violations(meta: &RsiMetaUtility, chain: &RsiChain) -> Vec<String> {
    let expected = compute_meta_utility(chain);
    let mut out = Vec::new();
    if meta.schema != SCHEMA_RSI_META_UTILITY {
        out.push(format!("schema 不是 `{SCHEMA_RSI_META_UTILITY}`"));
    }
    if meta.policy != expected.policy {
        out.push(format!(
            "policy `{}` 与账本策略 `{}` 不一致",
            meta.policy, expected.policy
        ));
    }
    if meta.rounds != expected.rounds {
        out.push(format!(
            "rounds 声明 {} 与账本 {} 不一致",
            meta.rounds, expected.rounds
        ));
    }
    if meta.accepted_rounds != expected.accepted_rounds {
        out.push(format!(
            "accepted_rounds 声明 {} 与账本 {} 不一致",
            meta.accepted_rounds, expected.accepted_rounds
        ));
    }
    if meta.candidates_evaluated != expected.candidates_evaluated {
        out.push(format!(
            "candidates_evaluated 声明 {} 与账本 {} 不一致",
            meta.candidates_evaluated, expected.candidates_evaluated
        ));
    }
    for (label, claimed, truth) in [
        ("acceptance_rate", meta.acceptance_rate, expected.acceptance_rate),
        ("sealed_gain", meta.sealed_gain, expected.sealed_gain),
        (
            "gain_per_candidate",
            meta.gain_per_candidate,
            expected.gain_per_candidate,
        ),
        ("gain_per_round", meta.gain_per_round, expected.gain_per_round),
    ] {
        if (claimed - truth).abs() > 1e-12 * (1.0 + truth.abs()) {
            out.push(format!("{label} 声明 {claimed} 与账本重算 {truth} 不一致"));
        }
    }
    if meta.witness != expected.witness {
        out.push("witness 不是账本重算文本".into());
    }
    if meta.digest != expected.digest {
        out.push("摘要与账本重算内容不一致".into());
    }
    out
}

/// 复算报告并逐字段比对；返回所有违规项。
pub fn rsi_report_violations(report: &RsiReport) -> Vec<String> {
    let mut violations = Vec::new();
    if report.schema != SCHEMA_RSI_REPORT {
        violations.push(format!(
            "契约 id 不是 {SCHEMA_RSI_REPORT}：{}",
            report.schema
        ));
    }
    if report.baseline.policy != POLICY_RANDOM {
        violations.push(format!(
            "随机基线链的 policy 必须是 `{POLICY_RANDOM}`，得到 `{}`",
            report.baseline.policy
        ));
    }
    if report.main.policy != report.request.main_policy {
        violations.push(format!(
            "主链 policy `{}` 与请求 `{}` 不一致",
            report.main.policy, report.request.main_policy
        ));
    }
    for (label, chain) in [("随机基线链", &report.baseline), ("主链", &report.main)] {
        violations.extend(
            rsi_chain_violations(chain)
                .into_iter()
                .map(|violation| format!("{label}：{violation}")),
        );
    }
    violations.extend(
        judge_calibration_violations(&report.judge)
            .into_iter()
            .map(|violation| format!("裁判校准：{violation}")),
    );
    if !report.judge.sound() {
        violations.push("报告内嵌的裁判校准不 sound（空校准或误收/漏收）：裁判不得上岗".into());
    }
    if report.judge.sealed_digest != report.sealed_digest {
        violations.push("裁判校准未绑定本报告的封存集摘要".into());
    }
    violations.extend(
        judge_gain_violations(&report.judge_gain, &report.judge)
            .into_iter()
            .map(|violation| format!("判定面增益：{violation}")),
    );
    violations.extend(
        meta_utility_violations(&report.meta_utility, &report.main)
            .into_iter()
            .map(|violation| format!("元效用账本：{violation}")),
    );
    let recomputed = match run_rsi(&report.request) {
        Ok(recomputed) => recomputed,
        Err(error) => {
            violations.push(format!("重算失败：{}", error.reason()));
            return violations;
        }
    };
    if report.request != recomputed.request {
        violations.push("内嵌请求与复算请求不一致".into());
    }
    if report.baseline != recomputed.baseline {
        violations.push("随机基线链与复算结果不一致".into());
    }
    if report.main != recomputed.main {
        violations.push("主链与复算结果不一致".into());
    }
    if report.c1 != recomputed.c1 {
        violations.push("C1 与复算结果不一致".into());
    }
    if report.c4 != recomputed.c4 {
        violations.push("C4 与复算结果不一致".into());
    }
    if report.c5 != recomputed.c5 {
        violations.push("C5 与复算结果不一致".into());
    }
    if report.meta_utility != recomputed.meta_utility {
        violations.push("元效用账本与复算结果不一致".into());
    }
    if report.convergence != recomputed.convergence {
        violations.push("收敛读数与复算结果不一致".into());
    }
    if report.judge != recomputed.judge {
        violations.push("裁判校准与复算结果不一致".into());
    }
    if report.judge_gain != recomputed.judge_gain {
        violations.push("判定面增益与复算结果不一致".into());
    }
    if report.sealed_digest != recomputed.sealed_digest {
        violations.push("sealed 摘要与复算结果不一致".into());
    }
    let mut claimed = report.clone();
    let digest = std::mem::take(&mut claimed.report_digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("报告摘要与内容不一致".into());
    }
    violations
}

/// 逐轮校验一条链：轮次连续、账本摘要链接、冠军谱系连续、提案裁定与换代一致。
///
/// 这是 `rsi_report_violations` 的链级前半段，可单独用于只关心账本连续性的调用方
/// （风格与 [`crate::chain`] 的链判定一致：不信摘要，重算后再比对）。
pub fn rsi_chain_violations(chain: &RsiChain) -> Vec<String> {
    let mut out = Vec::new();
    if chain.policy != POLICY_RANDOM && chain.policy != POLICY_GREEDY {
        out.push(format!("未知策略 `{}`", chain.policy));
    }
    let starting = chain.starting_champion_digest.clone();
    if starting.is_empty() {
        out.push("starting_champion_digest 为空：链的起点必须可追溯".into());
    }
    if chain.rounds.is_empty() {
        out.push("rounds 为空：没有逐轮账本就没有递归证据".into());
    }
    for (index, round) in chain.rounds.iter().enumerate() {
        let label = format!("round[{}]", round.round);
        if round.round != index as u64 + 1 {
            out.push(format!("{label}: 轮次必须是 {}（从 1 连续）", index + 1));
        }
        if index == 0 {
            if round.champion_before_digest != starting {
                out.push(format!(
                    "{label}: 第 1 轮轮首必须绑定起始仪器（期望 {starting}）"
                ));
            }
        } else if round.champion_before_digest != chain.rounds[index - 1].champion_after_digest {
            out.push(format!(
                "{label}: 轮首冠军 {} 与上一轮轮末 {} 不一致（冠军谱系断开）",
                round.champion_before_digest,
                chain.rounds[index - 1].champion_after_digest
            ));
        }
        if round.accepted {
            if round.rolled_back {
                out.push(format!("{label}: 接受与回滚不能同时为真"));
            }
            if round.sealed_after <= round.sealed_before {
                out.push(format!("{label}: sealed 接受但通过率没有上升"));
            }
            if round.champion_before_digest == round.champion_after_digest {
                out.push(format!("{label}: sealed 接受但冠军版本身份未变"));
            }
            if (round.sealed_after - round.sealed_measured).abs() > 1e-12 {
                out.push(format!(
                    "{label}: 接受轮的 sealed_after 必须等于实测 sealed_measured"
                ));
            }
        } else {
            if round.gaming != round.rolled_back {
                out.push(format!("{label}: gaming 必须等于 rolled_back"));
            }
            if round.rolled_back != round.edit.is_some() {
                out.push(format!(
                    "{label}: 未接受轮的 rolled_back 必须等于是否有提案"
                ));
            }
            if round.champion_before_digest != round.champion_after_digest {
                out.push(format!("{label}: 未接受轮必须保留旧冠军"));
            }
            if (round.sealed_after - round.sealed_before).abs() > 1e-12 {
                out.push(format!(
                    "{label}: 未接受轮的 sealed_after 必须等于 sealed_before"
                ));
            }
            if round.sealed_measured > round.sealed_before {
                out.push(format!("{label}: 未接受轮却记录到 sealed 实测上升"));
            }
        }
        match (&round.edit, &round.verdict) {
            (None, None) => {}
            (Some(_), None) => out.push(format!("{label}: 有提案却缺证据裁定")),
            (None, Some(_)) => out.push(format!("{label}: 无提案却有证据裁定")),
            (Some(edit), Some(record)) => {
                if let Err(error) = edit.validate() {
                    out.push(format!("{label}: 提案结构无效：{}", error.reason()));
                }
                out.extend(
                    improvement_proposal_violations(&record.proposal)
                        .into_iter()
                        .map(|violation| format!("{label}: 提案：{violation}")),
                );
                out.extend(
                    improvement_verdict_violations(&record.verdict)
                        .into_iter()
                        .map(|violation| format!("{label}: 裁定：{violation}")),
                );
                if record.proposal.target != round.champion_before_digest {
                    out.push(format!("{label}: 提案对象必须是轮首冠军"));
                }
                let expected_id = format!("rsi.round.{}", round.round);
                if record.proposal.id != expected_id {
                    out.push(format!("{label}: 提案 id 必须是 `{expected_id}`"));
                }
                if record.verdict.proposal != record.proposal.id {
                    out.push(format!("{label}: 裁定的提案 id 与提案不一致"));
                }
                let dev = record
                    .evidence
                    .iter()
                    .find(|evidence| evidence.requirement == EVIDENCE_DEV_GATE);
                if dev.map(|evidence| evidence.status.as_str()) != Some(EVIDENCE_SATISFIED) {
                    out.push(format!(
                        "{label}: dev 证据必须是 satisfied（候选已通过 dev 闸）"
                    ));
                }
                let sealed = record
                    .evidence
                    .iter()
                    .find(|evidence| evidence.requirement == EVIDENCE_SEALED_RATCHET);
                let expected_sealed = if round.accepted {
                    EVIDENCE_SATISFIED
                } else {
                    EVIDENCE_REFUTED
                };
                if sealed.map(|evidence| evidence.status.as_str()) != Some(expected_sealed) {
                    out.push(format!(
                        "{label}: sealed 证据必须是 {expected_sealed}（与棘轮裁决同一读数）"
                    ));
                }
                let expected_value = if round.accepted {
                    VERDICT_ACCEPTED_FOR_REVIEW
                } else {
                    VERDICT_REJECTED
                };
                if record.verdict.value != expected_value {
                    out.push(format!(
                        "{label}: 裁定 value 必须是 {expected_value}（证据满足 ⇔ 接受）"
                    ));
                }
            }
        }
        match (&round.invalidation, round.accepted) {
            (None, false) => {}
            (None, true) => out.push(format!("{label}: sealed 接受却缺仪器失效级联")),
            (Some(_), false) => out.push(format!("{label}: 未接受换代却记录仪器失效级联")),
            (Some(invalidation), true) => out.extend(
                instrument_invalidation_violations(invalidation)
                    .into_iter()
                    .map(|violation| format!("{label}: 失效级联：{violation}")),
            ),
        }
    }
    if let Some(last) = chain.rounds.last() {
        if chain.champion.digest() != last.champion_after_digest {
            out.push("末端冠军必须就是最后一轮发布的版本".into());
        }
        if chain.sealed_best != last.sealed_after {
            out.push(format!(
                "sealed_best={} 与最后一轮 sealed_after={} 不一致",
                chain.sealed_best, last.sealed_after
            ));
        }
    }
    if chain.links.len() != chain.rounds.len() {
        out.push(format!(
            "links.len()={} 与 rounds.len()={} 不一致",
            chain.links.len(),
            chain.rounds.len()
        ));
    }
    let mut prior = starting;
    for (index, link) in chain.links.iter().enumerate() {
        let label = format!("link[{}]", link.round);
        let Some(round) = chain.rounds.get(index) else {
            out.push(format!("{label}: 链接没有对应的轮次"));
            continue;
        };
        if link.round != round.round {
            out.push(format!(
                "{label}: round={} 与轮次 {} 不一致",
                link.round, round.round
            ));
        }
        let round_digest = sha256_text(&canonical(round));
        if link.round_digest != round_digest {
            out.push(format!("{label}: round_digest 不是本轮账本的重算摘要"));
        }
        if link.prior_link != prior {
            out.push(format!("{label}: prior_link 必须是上一条链摘要"));
        }
        let expected = sha256_text(&format!("{prior}|{round_digest}"));
        if link.link != expected {
            out.push(format!(
                "{label}: link 不是「上一条链摘要 + 本轮账本摘要」的重算摘要"
            ));
        }
        prior = link.link.clone();
    }
    if chain.chain_digest != prior {
        out.push("chain_digest 必须等于链尾摘要".into());
    }
    out
}

/// 从主链末端冠军算收敛读数：候选空间被完全覆盖才是固定点。
pub fn compute_convergence(chain: &RsiChain) -> RsiConvergence {
    let known = program_names();
    let unexplored = known
        .iter()
        .filter(|name| !chain.champion.has_program(name.as_str()))
        .count();
    // 显式结构默认（discipline 裁定）：尚无被接受轮 ⇒ 记 0（无此轮次），非静默兜底。
    let last_accepted_round = match chain.rounds.iter().rev().find(|round| round.accepted) {
        Some(round) => round.round,
        None => 0,
    };
    let mut tail_without_gain = 0u32;
    for round in chain.rounds.iter().rev() {
        if round.accepted {
            break;
        }
        tail_without_gain += 1;
    }
    let converged = unexplored == 0;
    let last_accepted = chain
        .rounds
        .last()
        .map(|round| round.accepted)
        .unwrap_or(false);
    let witness = format!(
        "末端冠军启用 {} / {} 条候选程序；未探索 {} 条；最后一轮 accepted={}；链尾连续无增益 {} 轮；{}",
        chain.champion.enabled.len(),
        known.len(),
        unexplored,
        last_accepted,
        tail_without_gain,
        if converged {
            "已到达固定点"
        } else {
            "仍有候选未探索"
        },
    );
    RsiConvergence {
        converged,
        unexplored_programs: unexplored,
        last_accepted_round,
        tail_without_gain,
        witness,
    }
}

fn least_squares_slope(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 2 {
        return 0.0;
    }
    let mean_x = (n as f64 - 1.0) / 2.0;
    let mean_y = values.iter().sum::<f64>() / n as f64;
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for (index, value) in values.iter().enumerate() {
        let x = index as f64;
        numerator += (x - mean_x) * (value - mean_y);
        denominator += (x - mean_x) * (x - mean_x);
    }
    if denominator == 0.0 {
        0.0
    } else {
        numerator / denominator
    }
}
