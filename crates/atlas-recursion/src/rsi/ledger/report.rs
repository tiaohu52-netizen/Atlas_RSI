use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::{RsiError, RsiRoundOutcome};
use crate::rsi::judge::{
    calibrate_judge, compute_judge_gain, judge_calibration_violations, judge_gain_violations,
    RsiJudgeCalibration, RsiJudgeGain,
};
use crate::rsi::policy::POLICY_RANDOM;

use super::chain::{
    compute_convergence, run_chain, rsi_chain_violations, RsiChain, RsiConvergence,
};
use super::criteria::{RsiC1, RsiC4, RsiC5};
use super::meta_utility::{
    compute_meta_utility, meta_utility_violations, RsiMetaUtility,
};
use super::request::RsiRequest;

/// 报告契约 id。
pub const SCHEMA_RSI_REPORT: &str = "atlas.rsi_report/1";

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
