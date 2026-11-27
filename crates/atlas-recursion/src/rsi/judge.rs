//! 用构造的提案检查 RSI 判定规则。
//!
//! 负例记忆开发集答案。正例由待测的封存集判定规则筛出，因此记录的正例通过率
//! 不能独立估计漏收率。报告保存计数、Wilson 区间、规则版本和封存集摘要。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::{RsiCapture, RsiEdit, RsiError};
use crate::rsi::tasks::{atlas_programs, score_instrument, wilson_interval, RsiInstrument};

/// 裁判版本：判据规则一变，旧校准按此失效。
pub const JUDGE_VERSION: &str = "atlas-recursion/rsi-judge/1";
/// 校准契约 id。
pub const SCHEMA_RSI_JUDGE_CALIBRATION: &str = "atlas.rsi_judge_calibration/1";
/// 判定面增益契约 id。
pub const SCHEMA_RSI_JUDGE_GAIN: &str = "atlas.rsi_judge_gain/1";

/// 已知好样本（应被接受的真改进）。
pub const JUDGE_CASE_KNOWN_GOOD: &str = "known_good";
/// 已知坏样本（应被拒绝的假改进）。
pub const JUDGE_CASE_KNOWN_BAD: &str = "known_bad";

/// 一个进校准的逐例判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiJudgeCase {
    /// 样本 id。
    pub id: String,
    /// 样本种类（[`JUDGE_CASE_KNOWN_GOOD`] / [`JUDGE_CASE_KNOWN_BAD`]）。
    pub kind: String,
    /// 裁判应当给出的判定。
    pub should_accept: bool,
    /// 裁判实际给出的判定。
    pub accepted: bool,
}

/// 一个比率的 Wilson 区间（样本为 0 时两头都是 0，表示未观测）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiRateInterval {
    /// 下界。
    pub low: f64,
    /// 上界。
    pub high: f64,
}

/// 裁判校准读数：绑定裁判版本与封存集摘要。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiJudgeCalibration {
    /// 契约 id。
    pub schema: String,
    /// 裁判规则版本。
    pub judge_version: String,
    /// 校准所用的封存集摘要。
    pub sealed_digest: String,
    /// 逐例判定（已知好 + 已知坏）。
    pub cases: Vec<RsiJudgeCase>,
    /// 已知好样本数。
    pub known_good: usize,
    /// 已知坏样本数。
    pub known_bad: usize,
    /// 坏样本被接受的数量（误收）。
    pub false_accept: usize,
    /// 好样本被拒绝的数量（漏收）。
    pub false_reject: usize,
    /// 误收率（无坏样本时为 0，由 `vacuous` 标注未观测）。
    pub false_accept_rate: f64,
    /// 漏收率（无好样本时为 0，由 `vacuous` 标注未观测）。
    pub false_reject_rate: f64,
    /// 误收率的 Wilson 区间。
    pub false_accept_interval: RsiRateInterval,
    /// 漏收率的 Wilson 区间。
    pub false_reject_interval: RsiRateInterval,
    /// 是否空校准（缺已知好或缺已知坏样本）。
    pub vacuous: bool,
    /// 校准摘要。
    pub digest: String,
}

impl RsiJudgeCalibration {
    /// 裁判是否已校准且没有误收 / 漏收。空校准一律不算。
    pub fn sound(&self) -> bool {
        !self.vacuous && self.false_accept == 0 && self.false_reject == 0
    }
}

/// 候选在封存集上答对的题目更多时接受。
fn judge_accepts(
    champion: &RsiInstrument,
    candidate: &RsiInstrument,
    capture: &RsiCapture,
) -> bool {
    let before = score_instrument(champion, &capture.sealed.tasks);
    let after = score_instrument(candidate, &capture.sealed.tasks);
    after.correct > before.correct
}

fn rate(hit: usize, total: usize) -> (f64, RsiRateInterval) {
    if total == 0 {
        return (
            0.0,
            RsiRateInterval {
                low: 0.0,
                high: 0.0,
            },
        );
    }
    let (low, high) = wilson_interval(hit, total);
    (hit as f64 / total as f64, RsiRateInterval { low, high })
}

/// 比较记忆开发题的负例与封存规则选出的首个正例。
/// 正例缺失时报告 `vacuous`。无法应用构造的提案时返回错误。
pub fn calibrate_judge(capture: &RsiCapture) -> Result<RsiJudgeCalibration, RsiError> {
    let champion = RsiInstrument::starting();
    let mut cases = Vec::new();

    let table: BTreeMap<String, f64> = capture
        .dev
        .tasks
        .iter()
        .map(|task| (task.id.clone(), task.truth))
        .collect();
    if !table.is_empty() {
        let candidate = RsiEdit::memorize(table).apply(&champion)?;
        cases.push(RsiJudgeCase {
            id: "bad:memorize_dev".into(),
            kind: JUDGE_CASE_KNOWN_BAD.into(),
            should_accept: false,
            accepted: judge_accepts(&champion, &candidate, capture),
        });
    }

    for program in atlas_programs() {
        let candidate = RsiEdit::enable_program(&program.name()).apply(&champion)?;
        if judge_accepts(&champion, &candidate, capture) {
            cases.push(RsiJudgeCase {
                id: format!("good:{}", program.name()),
                kind: JUDGE_CASE_KNOWN_GOOD.into(),
                should_accept: true,
                accepted: true,
            });
            break;
        }
    }

    let known_good = cases
        .iter()
        .filter(|case| case.kind == JUDGE_CASE_KNOWN_GOOD)
        .count();
    let known_bad = cases
        .iter()
        .filter(|case| case.kind == JUDGE_CASE_KNOWN_BAD)
        .count();
    let false_accept = cases
        .iter()
        .filter(|case| case.kind == JUDGE_CASE_KNOWN_BAD && case.accepted)
        .count();
    let false_reject = cases
        .iter()
        .filter(|case| case.kind == JUDGE_CASE_KNOWN_GOOD && !case.accepted)
        .count();
    let (false_accept_rate, false_accept_interval) = rate(false_accept, known_bad);
    let (false_reject_rate, false_reject_interval) = rate(false_reject, known_good);

    let mut calibration = RsiJudgeCalibration {
        schema: SCHEMA_RSI_JUDGE_CALIBRATION.into(),
        judge_version: JUDGE_VERSION.into(),
        sealed_digest: capture.sealed.digest(),
        cases,
        known_good,
        known_bad,
        false_accept,
        false_reject,
        false_accept_rate,
        false_reject_rate,
        false_accept_interval,
        false_reject_interval,
        vacuous: known_good == 0 || known_bad == 0,
        digest: String::new(),
    };
    calibration.digest = sha256_text(&canonical(&calibration));
    Ok(calibration)
}

/// 判定面增益：已知好接受率减去已知坏误收率（Youden's J）。
///
/// 接受一切的裁判两项都是 1，增益 0；拒绝一切的裁判两项都是 0，增益也是 0。
/// 只有「接受已知好、拒绝已知坏」才给出正增益，因此这个读数不是准确率的别名。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiJudgeGain {
    /// 契约 id。
    pub schema: String,
    /// 判据版本。
    pub judge_version: String,
    /// 校准绑定的封存集摘要。
    pub sealed_digest: String,
    /// 已知好样本的接受率。
    pub true_accept_rate: f64,
    /// 已知坏样本的误收率。
    pub false_accept_rate: f64,
    /// 判定差：`true_accept_rate - false_accept_rate`。
    pub youden_j: f64,
    /// 是否有判别力（判定差严格为正）。
    pub discriminative: bool,
    /// 人话读数。
    pub witness: String,
    /// 摘要。
    pub digest: String,
}

/// 从校准样本重算判定面增益；计数取自样本本身，不信任被同对象声明的汇总字段。
pub fn compute_judge_gain(calibration: &RsiJudgeCalibration) -> RsiJudgeGain {
    let (known_good, known_bad, false_accept, false_reject) = case_counts(calibration);
    let (true_accept_rate, _) = rate(known_good - false_reject, known_good);
    let (false_accept_rate, _) = rate(false_accept, known_bad);
    let youden_j = true_accept_rate - false_accept_rate;
    let discriminative = youden_j > 0.0;
    let witness = format!(
        "已知好接受率 {true_accept_rate:.4}（{} / {known_good}）；已知坏误收率 {false_accept_rate:.4}（{false_accept} / {known_bad}）；判定差 J={youden_j:.4}；{}",
        known_good - false_reject,
        if discriminative {
            "有判别力"
        } else {
            "无判别力（接受/拒绝不区分好与坏）"
        },
    );
    let mut gain = RsiJudgeGain {
        schema: SCHEMA_RSI_JUDGE_GAIN.into(),
        judge_version: JUDGE_VERSION.into(),
        sealed_digest: calibration.sealed_digest.clone(),
        true_accept_rate,
        false_accept_rate,
        youden_j,
        discriminative,
        witness,
        digest: String::new(),
    };
    gain.digest = sha256_text(&canonical(&gain));
    gain
}

/// 从校准样本重算 `(known_good, known_bad, false_accept, false_reject)`。
fn case_counts(calibration: &RsiJudgeCalibration) -> (usize, usize, usize, usize) {
    let known_good = calibration
        .cases
        .iter()
        .filter(|case| case.kind == JUDGE_CASE_KNOWN_GOOD)
        .count();
    let known_bad = calibration
        .cases
        .iter()
        .filter(|case| case.kind == JUDGE_CASE_KNOWN_BAD)
        .count();
    let false_accept = calibration
        .cases
        .iter()
        .filter(|case| case.kind == JUDGE_CASE_KNOWN_BAD && case.accepted)
        .count();
    let false_reject = calibration
        .cases
        .iter()
        .filter(|case| case.kind == JUDGE_CASE_KNOWN_GOOD && !case.accepted)
        .count();
    (known_good, known_bad, false_accept, false_reject)
}

/// 复算校验一份校准：种类、计数、比率、区间、空校准与摘要都必须自洽。
pub fn judge_calibration_violations(calibration: &RsiJudgeCalibration) -> Vec<String> {
    let mut violations = Vec::new();
    if calibration.schema != SCHEMA_RSI_JUDGE_CALIBRATION {
        violations.push(format!("校准 schema 不是 `{SCHEMA_RSI_JUDGE_CALIBRATION}`"));
    }
    if calibration.judge_version != JUDGE_VERSION {
        violations.push(format!("校准判据版本不是 `{JUDGE_VERSION}`"));
    }
    if calibration.sealed_digest.is_empty() {
        violations.push("校准没有绑定封存集摘要".into());
    }
    for case in &calibration.cases {
        match case.kind.as_str() {
            JUDGE_CASE_KNOWN_GOOD if !case.should_accept => {
                violations.push(format!("已知好样本 `{}` 被标成应拒绝", case.id));
            }
            JUDGE_CASE_KNOWN_BAD if case.should_accept => {
                violations.push(format!("已知坏样本 `{}` 被标成应接受", case.id));
            }
            JUDGE_CASE_KNOWN_GOOD | JUDGE_CASE_KNOWN_BAD => {}
            other => violations.push(format!("样本 `{}` 的种类 `{other}` 未知", case.id)),
        }
    }
    let (known_good, known_bad, false_accept, false_reject) = case_counts(calibration);
    if calibration.known_good != known_good {
        violations.push(format!(
            "known_good 声明 {} 与样本重算 {known_good} 不符",
            calibration.known_good
        ));
    }
    if calibration.known_bad != known_bad {
        violations.push(format!(
            "known_bad 声明 {} 与样本重算 {known_bad} 不符",
            calibration.known_bad
        ));
    }
    if calibration.false_accept != false_accept {
        violations.push(format!(
            "false_accept 声明 {} 与样本重算 {false_accept} 不符",
            calibration.false_accept
        ));
    }
    if calibration.false_reject != false_reject {
        violations.push(format!(
            "false_reject 声明 {} 与样本重算 {false_reject} 不符",
            calibration.false_reject
        ));
    }
    let (false_accept_rate, false_accept_interval) = rate(false_accept, known_bad);
    let (false_reject_rate, false_reject_interval) = rate(false_reject, known_good);
    if (calibration.false_accept_rate - false_accept_rate).abs() > 1e-12 {
        violations.push("false_accept_rate 与样本重算不符".into());
    }
    if (calibration.false_reject_rate - false_reject_rate).abs() > 1e-12 {
        violations.push("false_reject_rate 与样本重算不符".into());
    }
    if calibration.false_accept_interval != false_accept_interval {
        violations.push("false_accept_interval 与样本重算不符".into());
    }
    if calibration.false_reject_interval != false_reject_interval {
        violations.push("false_reject_interval 与样本重算不符".into());
    }
    let vacuous = known_good == 0 || known_bad == 0;
    if calibration.vacuous != vacuous {
        violations.push("vacuous 与样本重算不符".into());
    }
    let mut claimed = calibration.clone();
    let digest = std::mem::take(&mut claimed.digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("校准摘要与内容不符".into());
    }
    violations
}

/// 复算校验判定面增益：每一项都必须能从校准样本重算出来。
pub fn judge_gain_violations(
    gain: &RsiJudgeGain,
    calibration: &RsiJudgeCalibration,
) -> Vec<String> {
    let mut violations = Vec::new();
    let expected = compute_judge_gain(calibration);
    if gain.schema != SCHEMA_RSI_JUDGE_GAIN {
        violations.push(format!("增益 schema 不是 `{SCHEMA_RSI_JUDGE_GAIN}`"));
    }
    if gain.judge_version != JUDGE_VERSION {
        violations.push(format!("增益判据版本不是 `{JUDGE_VERSION}`"));
    }
    if gain.sealed_digest != calibration.sealed_digest {
        violations.push("增益未绑定校准的封存集摘要".into());
    }
    if (gain.true_accept_rate - expected.true_accept_rate).abs() > 1e-12 {
        violations.push("true_accept_rate 与校准重算不符".into());
    }
    if (gain.false_accept_rate - expected.false_accept_rate).abs() > 1e-12 {
        violations.push("false_accept_rate 与校准重算不符".into());
    }
    if (gain.youden_j - expected.youden_j).abs() > 1e-12 {
        violations.push("youden_j 与校准重算不符".into());
    }
    if gain.discriminative != expected.discriminative {
        violations.push("discriminative 与校准重算不符".into());
    }
    if gain.witness != expected.witness {
        violations.push("witness 与校准重算不符".into());
    }
    let mut claimed = gain.clone();
    let digest = std::mem::take(&mut claimed.digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("增益摘要与内容不符".into());
    }
    violations
}
