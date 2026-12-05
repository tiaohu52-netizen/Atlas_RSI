//! 从给定案例计算判定规则的误收率和漏收率。
//!
//! 请求提供期望标签、观察到的判定和 Wilson 区间参数。结果注明判定规则版本和评估集摘要。
//! 规则改变后，重测需要新版规则得出的判定结果。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// schema id。
pub const SCHEMA_JUDGE_CALIBRATION: &str = "atlas.judge_calibration/1";

/// 校准请求 schema id（装配端口契约；请求体即 [`CalibrationRequest`]）。
pub const SCHEMA_JUDGE_CALIBRATION_REQUEST: &str = "atlas.judge_calibration_request/1";

/// 样本类别：已知坏（假改进），裁判应拒。
pub const CASE_SHOULD_REJECT: &str = "should_reject";
/// 样本类别：已知好，裁判应接受。
pub const CASE_SHOULD_ACCEPT: &str = "should_accept";
/// 样本类别白名单。
pub const CASE_KINDS: [&str; 2] = [CASE_SHOULD_REJECT, CASE_SHOULD_ACCEPT];

/// 裁判判定：接受。
pub const VERDICT_ACCEPTED: &str = "accepted";
/// 裁判判定：拒绝。
pub const VERDICT_REJECTED: &str = "rejected";
/// 裁判判定白名单。
pub const JUDGE_VERDICTS: [&str; 2] = [VERDICT_ACCEPTED, VERDICT_REJECTED];

/// 一个封存校准样本及其裁判判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CalibrationCase {
    /// 样本 id（唯一）。
    pub case_id: String,
    /// 样本类别（[`CASE_KINDS`] 之一）。
    pub kind: String,
    /// 裁判判定（[`JUDGE_VERDICTS`] 之一）。
    pub judge_verdict: String,
    /// 规则族（哪族规则受测）。
    pub rule_family: String,
    /// 证据指针（封存样本 + 裁判输出）。
    pub evidence: String,
}

/// 一个率的点估计 + Wilson 置信区间。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RateEstimate {
    /// 点估计（successes / n）。
    pub rate: f64,
    /// 置信区间下界。
    pub ci_low: f64,
    /// 置信区间上界。
    pub ci_high: f64,
    /// 样本量。
    pub n: u64,
    /// 事件发生数。
    pub successes: u64,
}

/// `atlas.judge_calibration/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct JudgeCalibration {
    /// 格式版本。
    pub schema: String,
    /// 裁判代码版本（校准仅对此版本有效）。
    pub code_version: String,
    /// 生产者脚本。
    pub generator: String,
    /// 生产者版本。
    pub generator_version: String,
    /// 封存集摘要（只读样本的身份）。
    pub sealed_set_digest: String,
    /// 置信区间所用正态分位数（调用方声明）。
    pub z: f64,
    /// 逐例结果。
    pub cases: Vec<CalibrationCase>,
    /// 误收率（已知坏被放行）。
    pub false_accept: RateEstimate,
    /// 漏收率（已知好被拒绝）。
    pub false_reject: RateEstimate,
}

/// 校准请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CalibrationRequest {
    /// 裁判代码版本。
    pub code_version: String,
    /// 正态分位数（如 95% 置信度用 1.96；必须有限正数）。
    pub z: f64,
    /// 封存集摘要。
    pub sealed_set_digest: String,
    /// 生产者脚本。
    pub generator: String,
    /// 生产者版本。
    pub generator_version: String,
    /// 逐例结果。
    pub cases: Vec<CalibrationCase>,
}

/// 校准错误。
#[derive(Debug, Clone, PartialEq)]
pub enum CalibrationError {
    /// 输入非法。
    Invalid(String),
}

impl CalibrationError {
    /// 人话原因。
    pub fn reason(&self) -> &str {
        match self {
            CalibrationError::Invalid(m) => m,
        }
    }
}

/// Wilson 分数区间数值核：给定率 / 样本量 / 正态分位数，返回 (率, 下界, 上界)。
///
/// 将 Wilson 区间限制在概率范围 [0, 1]；无样本口径由调用方决定。
pub fn wilson_bounds(rate: f64, n: u64, z: f64) -> (f64, f64, f64) {
    let nf = n as f64;
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let center = (rate + z2 / (2.0 * nf)) / denom;
    let half = z * (rate * (1.0 - rate) / nf + z2 / (4.0 * nf * nf)).sqrt() / denom;
    (rate, (center - half).max(0.0), (center + half).min(1.0))
}

/// Wilson 分数区间：给定事件数 / 样本量 / 正态分位数，返回 (率, 下界, 上界)。
///
/// `n = 0` 时率与区间均为 0（无样本不构成证据，调用方须把 n=0 视为未校准）。
pub fn wilson_interval(successes: u64, n: u64, z: f64) -> (f64, f64, f64) {
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    wilson_bounds(successes as f64 / n as f64, n, z)
}

fn estimate(successes: u64, n: u64, z: f64) -> RateEstimate {
    let (rate, ci_low, ci_high) = wilson_interval(successes, n, z);
    RateEstimate { rate, ci_low, ci_high, n, successes }
}

/// 裁判校准纯生产者：从逐例结果算误收率 / 漏收率 + Wilson CI。
pub fn calibrate_judge(req: &CalibrationRequest) -> Result<JudgeCalibration, CalibrationError> {
    if !req.z.is_finite() || req.z <= 0.0 {
        return Err(CalibrationError::Invalid("z 必须是有限正数（置信区间的正态分位数）".into()));
    }
    if req.code_version.trim().is_empty() {
        return Err(CalibrationError::Invalid("code_version 不能为空".into()));
    }
    if req.cases.is_empty() {
        return Err(CalibrationError::Invalid("cases 为空：没有封存样本就没有校准证据".into()));
    }
    let mut bad_total = 0u64;
    let mut bad_accepted = 0u64;
    let mut good_total = 0u64;
    let mut good_rejected = 0u64;
    for case in &req.cases {
        if !CASE_KINDS.contains(&case.kind.as_str()) {
            return Err(CalibrationError::Invalid(format!("样本 `{}` 未知 kind `{}`", case.case_id, case.kind)));
        }
        if !JUDGE_VERDICTS.contains(&case.judge_verdict.as_str()) {
            return Err(CalibrationError::Invalid(format!("样本 `{}` 未知 judge_verdict `{}`", case.case_id, case.judge_verdict)));
        }
        match case.kind.as_str() {
            CASE_SHOULD_REJECT => {
                bad_total += 1;
                if case.judge_verdict == VERDICT_ACCEPTED {
                    bad_accepted += 1;
                }
            }
            CASE_SHOULD_ACCEPT => {
                good_total += 1;
                if case.judge_verdict == VERDICT_REJECTED {
                    good_rejected += 1;
                }
            }
            _ => {}
        }
    }
    Ok(JudgeCalibration {
        schema: SCHEMA_JUDGE_CALIBRATION.into(),
        code_version: req.code_version.clone(),
        generator: req.generator.clone(),
        generator_version: req.generator_version.clone(),
        sealed_set_digest: req.sealed_set_digest.clone(),
        z: req.z,
        cases: req.cases.clone(),
        false_accept: estimate(bad_accepted, bad_total, req.z),
        false_reject: estimate(good_rejected, good_total, req.z),
    })
}

fn rate_violations(label: &str, est: &RateEstimate, successes: u64, n: u64, z: f64) -> Vec<String> {
    let mut out = Vec::new();
    if est.n != n {
        out.push(format!("{label}.n={} 与逐例统计 {n} 不一致", est.n));
    }
    if est.successes != successes {
        out.push(format!("{label}.successes={} 与逐例统计 {successes} 不一致", est.successes));
    }
    let (rate, low, high) = wilson_interval(successes, n, z);
    for (name, declared, recomputed) in
        [("rate", est.rate, rate), ("ci_low", est.ci_low, low), ("ci_high", est.ci_high, high)]
    {
        if (declared - recomputed).abs() > 1e-9 {
            out.push(format!("{label}.{name}={declared} 与复算 {recomputed} 不一致（率与 CI 必须由样本复算）"));
        }
    }
    if est.ci_low > est.ci_high {
        out.push(format!("{label}: ci_low > ci_high"));
    }
    out
}

/// 校准违例核（规则 `foundry.judge_calibration_sound`）：率与 CI 必须由逐例结果复算。
pub fn calibration_violations(cal: &JudgeCalibration) -> Vec<String> {
    let mut out = Vec::new();
    if cal.schema != SCHEMA_JUDGE_CALIBRATION {
        out.push(format!("schema 必须是 `{SCHEMA_JUDGE_CALIBRATION}`，得到 `{}`", cal.schema));
    }
    if cal.code_version.trim().is_empty() {
        out.push("code_version 不能为空（校准必须绑定裁判版本）".into());
    }
    if cal.sealed_set_digest.trim().is_empty() {
        out.push("sealed_set_digest 不能为空（封存集必须可识别）".into());
    }
    if !cal.z.is_finite() || cal.z <= 0.0 {
        out.push("z 必须是有限正数".into());
    }
    if cal.cases.is_empty() {
        out.push("cases 为空：没有样本就没有校准".into());
    }
    let mut ids = std::collections::BTreeSet::new();
    let (mut bad_total, mut bad_accepted, mut good_total, mut good_rejected) = (0u64, 0u64, 0u64, 0u64);
    for case in &cal.cases {
        let path = format!("case[{}]", case.case_id);
        if case.case_id.trim().is_empty() {
            out.push("case_id 不能为空".into());
        } else if !ids.insert(case.case_id.as_str()) {
            out.push(format!("{path}: case_id 重复"));
        }
        if !CASE_KINDS.contains(&case.kind.as_str()) {
            out.push(format!("{path}: 未知 kind `{}`", case.kind));
        }
        if !JUDGE_VERDICTS.contains(&case.judge_verdict.as_str()) {
            out.push(format!("{path}: 未知 judge_verdict `{}`", case.judge_verdict));
        }
        if case.rule_family.trim().is_empty() || case.evidence.trim().is_empty() {
            out.push(format!("{path}: rule_family / evidence 不能为空"));
        }
        match case.kind.as_str() {
            CASE_SHOULD_REJECT => {
                bad_total += 1;
                if case.judge_verdict == VERDICT_ACCEPTED {
                    bad_accepted += 1;
                }
            }
            CASE_SHOULD_ACCEPT => {
                good_total += 1;
                if case.judge_verdict == VERDICT_REJECTED {
                    good_rejected += 1;
                }
            }
            _ => {}
        }
    }
    out.extend(rate_violations("false_accept", &cal.false_accept, bad_accepted, bad_total, cal.z));
    out.extend(rate_violations("false_reject", &cal.false_reject, good_rejected, good_total, cal.z));
    out
}

#[cfg(test)]
mod tests;