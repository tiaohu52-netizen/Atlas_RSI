//! 铸造厂规则：回收报告、跑批分类与一阶可识别性证书。
//!
//! - `foundry.truth_recovery`：报告声明的每个 `recovered` / `mismatch` 必须与
//!   `(measured, expected, tolerance)` 三要素一致；null 对照不得产生效应结论；
//!   计数必须与逐行重算相等；容差来源与真值指针必须存在。
//! - `foundry.fuzz_classification`：采样结局分类与覆盖可重算。
//! - `foundry.identifiability_sound`：参数块的 `measured_rank + gauge_dim = ambient_dim`
//!   必须配平，状态必须由三元组重算一致——这是「测得到的维数 = 规范不变的维数」的账。
//! - `foundry.axis_realized`：每个声明轴至少有一对单轴孪生，且两侧前向指纹必须不同；
//!   指纹相同即该轴没有进入计算图。
//! - `foundry.killrate_sound`：杀伤率台账的计数必须等于逐条 verdict 统计，vacuous
//!   列表必须与 verdict=vacuous 的检查一一对应——放行的检查不能藏在计数里。

use crate::report::{violation, Violation};
use atlas_foundry::{
    axis_twin_violations, calibration_violations, cast_violations, emergent_violations,
    fuzz_violations, identifiability_violations, killrate_summary_violations, killrate_violations,
    recovery_violations, substitution_violations, validation_report_violations, AxisTwins, CastReport,
    EmergentValidationReport, FoundryReport, FuzzReport, Identifiability, JudgeCalibration,
    KillrateReport, KillrateSummary, SubstitutionCertificate, ValidationReport,
    SCHEMA_DECLARE_VALIDATION, SCHEMA_MATH_VALIDATION,
};
use serde_json::Value;

pub(crate) const ID_FOUNDRY_TRUTH_RECOVERY: &str = "foundry.truth_recovery";
pub(crate) const TH_FOUNDRY_TRUTH_RECOVERY: &str =
    "每条 recovered/mismatch 必须与 measured/expected/tolerance 三要素重算一致（容差 > 0），null 行效应结论数必须 ≤ 0，计数与逐行重算的差必须 ≤ 0";
pub(crate) const FIX_FOUNDRY_TRUTH_RECOVERY: &str =
    "重新运行 model_foundry 回收脚本；按 atlas.planted_truth/1 修正容差与真值指针，不要手工改状态";

pub(crate) const ID_FOUNDRY_FUZZ_CLASSIFICATION: &str = "foundry.fuzz_classification";
pub(crate) const TH_FOUNDRY_FUZZ_CLASSIFICATION: &str =
    "每条采样必须有 1 个白名单结局；ok 必附回收报告摘要，honest_refusal 必附原因且无报告；计数/覆盖与逐例重算的差必须 ≤ 0，cases_per_hour 与 elapsed_ms 重算的偏差必须 ≤ 1e-6";
pub(crate) const FIX_FOUNDRY_FUZZ_CLASSIFICATION: &str =
    "重新运行 model_foundry.py fuzz；结局由管线真实结果决定，不要手工改 outcome 或计数";

pub(crate) const ID_FOUNDRY_IDENTIFIABILITY_SOUND: &str = "foundry.identifiability_sound";
pub(crate) const TH_FOUNDRY_IDENTIFIABILITY_SOUND: &str =
    "差额必须为 0：measured_rank + gauge_dim ≤ ambient_dim，且 status 必须由 (ambient_dim, gauge_dim, measured_rank) 重算一致（identifiable ⇔ rank = ambient − gauge）；结构 id 重复数必须 ≤ 0";
pub(crate) const FIX_FOUNDRY_IDENTIFIABILITY_SOUND: &str =
    "重新运行 model_foundry.py 导出 identifiability 证书；维数由结构形状与测量不变量直接算出，不要手填";

pub(crate) const ID_FOUNDRY_AXIS_REALIZED: &str = "foundry.axis_realized";
pub(crate) const TH_FOUNDRY_AXIS_REALIZED: &str =
    "每个声明轴至少有一对单轴孪生；孪生两侧的前向指纹必须不同，realized 必须与指纹重算一致，违例数必须为 0";
pub(crate) const FIX_FOUNDRY_AXIS_REALIZED: &str =
    "让生成器与装载路径真正实现该轴（工件写 bias / 实例级前向），或把该轴从声明里移除；不要改指纹";

pub(crate) fn check_foundry_truth_recovery(value: &Value) -> Vec<Violation> {
    let report: FoundryReport = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => {
            return vec![violation(
                ID_FOUNDRY_TRUTH_RECOVERY,
                TH_FOUNDRY_TRUTH_RECOVERY,
                FIX_FOUNDRY_TRUTH_RECOVERY,
                &format!("无法按 atlas.foundry_report/1 解析：{error}"),
            )]
        }
    };
    recovery_violations(&report)
        .into_iter()
        .map(|message| {
            violation(
                ID_FOUNDRY_TRUTH_RECOVERY,
                TH_FOUNDRY_TRUTH_RECOVERY,
                FIX_FOUNDRY_TRUTH_RECOVERY,
                &message,
            )
        })
        .collect()
}

pub(crate) fn check_foundry_fuzz_classification(value: &Value) -> Vec<Violation> {
    let report: FuzzReport = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => {
            return vec![violation(
                ID_FOUNDRY_FUZZ_CLASSIFICATION,
                TH_FOUNDRY_FUZZ_CLASSIFICATION,
                FIX_FOUNDRY_FUZZ_CLASSIFICATION,
                &format!("无法按 atlas.fuzz_report/1 解析：{error}"),
            )]
        }
    };
    fuzz_violations(&report)
        .into_iter()
        .map(|message| {
            violation(
                ID_FOUNDRY_FUZZ_CLASSIFICATION,
                TH_FOUNDRY_FUZZ_CLASSIFICATION,
                FIX_FOUNDRY_FUZZ_CLASSIFICATION,
                &message,
            )
        })
        .collect()
}

pub(crate) fn check_foundry_identifiability(value: &Value) -> Vec<Violation> {
    let cert: Identifiability = match serde_json::from_value(value.clone()) {
        Ok(cert) => cert,
        Err(error) => {
            return vec![violation(
                ID_FOUNDRY_IDENTIFIABILITY_SOUND,
                TH_FOUNDRY_IDENTIFIABILITY_SOUND,
                FIX_FOUNDRY_IDENTIFIABILITY_SOUND,
                &format!("无法按 atlas.identifiability/1 解析：{error}"),
            )]
        }
    };
    identifiability_violations(&cert)
        .into_iter()
        .map(|message| {
            violation(
                ID_FOUNDRY_IDENTIFIABILITY_SOUND,
                TH_FOUNDRY_IDENTIFIABILITY_SOUND,
                FIX_FOUNDRY_IDENTIFIABILITY_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) fn check_foundry_axis_realized(value: &Value) -> Vec<Violation> {
    let twins: AxisTwins = match serde_json::from_value(value.clone()) {
        Ok(twins) => twins,
        Err(error) => {
            return vec![violation(
                ID_FOUNDRY_AXIS_REALIZED,
                TH_FOUNDRY_AXIS_REALIZED,
                FIX_FOUNDRY_AXIS_REALIZED,
                &format!("无法按 atlas.foundry_axis_twins/1 解析：{error}"),
            )]
        }
    };
    axis_twin_violations(&twins)
        .into_iter()
        .map(|message| {
            violation(
                ID_FOUNDRY_AXIS_REALIZED,
                TH_FOUNDRY_AXIS_REALIZED,
                FIX_FOUNDRY_AXIS_REALIZED,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_FOUNDRY_MATH_VALIDATION: &str = "foundry.math_validation_sound";
pub(crate) const TH_FOUNDRY_MATH_VALIDATION: &str =
    "计数差必须为 0（计数 = 行统计）；recovered 必须满足 |measured-reference| <= tolerance，mismatch 必须 > tolerance；未判定必须带原因与 spec_digest，违例数必须为 0";
pub(crate) const FIX_FOUNDRY_MATH_VALIDATION: &str =
    "重跑 validate，或修正报告里的计数/状态；不要为了让计数对齐而改 measured 或 tolerance";

pub(crate) fn check_foundry_math_validation(value: &Value) -> Vec<Violation> {
    let report: ValidationReport = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => {
            return vec![violation(
                ID_FOUNDRY_MATH_VALIDATION,
                TH_FOUNDRY_MATH_VALIDATION,
                FIX_FOUNDRY_MATH_VALIDATION,
                &format!("无法按 atlas.foundry_math_validation/1 解析：{error}"),
            )]
        }
    };
    validation_report_violations(SCHEMA_MATH_VALIDATION, &report)
        .into_iter()
        .map(|message| {
            violation(
                ID_FOUNDRY_MATH_VALIDATION,
                TH_FOUNDRY_MATH_VALIDATION,
                FIX_FOUNDRY_MATH_VALIDATION,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_FOUNDRY_DECLARE_VALIDATION: &str = "foundry.declare_validation_sound";
pub(crate) const TH_FOUNDRY_DECLARE_VALIDATION: &str =
    "计数差必须为 0；recovered 必须满足 |measured-reference| <= tolerance；undetermined 必须带原因与 spec_digest，违例数必须为 0";
pub(crate) const FIX_FOUNDRY_DECLARE_VALIDATION: &str =
    "重跑 validate-declare；不得把 undetermined 手工改写成 recovered";

pub(crate) fn check_foundry_declare_validation(value: &Value) -> Vec<Violation> {
    let report: ValidationReport = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => {
            return vec![violation(
                ID_FOUNDRY_DECLARE_VALIDATION,
                TH_FOUNDRY_DECLARE_VALIDATION,
                FIX_FOUNDRY_DECLARE_VALIDATION,
                &format!("无法按 atlas.foundry_declare_validation/1 解析：{error}"),
            )]
        }
    };
    validation_report_violations(SCHEMA_DECLARE_VALIDATION, &report)
        .into_iter()
        .map(|message| {
            violation(
                ID_FOUNDRY_DECLARE_VALIDATION,
                TH_FOUNDRY_DECLARE_VALIDATION,
                FIX_FOUNDRY_DECLARE_VALIDATION,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_FOUNDRY_EMERGENT_VALIDATION: &str = "foundry.emergent_validation_sound";
pub(crate) const TH_FOUNDRY_EMERGENT_VALIDATION: &str =
    "每个 target 的 chain 长度必须 >= 1；计数差必须为 0；状态与容差必须自洽，违例数必须为 0";
pub(crate) const FIX_FOUNDRY_EMERGENT_VALIDATION: &str =
    "重跑 validate-emergent；不要删 target 或合并行来凑计数";

pub(crate) fn check_foundry_emergent_validation(value: &Value) -> Vec<Violation> {
    let report: EmergentValidationReport = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => {
            return vec![violation(
                ID_FOUNDRY_EMERGENT_VALIDATION,
                TH_FOUNDRY_EMERGENT_VALIDATION,
                FIX_FOUNDRY_EMERGENT_VALIDATION,
                &format!("无法按 atlas.foundry_emergent_validation/1 解析：{error}"),
            )]
        }
    };
    emergent_violations(&report)
        .into_iter()
        .map(|message| {
            violation(
                ID_FOUNDRY_EMERGENT_VALIDATION,
                TH_FOUNDRY_EMERGENT_VALIDATION,
                FIX_FOUNDRY_EMERGENT_VALIDATION,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_FOUNDRY_CAST_REPORT: &str = "foundry.cast_report_sound";
pub(crate) const TH_FOUNDRY_CAST_REPORT: &str =
    "attempted 与结果数之差必须为 0；三种 verdict 计数差必须为 0；cast 的 config_mismatches 长度必须为 0 且带 artifact_digest 与 realized_axes，违例数必须为 0";
pub(crate) const FIX_FOUNDRY_CAST_REPORT: &str =
    "重跑 cast；config 不一致或 realization 缺失的工件不得记为 cast";

pub(crate) fn check_foundry_cast_report(value: &Value) -> Vec<Violation> {
    let report: CastReport = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => {
            return vec![violation(
                ID_FOUNDRY_CAST_REPORT,
                TH_FOUNDRY_CAST_REPORT,
                FIX_FOUNDRY_CAST_REPORT,
                &format!("无法按 atlas.foundry_cast_report/1 解析：{error}"),
            )]
        }
    };
    cast_violations(&report)
        .into_iter()
        .map(|message| {
            violation(
                ID_FOUNDRY_CAST_REPORT,
                TH_FOUNDRY_CAST_REPORT,
                FIX_FOUNDRY_CAST_REPORT,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_FOUNDRY_KILLRATE_SOUND: &str = "foundry.killrate_sound";
pub(crate) const TH_FOUNDRY_KILLRATE_SOUND: &str =
    "checks 必须 > 0；checks/killed/vacuous/skipped 四个计数与逐条 verdict 统计的差必须为 0；vacuous 列表必须与 verdict=vacuous 的检查一一对应（差 0 处）；skipped 必须带原因、vacuous 必须带变体说明";
pub(crate) const FIX_FOUNDRY_KILLRATE_SOUND: &str =
    "重跑 `foundry_fictional.py killrate`；计数与 vacuous 列表由逐条结果生成，不要手改；杀不掉的检查要么补夹具，要么修规则";

pub(crate) fn check_foundry_killrate_sound(value: &Value) -> Vec<Violation> {
    let report: KillrateReport = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => {
            return vec![violation(
                ID_FOUNDRY_KILLRATE_SOUND,
                TH_FOUNDRY_KILLRATE_SOUND,
                FIX_FOUNDRY_KILLRATE_SOUND,
                &format!("无法按 atlas.foundry_killrate/1 解析：{error}"),
            )]
        }
    };
    killrate_violations(&report)
        .into_iter()
        .map(|message| {
            violation(
                ID_FOUNDRY_KILLRATE_SOUND,
                TH_FOUNDRY_KILLRATE_SOUND,
                FIX_FOUNDRY_KILLRATE_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_FOUNDRY_KILLRATE_SUMMARY_SOUND: &str = "foundry.killrate_summary_sound";
pub(crate) const TH_FOUNDRY_KILLRATE_SUMMARY_SOUND: &str =
    "declared_families 必须非空、无空名、无重复；每份内嵌台账自身必须自洽（与 foundry.killrate_sound 同口径）；族名单按声明顺序；逐族 checks/killed/vacuous/skipped 必须等于台账逐条重算且 checks=killed+vacuous+skipped；vacuous_pointers 与 reports 必须与台账一致；声明了却没有台账检查的族必须进 uncovered_families；all_vacuous_zero 只在「声明族非空＋无缺报告族＋各族 vacuous=0」时为 true；counts 六项必须等于逐族之和；provenance 必须与内嵌请求一致";
pub(crate) const FIX_FOUNDRY_KILLRATE_SUMMARY_SOUND: &str =
    "重跑 `foundry.summarize_killrate`；变异声明与逐族台账由调用方供给，核不发明变异也不补台账；空转的族要么补夹具要么修规则，缺报告的族必须补台账，不要手改计数或 all_vacuous_zero";

pub(crate) fn check_foundry_killrate_summary_sound(value: &Value) -> Vec<Violation> {
    let summary: KillrateSummary = match serde_json::from_value(value.clone()) {
        Ok(summary) => summary,
        Err(error) => {
            return vec![violation(
                ID_FOUNDRY_KILLRATE_SUMMARY_SOUND,
                TH_FOUNDRY_KILLRATE_SUMMARY_SOUND,
                FIX_FOUNDRY_KILLRATE_SUMMARY_SOUND,
                &format!("无法按 atlas.foundry_killrate_summary/1 解析：{error}"),
            )]
        }
    };
    killrate_summary_violations(&summary)
        .into_iter()
        .map(|message| {
            violation(
                ID_FOUNDRY_KILLRATE_SUMMARY_SOUND,
                TH_FOUNDRY_KILLRATE_SUMMARY_SOUND,
                FIX_FOUNDRY_KILLRATE_SUMMARY_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_FOUNDRY_JUDGE_CALIBRATION_SOUND: &str = "foundry.judge_calibration_sound";
pub(crate) const TH_FOUNDRY_JUDGE_CALIBRATION_SOUND: &str =
    "cases 必须 > 0；false_accept/false_reject 的 rate 与 CI 必须由 cases 逐条重算一致（偏差 ≤ 1e-9）；z 必须有限且 > 0，code_version 与 sealed_set_digest 必须非空";
pub(crate) const FIX_FOUNDRY_JUDGE_CALIBRATION_SOUND: &str =
    "重跑 `foundry.calibrate_judge`；误收率/漏收率与置信区间由封存集逐例 verdict 生成，不要手改 rate 或 CI";

pub(crate) fn check_foundry_judge_calibration_sound(value: &Value) -> Vec<Violation> {
    let cal: JudgeCalibration = match serde_json::from_value(value.clone()) {
        Ok(cal) => cal,
        Err(error) => {
            return vec![violation(
                ID_FOUNDRY_JUDGE_CALIBRATION_SOUND,
                TH_FOUNDRY_JUDGE_CALIBRATION_SOUND,
                FIX_FOUNDRY_JUDGE_CALIBRATION_SOUND,
                &format!("无法按 atlas.judge_calibration/1 解析：{error}"),
            )]
        }
    };
    calibration_violations(&cal)
        .into_iter()
        .map(|message| {
            violation(
                ID_FOUNDRY_JUDGE_CALIBRATION_SOUND,
                TH_FOUNDRY_JUDGE_CALIBRATION_SOUND,
                FIX_FOUNDRY_JUDGE_CALIBRATION_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_FOUNDRY_SUBSTITUTION_SOUND: &str = "foundry.substitution_sound";
pub(crate) const TH_FOUNDRY_SUBSTITUTION_SOUND: &str =
    "rows 必须 > 0；每量 verdict 必须由四条判据（独立真值/单轴孪生指纹/真实锚点留出对账/适用域显式）+ 域成员关系复算一致（域内 recovered，域外 undetermined，不外推）；counts 与逐行重算的差必须为 0；spec_digest/anchor_digest 必须非空";
pub(crate) const FIX_FOUNDRY_SUBSTITUTION_SOUND: &str =
    "重跑 `foundry.substitute`；verdict 与 counts 由逐量判据生成，不要手改；域外或缺证据的量记 undetermined，不得外推成 recovered";

pub(crate) fn check_foundry_substitution_sound(value: &Value) -> Vec<Violation> {
    let cert: SubstitutionCertificate = match serde_json::from_value(value.clone()) {
        Ok(cert) => cert,
        Err(error) => {
            return vec![violation(
                ID_FOUNDRY_SUBSTITUTION_SOUND,
                TH_FOUNDRY_SUBSTITUTION_SOUND,
                FIX_FOUNDRY_SUBSTITUTION_SOUND,
                &format!("无法按 atlas.substitution_certificate/1 解析：{error}"),
            )]
        }
    };
    substitution_violations(&cert)
        .into_iter()
        .map(|message| {
            violation(
                ID_FOUNDRY_SUBSTITUTION_SOUND,
                TH_FOUNDRY_SUBSTITUTION_SOUND,
                FIX_FOUNDRY_SUBSTITUTION_SOUND,
                &message,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests;
