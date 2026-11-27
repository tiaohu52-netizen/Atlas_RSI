//! Soundness checks for continuous equivalence and unified specimen laboratory reports.

use serde_json::Value;

use crate::report::{violation, Violation};

pub(crate) const ID_CONTINUOUS_EQUIVALENCE_SOUND: &str = "equivalence.continuous_sound";
pub(crate) const TH_CONTINUOUS_EQUIVALENCE_SOUND: &str =
    "连续等价报告必须遵守 P0-P4 精度纪律（P3/P4 不得标记为 certified）、区间下界 ≤ 上界且跨区域保持 branch_dependence 声明";
pub(crate) const FIX_CONTINUOUS_EQUIVALENCE_SOUND: &str =
    "通过 continuous_equivalence Worker 重算并确保 P1/P2 精度标签、有效区间及跨区域结构声明完整";

pub(crate) const ID_PAPER_REPORT_SOUND: &str = "specimen.paper_sound";
pub(crate) const TH_PAPER_REPORT_SOUND: &str =
    "论文复现报告必须遵守 P0-P4 层级（P3/P4 不得标为 certified）、安抚剂零误报（false_positive=0）、反例零误收且 ArtifactRef/回执非自指有效";
pub(crate) const FIX_PAPER_REPORT_SOUND: &str =
    "通过 paper_gauntlet Worker 重算并补齐独立真值三联判据、有效 P0-P4 精度等级及内容寻址回执";

pub(crate) const ID_HYBRID_REPORT_SOUND: &str = "specimen.hybrid_sound";
pub(crate) const TH_HYBRID_REPORT_SOUND: &str =
    "混成 Transformer 与在线 Diff-Certification 报告必须遵守 P0-P4 认证分级，certified 须伴随严格正余量，refuted 须附具体反例见证，且 ArtifactRef 有效";
pub(crate) const FIX_HYBRID_REPORT_SOUND: &str =
    "通过 specimen_transformer 或 live_probe Worker 重算并确认 P0-P4 精度、margin_to_flip_headroom 与反例见证一致性";

fn check_interval_map(map: &serde_json::Map<String, Value>, prefix: &str, out: &mut Vec<Violation>) {
    for (name, interval) in map {
        let Some(lo) = interval.get("lower").and_then(Value::as_f64) else {
            out.push(violation(
                ID_CONTINUOUS_EQUIVALENCE_SOUND,
                TH_CONTINUOUS_EQUIVALENCE_SOUND,
                FIX_CONTINUOUS_EQUIVALENCE_SOUND,
                &format!("{prefix}.{name} 缺少数值下界 lower"),
            ));
            continue;
        };
        let Some(hi) = interval.get("upper").and_then(Value::as_f64) else {
            out.push(violation(
                ID_CONTINUOUS_EQUIVALENCE_SOUND,
                TH_CONTINUOUS_EQUIVALENCE_SOUND,
                FIX_CONTINUOUS_EQUIVALENCE_SOUND,
                &format!("{prefix}.{name} 缺少数值上界 upper"),
            ));
            continue;
        };
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            out.push(violation(
                ID_CONTINUOUS_EQUIVALENCE_SOUND,
                TH_CONTINUOUS_EQUIVALENCE_SOUND,
                FIX_CONTINUOUS_EQUIVALENCE_SOUND,
                &format!("{prefix}.{name} 区间非法：[{lo}, {hi}]"),
            ));
        }
    }
}

pub(crate) fn check_continuous_equivalence_sound(value: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let precision = value.get("precision").and_then(Value::as_str).unwrap_or("");
    if !matches!(precision, "P0" | "P1" | "P2" | "P3" | "P4") {
        out.push(violation(
            ID_CONTINUOUS_EQUIVALENCE_SOUND,
            TH_CONTINUOUS_EQUIVALENCE_SOUND,
            FIX_CONTINUOUS_EQUIVALENCE_SOUND,
            &format!("precision `{precision}` 不是 P0..P4 之一"),
        ));
    }
    let status = value.get("status").and_then(Value::as_str).unwrap_or("");
    if status == "certified" && !matches!(precision, "P0" | "P1" | "P2") {
        out.push(violation(
            ID_CONTINUOUS_EQUIVALENCE_SOUND,
            TH_CONTINUOUS_EQUIVALENCE_SOUND,
            FIX_CONTINUOUS_EQUIVALENCE_SOUND,
            &format!("精度层级 `{precision}` 只能提议或验证，不得定为 certified"),
        ));
    }
    if let Some(sensitivities) = value.get("sensitivities").and_then(Value::as_object) {
        check_interval_map(sensitivities, "sensitivities", &mut out);
    }
    if let Some(regions) = value.get("per_region").and_then(Value::as_array) {
        for (idx, region) in regions.iter().enumerate() {
            if let Some(sens) = region.get("sensitivity").and_then(Value::as_object) {
                check_interval_map(sens, &format!("per_region[{idx}].sensitivity"), &mut out);
            }
        }
    }
    if value.get("action").and_then(Value::as_str) == Some("regional_attribution") {
        let has_branch_decl = value
            .pointer("/cross_region/branch_dependence")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        if !has_branch_decl {
            out.push(violation(
                ID_CONTINUOUS_EQUIVALENCE_SOUND,
                TH_CONTINUOUS_EQUIVALENCE_SOUND,
                FIX_CONTINUOUS_EQUIVALENCE_SOUND,
                "regional_attribution 缺少 cross_region.branch_dependence 声明",
            ));
        }
    }
    if let Some(artifact_ref) = value.get("artifact_ref") {
        if let Ok(parsed) = serde_json::from_value::<atlas_capability::ArtifactRef>(artifact_ref.clone()) {
            for err in parsed.violations() {
                out.push(violation(
                    ID_CONTINUOUS_EQUIVALENCE_SOUND,
                    TH_CONTINUOUS_EQUIVALENCE_SOUND,
                    FIX_CONTINUOUS_EQUIVALENCE_SOUND,
                    &format!("artifact_ref 不合约：{err}"),
                ));
            }
        } else {
            out.push(violation(
                ID_CONTINUOUS_EQUIVALENCE_SOUND,
                TH_CONTINUOUS_EQUIVALENCE_SOUND,
                FIX_CONTINUOUS_EQUIVALENCE_SOUND,
                "artifact_ref 无法按 atlas.artifact_ref/1 解析",
            ));
        }
    }
    out
}

fn check_named_artifact_ref(
    value: &Value,
    field: &str,
    rule_id: &str,
    threshold: &str,
    remediation: &str,
    out: &mut Vec<Violation>,
) -> Option<String> {
    let raw = value.get(field)?;
    match serde_json::from_value::<atlas_capability::ArtifactRef>(raw.clone()) {
        Ok(parsed) => {
            for err in parsed.violations() {
                out.push(violation(rule_id, threshold, remediation, &format!("{field} 不合约：{err}")));
            }
            Some(parsed.digest)
        }
        Err(_) => {
            out.push(violation(
                rule_id,
                threshold,
                remediation,
                &format!("{field} 无法按 atlas.artifact_ref/1 解析"),
            ));
            None
        }
    }
}

fn check_paper_artifact_ref(value: &Value, field: &str, out: &mut Vec<Violation>) -> Option<String> {
    check_named_artifact_ref(
        value,
        field,
        ID_PAPER_REPORT_SOUND,
        TH_PAPER_REPORT_SOUND,
        FIX_PAPER_REPORT_SOUND,
        out,
    )
}

pub(crate) fn check_paper_report_sound(value: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    if value.get("family").and_then(Value::as_str) != Some("paper") {
        return out;
    }

    let precision = value.get("precision").and_then(Value::as_str).unwrap_or("");
    if !matches!(precision, "P0" | "P1" | "P2" | "P3" | "P4") {
        out.push(violation(
            ID_PAPER_REPORT_SOUND,
            TH_PAPER_REPORT_SOUND,
            FIX_PAPER_REPORT_SOUND,
            &format!("paper precision `{precision}` 不是 P0..P4 之一"),
        ));
    }
    let status = value.get("status").and_then(Value::as_str).unwrap_or("");
    if status == "certified" && !matches!(precision, "P0" | "P1" | "P2") {
        out.push(violation(
            ID_PAPER_REPORT_SOUND,
            TH_PAPER_REPORT_SOUND,
            FIX_PAPER_REPORT_SOUND,
            &format!("精度层级 `{precision}` 只能提议或验证，不得标记为 certified"),
        ));
    }

    let action = value.get("action").and_then(Value::as_str).unwrap_or("");
    if matches!(action, "run_triplet" | "run_paper") && (status == "scored" || value.pointer("/scores/qualified").and_then(Value::as_bool) == Some(true)) {
        let fp = value
            .pointer("/scores/scores/false_positive/count")
            .and_then(Value::as_u64)
            .unwrap_or(1);
        if fp > 0 {
            out.push(violation(
                ID_PAPER_REPORT_SOUND,
                TH_PAPER_REPORT_SOUND,
                FIX_PAPER_REPORT_SOUND,
                &format!("论文三联达标报告安慰剂误报计数为 {fp}（必须为 0）"),
            ));
        }
        let leaked = value
            .pointer("/scores/scores/rejection/accepted_when_expected_reject")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(1);
        if leaked > 0 {
            out.push(violation(
                ID_PAPER_REPORT_SOUND,
                TH_PAPER_REPORT_SOUND,
                FIX_PAPER_REPORT_SOUND,
                &format!("论文三联达标报告存在 {leaked} 个假阳性反例接受项"),
            ));
        }
        if !value
            .pointer("/scores/scores/recovery/tolerance")
            .and_then(Value::as_f64)
            .is_some_and(|tol| tol.is_finite() && tol > 0.0)
        {
            out.push(violation(
                ID_PAPER_REPORT_SOUND,
                TH_PAPER_REPORT_SOUND,
                FIX_PAPER_REPORT_SOUND,
                "论文恢复评估缺少正有限 recovery.tolerance",
            ));
        }
    }

    if action == "run_all" && value.pointer("/suite/status").and_then(Value::as_str) == Some("ready") {
        let fp_total = value
            .pointer("/suite/false_positives_total")
            .and_then(Value::as_u64);
        let qualified = value
            .pointer("/suite/qualified_claims")
            .and_then(Value::as_u64);
        let total = value
            .pointer("/suite/total_claims")
            .and_then(Value::as_u64);
        match (fp_total, qualified, total) {
            (Some(0), Some(q), Some(t)) if q == t => {}
            _ => out.push(violation(
                ID_PAPER_REPORT_SOUND,
                TH_PAPER_REPORT_SOUND,
                FIX_PAPER_REPORT_SOUND,
                &format!(
                    "run_all ready 状态不一致：qualified={:?}/{:?}, false_positives={:?}",
                    qualified, total, fp_total
                ),
            )),
        }
    }

    let core_digest = check_paper_artifact_ref(value, "artifact_ref", &mut out);
    let receipt_digest = check_paper_artifact_ref(value, "receipt", &mut out);
    if let (Some(c), Some(r)) = (core_digest, receipt_digest) {
        if c == r {
            out.push(violation(
                ID_PAPER_REPORT_SOUND,
                TH_PAPER_REPORT_SOUND,
                FIX_PAPER_REPORT_SOUND,
                "receipt 摘要不得与 artifact_ref 自指相同",
            ));
        }
    }

    out
}

pub(crate) fn check_hybrid_report_sound(value: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let family = value.get("family").and_then(Value::as_str).unwrap_or("");
    if !matches!(family, "transformer_hybrid" | "live_probe") {
        return out;
    }

    let precision = value.get("precision").and_then(Value::as_str).unwrap_or("");
    if !matches!(precision, "P0" | "P1" | "P2" | "P3" | "P4") {
        out.push(violation(
            ID_HYBRID_REPORT_SOUND,
            TH_HYBRID_REPORT_SOUND,
            FIX_HYBRID_REPORT_SOUND,
            &format!("混成/在线探针报告 precision `{precision}` 不是 P0..P4 之一"),
        ));
    }
    let status = value.get("status").and_then(Value::as_str).unwrap_or("");
    if status == "certified" && !matches!(precision, "P0" | "P1" | "P2") {
        out.push(violation(
            ID_HYBRID_REPORT_SOUND,
            TH_HYBRID_REPORT_SOUND,
            FIX_HYBRID_REPORT_SOUND,
            &format!("精度层级 `{precision}` 不得标记为 certified"),
        ));
    }

    let action = value.get("action").and_then(Value::as_str).unwrap_or("");
    if matches!(action, "hybrid_certify" | "diff_certify" | "hybrid_margin_probe") {
        if status == "certified" {
            if let Some(headroom) = value.get("margin_to_flip_headroom").and_then(Value::as_f64) {
                if !headroom.is_finite() || headroom <= 0.0 {
                    out.push(violation(
                        ID_HYBRID_REPORT_SOUND,
                        TH_HYBRID_REPORT_SOUND,
                        FIX_HYBRID_REPORT_SOUND,
                        &format!("certified 报告的 margin_to_flip_headroom={headroom} 必须严格为正"),
                    ));
                }
            }
            if value.get("flip_witness").is_some_and(|w| !w.is_null()) {
                out.push(violation(
                    ID_HYBRID_REPORT_SOUND,
                    TH_HYBRID_REPORT_SOUND,
                    FIX_HYBRID_REPORT_SOUND,
                    "certified 报告不得附带非空 flip_witness",
                ));
            }
        } else if status == "refuted" {
            let has_witness = value.get("flip_witness").is_some_and(|w| !w.is_null())
                || value.pointer("/mechanism/counterexample").is_some_and(|c| !c.is_null());
            if !has_witness {
                out.push(violation(
                    ID_HYBRID_REPORT_SOUND,
                    TH_HYBRID_REPORT_SOUND,
                    FIX_HYBRID_REPORT_SOUND,
                    "refuted 报告必须附带 flip_witness 或 mechanism.counterexample 反例见证",
                ));
            }
        }
    }

    let _ = check_named_artifact_ref(
        value,
        "artifact_ref",
        ID_HYBRID_REPORT_SOUND,
        TH_HYBRID_REPORT_SOUND,
        FIX_HYBRID_REPORT_SOUND,
        &mut out,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn accepts_sound_p1_regional_report() {
        let valid_hash = format!("sha256:{}", "a".repeat(64));
        let report = json!({
            "schema": "atlas.continuous_equivalence_report/1",
            "action": "regional_attribution",
            "precision": "P1",
            "status": "certified",
            "sensitivities": {
                "k0": {"lower": -0.25, "upper": 0.5}
            },
            "per_region": [
                {
                    "region": "hat",
                    "sensitivity": {"k0": {"lower": -0.1, "upper": 0.2}}
                }
            ],
            "cross_region": {
                "branch_dependence": "disjoint"
            },
            "artifact_ref": {
                "schema": "atlas.continuous_equivalence_report/1",
                "kind": "continuous_equivalence_report",
                "level": "L2",
                "precision": "P1",
                "digest": valid_hash,
                "id": "continuous_equivalence:test"
            }
        });
        assert!(check_continuous_equivalence_sound(&report).is_empty());
    }

    #[test]
    fn rejects_p3_certified_inverted_interval_and_missing_branch_dependence() {
        let bad = json!({
            "schema": "atlas.continuous_equivalence_report/1",
            "action": "regional_attribution",
            "precision": "P3",
            "status": "certified",
            "sensitivities": {
                "k0": {"lower": 0.8, "upper": 0.2}
            },
            "cross_region": {},
            "artifact_ref": {
                "schema": "",
                "kind": "continuous_equivalence_report",
                "level": "L2",
                "precision": "P3",
                "digest": "sha256:bad",
                "id": "bad"
            }
        });
        let violations = check_continuous_equivalence_sound(&bad);
        assert!(violations.len() >= 4, "expected >=4 violations, got {violations:?}");
    }

    #[test]
    fn accepts_sound_paper_report_and_rejects_corrupted_fp_or_self_ref() {
        let core_hash = format!("sha256:{}", "b".repeat(64));
        let receipt_hash = format!("sha256:{}", "c".repeat(64));
        let valid = json!({
            "schema": "atlas.specimen_operator_report/1",
            "family": "paper",
            "action": "run_paper",
            "status": "scored",
            "precision": "P1",
            "scores": {
                "qualified": true,
                "scores": {
                    "recovery": {"tolerance": 0.1},
                    "rejection": {"accepted_when_expected_reject": []},
                    "false_positive": {"count": 0}
                }
            },
            "artifact_ref": {
                "schema": "atlas.specimen_operator_report/1",
                "kind": "paper_gauntlet",
                "level": "L2",
                "precision": "P1",
                "digest": core_hash,
                "id": "paper:core"
            },
            "receipt": {
                "schema": "atlas.specimen_operator_report/1",
                "kind": "paper_gauntlet_receipt",
                "level": "L2",
                "precision": "P1",
                "digest": receipt_hash,
                "id": "paper:receipt"
            }
        });
        assert!(check_paper_report_sound(&valid).is_empty());

        let corrupted = json!({
            "schema": "atlas.specimen_operator_report/1",
            "family": "paper",
            "action": "run_paper",
            "status": "certified",
            "precision": "P4",
            "scores": {
                "qualified": true,
                "scores": {
                    "recovery": {"tolerance": 0.0},
                    "rejection": {"accepted_when_expected_reject": ["neg_assumption"]},
                    "false_positive": {"count": 1}
                }
            },
            "artifact_ref": {
                "schema": "atlas.specimen_operator_report/1",
                "kind": "paper_gauntlet",
                "level": "L2",
                "precision": "P4",
                "digest": core_hash,
                "id": "paper:same"
            },
            "receipt": {
                "schema": "atlas.specimen_operator_report/1",
                "kind": "paper_gauntlet_receipt",
                "level": "L2",
                "precision": "P4",
                "digest": core_hash,
                "id": "paper:same"
            }
        });
        let errs = check_paper_report_sound(&corrupted);
        assert!(errs.len() >= 4, "expected >=4 paper violations, got {errs:?}");
    }

    #[test]
    fn accepts_sound_hybrid_report_and_rejects_missing_witness_or_bad_p3() {
        let valid = json!({
            "schema": "atlas.specimen_operator_report/1",
            "family": "transformer_hybrid",
            "action": "hybrid_certify",
            "status": "certified",
            "precision": "P1",
            "margin_to_flip_headroom": 0.25,
            "flip_witness": null
        });
        assert!(check_hybrid_report_sound(&valid).is_empty());

        let invalid = json!({
            "schema": "atlas.specimen_operator_report/1",
            "family": "live_probe",
            "action": "diff_certify",
            "status": "certified",
            "precision": "P3",
            "margin_to_flip_headroom": -0.05
        });
        let errs = check_hybrid_report_sound(&invalid);
        assert!(errs.len() >= 2, "expected >=2 hybrid violations, got {errs:?}");

        let refuted_without_witness = json!({
            "schema": "atlas.specimen_operator_report/1",
            "family": "transformer_hybrid",
            "action": "hybrid_certify",
            "status": "refuted",
            "precision": "P0"
        });
        assert!(!check_hybrid_report_sound(&refuted_without_witness).is_empty());
    }
}
