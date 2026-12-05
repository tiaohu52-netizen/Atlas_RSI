//! n-gram 加性表的闸门与候选组装。
//!
//! 这是**支撑改变算子**：只有训练集覆盖到的 token 才可被表项改变，
//! 因此 reachability 是留出 token 覆盖率，OOV 是真正不可达。
//! M1 没有随机表匹配 null，所以即使上限差为正，置信度也只能封顶
//! `coverage_gap`，`selection_gain.identifiable` 必须是 false。
//!
//! 来源优先级：`atlas.ideal/1` 的绝对上限（可用时）→ `atlas.ideal_traj/1`
//! 的目标可达率（1 − OOV）→ 画像覆盖。每一层都写清 `basis` 与 risks，不混淆口径。

use std::collections::BTreeMap;

use crate::ideal::IdealArtifact;
use crate::ideal_traj::IdealTrajectoryArtifact;
use crate::plan::{
    Candidate, CandidateStatus, Confidence, HeadroomEstimate, NullBand, Objective, Reachability,
    SelectionGain, TaxEstimate,
};
use crate::probe::ProbeArtifact;
use crate::profile::CorpusProfile;

use super::estimate::{build_profile, stop_rules};
use super::metrics::{bpc, clamp_interval, wilson};
use super::needs::RungNeeds;
use super::{GateError, MEASURED_RUNGS, UNMEASURED_RUNGS};

/// 留出 token 覆盖率：理想轨迹的目标可达率优先，其次画像 1-gram 覆盖。
/// 两者都没有时可达率未测，返回具名缺测而不是 0。
fn cov1_from(traj_reachable: Option<f64>, profile: &CorpusProfile) -> Result<f64, GateError> {
    match traj_reachable {
        Some(value) => Ok(value),
        None => profile.ngram.coverage.get("1").copied().ok_or_else(|| {
            GateError::Missing(
                "coverage[\"1\"]: 画像没有 1-gram 覆盖率，n-gram 算子的留出可达率未测"
                    .to_string(),
            )
        }),
    }
}

pub(crate) fn candidate(
    probe: &ProbeArtifact,
    profile: &CorpusProfile,
    ideal: Option<&IdealArtifact>,
    traj: Option<&IdealTrajectoryArtifact>,
    objective: &Objective,
    needs: &RungNeeds,
) -> Result<Candidate, GateError> {
    let tpc = probe.corpus.tokens_per_char;
    let ideal_usable = ideal.filter(|i| i.absolute.status == "available");
    let used_ideal = ideal_usable.is_some();
    let ideal_status = ideal.map(|i| i.absolute.status.clone());
    // n-gram 表的可达性是「观测 token 是否在训练集出现过」，不是上下文支持率；
    // R1 是路径侧统计量，不能拿来当 reachability。
    let traj_reachable = traj.map(|artifact| 1.0 - artifact.acceptable.oov_target_rate);
    let traj_status = traj
        .and_then(|artifact| artifact.rung("R1"))
        .map(|rung| rung.status.clone());
    let (
        cov1,
        cov4,
        order,
        ceiling_bpc,
        ceil_boot_nats,
        reach_basis,
        headroom_basis,
        oov_rate,
        class_gap,
    ) = match ideal_usable {
        Some(ideal) => (
            ideal.reachability.target_seen_rate,
            ideal.reachability.context_coverage.get("4").copied(),
            ideal.absolute.order,
            bpc(ideal.absolute.nll_per_token, tpc),
            ideal.absolute.bootstrap,
            "ideal_target_seen_rate".to_string(),
            "ideal_absolute_ceiling".to_string(),
            ideal.reachability.unreachable_rate,
            ideal.class.status != "available",
        ),
        None => (
            cov1_from(traj_reachable, profile)?,
            profile.ngram.coverage.get("4").copied(),
            profile.ngram.ceiling.order,
            profile.ngram.ceiling.bpc,
            profile.ngram.ceiling.bootstrap,
            if traj_reachable.is_some() {
                "ideal_traj_target_reachable_rate".to_string()
            } else {
                "holdout_token_coverage".to_string()
            },
            "empirical_ngram_ceiling".to_string(),
            traj.map_or(0.0, |artifact| artifact.acceptable.oov_target_rate),
            ideal.is_some_and(|i| i.class.status != "available"),
        ),
    };
    // 分母必须与 cov1 的口径一致：probe 的目标位置数，不是章长之和。
    let reach_n = probe.eval.n_tokens.max(1);
    let cov_interval = wilson(cov1, reach_n);
    let reachable = cov1 > 0.0 && cov1 + 1e-12 >= objective.reachability_floor;
    let reachability = Reachability {
        task_region: cov1,
        interval: cov_interval,
        by_rung: MEASURED_RUNGS
            .iter()
            .map(|r| (r.to_string(), Some(cov1)))
            .chain(UNMEASURED_RUNGS.iter().map(|r| (r.to_string(), None)))
            .collect(),
        basis: reach_basis,
        gaps: BTreeMap::new(),
    };
    // ceiling bootstrap 是 nats/token；必须先换成 bits/char 再与 baseline_bpc 相减。
    let ceil_boot = [bpc(ceil_boot_nats[0], tpc), bpc(ceil_boot_nats[1], tpc)];
    let raw_headroom = probe.eval.baseline_bpc - ceiling_bpc;
    let headroom = HeadroomEstimate {
        value: raw_headroom.max(0.0),
        interval: clamp_interval([
            probe.eval.baseline_bpc - ceil_boot[1],
            probe.eval.baseline_bpc - ceil_boot[0],
        ]),
        basis: headroom_basis,
    };
    let ng_null_width = (ceil_boot[1] - ceil_boot[0]).max(0.0);
    let null = NullBand {
        family: "none_deterministic_table".to_string(),
        seeds: 0,
        q05: 0.0,
        q50: 0.0,
        q95: ng_null_width,
        band_width: ng_null_width,
        sources: vec!["holdout_bootstrap".to_string()],
    };
    let effect = headroom.value;
    let hr_interval = headroom.interval;
    Ok(Candidate {
        method: "ngram".to_string(),
        operator: "additive_logit_table".to_string(),
        budget: serde_json::json!({
            "order": order,
            "coverage1": cov1,
            "coverage4": cov4,
            "vram_gib": objective.budget.vram_gib,
            "minutes": objective.budget.minutes,
        }),
        status: if reachable {
            CandidateStatus::Eligible
        } else {
            CandidateStatus::Rejected
        },
        reachability,
        tax: TaxEstimate {
            value: 0.0,
            interval: [0.0, 0.0],
            approx: "additive_contains_base".to_string(),
            note: "表项为 0 时退化为基座；M1 不计表估计误差".to_string(),
        },
        headroom,
        profile: build_profile(needs, objective, "task_need_prior"),
        null,
        selection_gain: SelectionGain {
            value: effect,
            interval: [hr_interval[0] - ng_null_width, hr_interval[1]],
            effect,
            // 没有匹配 null 就不能宣称可辨识；置信度封顶 coverage_gap。
            identifiable: false,
            note: "确定性 n-gram 表：只报上限差，未做随机表匹配 null，因此不可辨识".to_string(),
        },
        hyperparameters: BTreeMap::new(),
        stop: stop_rules(objective),
        confidence: if reachable {
            Confidence::CoverageGap
        } else {
            Confidence::Rejected
        },
        risks: {
            let mut r = vec![
                "ngram_table_cannot_change_style_or_morphology".to_string(),
                "matched_null_for_ngram_table_missing".to_string(),
            ];
            if oov_rate > 0.0 {
                r.push(format!("ideal_unreachable_oov_rate={oov_rate:.4}"));
            }
            if class_gap {
                r.push("ideal_class_ceiling_gap".to_string());
            }
            if let Some(status) = ideal_status.as_deref().filter(|s| *s != "available") {
                r.push(format!("ideal_absolute_status={status}"));
            }
            if let Some(status) = traj_status.as_deref() {
                r.push(format!("ideal_traj_R1_status={status}"));
            }
            if !used_ideal && profile.ngram.ceiling.bpc >= probe.eval.baseline_bpc {
                r.push("profile_ngram_ceiling_not_upper_bound".to_string());
            }
            if !reachable {
                r.push(format!(
                    "unreachable: reach {cov1:.4} < floor {:.4}",
                    objective.reachability_floor
                ));
            }
            r
        },
    })
}
