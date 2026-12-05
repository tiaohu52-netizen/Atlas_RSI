use std::collections::BTreeMap;
use std::sync::Arc;

use crate::contract::{canonical, sha256_text};
use crate::improve::{
    StageEvidence, STAGE_CALIBRATION, STAGE_DIVERGENCE, STAGE_GATE, STAGE_PROPOSAL,
    STAGE_REVALIDATION,
};
use crate::proposal::{EVIDENCE_REFUTED, EVIDENCE_SATISFIED};
use crate::rsi::coevolution::{run_coevolution, CoevolutionReport, CoevolutionRequest};
use crate::rsi::debt::{inventory_debts, seed_caller_roots, DebtLedger};
use crate::rsi::epistemic::{classify_epistemic_facts, EpistemicFacts, EpistemicRoundFacts};
use crate::rsi::env::{RsiError, RsiSplitSizes};
use crate::rsi::events::{emit, RsiEvent, RsiEventKind, RsiObserver};
use crate::rsi::factor::{gather_factor_probes, select_research_round, ResearchSelection};
use crate::rsi::jump::{run_jump, RsiJump, RsiJumpRequest};
use crate::rsi::policy::{POLICY_GREEDY, POLICY_RANDOM};
use crate::rsi::proposals::{run_proposals, RsiProposals, RsiProposalsRequest, PROPOSAL_AUTHORITY};
use crate::rsi::specimen_round::feedback::{
    observe as observe_round, Branch, LogMass, RoundFeedback, RoundObservation,
    SCHEMA_ROUND_OBSERVATION,
};
use crate::rsi::specimen_round::{
    propose as propose_round, Candidate, Policy, RoundFrame, RoundRequest, Stage, Strategy, Window,
    SCHEMA_ROUND_REQUEST,
};
use crate::rsi::tasks::RsiInstrument;

use super::report::{ClosedLoopRound, RsiClosedLoop};
use super::request::{
    LabDispatchRequest, LabDispatcher, RsiClosedLoopRequest, SCHEMA_RSI_CLOSED_LOOP,
};

fn rate_to_log_mass(rate: f64) -> f64 {
    rate.clamp(1e-6, 1.0).ln()
}

/// 为当轮挑战选择 `specimen_round` 的布局键。
///
/// 布局必须落在当轮 `policy.layout_weights` 声明的键集合内（`specimen_round` 会拒绝
/// 未声明的布局）。因此优先使用被选载体自己的 `layout_key`；该键不在当轮策略里时，
/// 按 `BTreeMap` 序取策略的第一个键，保证出题动作仍处于已声明的能力面。
fn challenge_layout(selection: &ResearchSelection, policy: &Policy) -> Result<String, RsiError> {
    if !selection.carrier.layout_key.is_empty()
        && policy
            .layout_weights
            .contains_key(&selection.carrier.layout_key)
    {
        return Ok(selection.carrier.layout_key.clone());
    }
    policy
        .layout_weights
        .keys()
        .next()
        .cloned()
        .ok_or_else(|| RsiError::Invalid("当轮策略未声明任何布局键，挑战无处安放".into()))
}

fn classify_epistemic(coevolve: &CoevolutionReport, jump: &RsiJump) -> (String, String) {
    // 分层判据只有一份：编排层与形式化层判定的是同一个函数
    // (crate::rsi::epistemic::classify_epistemic_facts)。
    let perfect_sealed = coevolve
        .rounds
        .iter()
        .filter_map(|r| r.atlas.as_ref())
        .any(|a| {
            EpistemicRoundFacts {
                accepted: a.accepted,
                final_sealed: a.final_sealed,
                regression_retained: a.regression_retained,
            }
            .perfect_sealed()
        });
    let facts = EpistemicFacts {
        accepted_atlas_improvements: coevolve.accepted_atlas_improvements,
        c6_established: jump.c6.established,
        debt_burned: jump.debt_burned,
        accepted_challenges: coevolve.accepted_challenges,
        has_atlas_round: coevolve.rounds.iter().any(|round| round.atlas.is_some()),
        perfect_sealed,
    };
    classify_epistemic_facts(&facts)
}

/// 运行多轮闭环虚构模型-RSI 协同进化与校验。
pub fn run_closed_loop(request: &RsiClosedLoopRequest) -> Result<RsiClosedLoop, RsiError> {
    run_closed_loop_with_lab(request, &[], None)
}

/// 运行闭环并向只读观察器发布生命周期事件。
pub fn run_closed_loop_observed(
    request: &RsiClosedLoopRequest,
    observers: &[Arc<dyn RsiObserver>],
) -> Result<RsiClosedLoop, RsiError> {
    run_closed_loop_with_lab(request, observers, None)
}

/// 运行闭环、发布生命周期事件，并可选接入实验室派单回调收集 `ArtifactRef`。
pub fn run_closed_loop_with_lab(
    request: &RsiClosedLoopRequest,
    observers: &[Arc<dyn RsiObserver>],
    lab_dispatcher: Option<&LabDispatcher>,
) -> Result<RsiClosedLoop, RsiError> {
    request.validate()?;
    let request_digest = sha256_text(&canonical(request));
    let run_digest = format!("rsi:{request_digest}");
    emit(
        observers,
        RsiEvent::new(
            RsiEventKind::DebtsInventoried,
            &run_digest,
            None,
            &request.closure,
        ),
    );

    let mut working_closure = request.closure.clone();
    let caller_roots_seeded = seed_caller_roots(&mut working_closure);
    let initial_ledger = inventory_debts(&working_closure);
    let initial_proposals = run_proposals(&RsiProposalsRequest {
        closure: working_closure.clone(),
    });
    let initial_catalog_debt_tickets = initial_ledger.counts.total;
    let top_proposal = initial_proposals
        .proposals
        .first()
        .map(|p| format!("{}:{}", p.target_schema, p.remedy_action));

    let strategies = vec![
        Strategy {
            id: POLICY_GREEDY.into(),
            score: Some("predicted_gain".into()),
        },
        Strategy {
            id: POLICY_RANDOM.into(),
            score: Some("baseline_score".into()),
        },
    ];
    let mut current_policy = Policy {
        layout_weights: BTreeMap::from([
            ("semantic_median".into(), 1.0),
            ("spectral_structure".into(), 1.0),
            ("nonlinear_representation".into(), 1.0),
        ]),
        instrument_utility: BTreeMap::from([
            (POLICY_GREEDY.into(), 1.0),
            (POLICY_RANDOM.into(), 0.5),
        ]),
    };

    let mut current_model = request.initial_model.clone();
    let mut current_champion = RsiInstrument::starting();
    let mut checkpoint = "loop-r0".to_string();
    let mut prior_feedback: Option<RoundFeedback> = None;
    let mut current_closure = working_closure;
    let mut ledger: DebtLedger = initial_ledger.clone();
    let mut proposals: RsiProposals = initial_proposals.clone();
    let mut history: Vec<crate::rsi::factor::FactorAuditRecord> = Vec::new();

    let mut rounds_out = Vec::new();
    let mut total_accepted_challenges = 0usize;
    let mut total_accepted_atlas_improvements = 0usize;
    let mut total_debt_burned = 0usize;
    let mut open_atlas_gaps = 0usize;
    let mut collected_lab_artifacts = request.lab_artifacts.clone();

    for r in 1..=request.rounds {
        let round_seed = request.seed ^ ((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (probes, _signals) = gather_factor_probes(
            round_seed,
            &current_model,
            &ledger,
            &proposals,
            &current_policy,
            &history,
        )?;
        emit(
            observers,
            RsiEvent::new(RsiEventKind::FactorsGathered, &run_digest, Some(r), &probes),
        );
        let selection = select_research_round(
            &probes,
            &ledger,
            &proposals,
            &current_policy,
            &history,
            &current_model,
            r,
        )?;
        let layout = challenge_layout(&selection, &current_policy)?;
        let ResearchSelection {
            carrier: _carrier,
            challenge,
            context,
            summary,
        } = selection;
        emit(
            observers,
            RsiEvent::new(RsiEventKind::FactorsScored, &run_digest, Some(r), &summary),
        );
        emit(
            observers,
            RsiEvent::new(
                RsiEventKind::VirtualEditProposed,
                &run_digest,
                Some(r),
                &challenge,
            ),
        );

        let round_req = RoundRequest {
            schema: SCHEMA_ROUND_REQUEST.into(),
            frame: RoundFrame {
                study: format!("atlas-closed-loop-{}", request.seed),
                lineage: "main".into(),
                checkpoint: checkpoint.clone(),
                round: r as u64,
                stage: Stage::Development,
            },
            policy: current_policy.clone(),
            prior_feedback: prior_feedback.as_ref().map(|fb| fb.report_digest.clone()),
            strategies: strategies.clone(),
            challenge_score: Some("expected_gap".into()),
            calibration: Window {
                budget: 2,
                candidates: vec![
                    Candidate {
                        id: format!("probe-r{r}-greedy"),
                        layout: "semantic_median".into(),
                        scores: BTreeMap::from([
                            ("predicted_gain".into(), 0.9),
                            ("baseline_score".into(), 0.4),
                        ]),
                    },
                    Candidate {
                        id: format!("probe-r{r}-explore"),
                        layout: "spectral_structure".into(),
                        scores: BTreeMap::from([
                            ("predicted_gain".into(), 0.5),
                            ("baseline_score".into(), 0.8),
                        ]),
                    },
                ],
            },
            challenges: Window {
                budget: 1,
                candidates: vec![Candidate {
                    id: challenge.id.clone(),
                    layout,
                    scores: BTreeMap::from([("expected_gap".into(), 1.0)]),
                }],
            },
            caliber: request.calibration_budget.clone(),
            provenance: format!("closed_loop:round={r}"),
        };

        let specimen_proposal =
            propose_round(&round_req, prior_feedback.as_ref()).map_err(RsiError::Invalid)?;

        let coevolve_req = CoevolutionRequest {
            schema: crate::rsi::coevolution::SCHEMA_COEVOLUTION_REQUEST.into(),
            seed: round_seed,
            initial_model: current_model.clone(),
            challenges: vec![challenge.clone()],
            split: request.split,
            rsi_rounds: request.rsi_rounds,
            candidates_per_round: request.candidates_per_round,
            projection: request.projection.clone(),
        };
        let coevolution = run_coevolution(&coevolve_req)?;
        emit(
            observers,
            RsiEvent::new(
                RsiEventKind::CoevolutionCompleted,
                &run_digest,
                Some(r),
                &coevolution,
            ),
        );

        let jump_req = RsiJumpRequest {
            seed: round_seed ^ 0x4A55_4D50,
            difficulty: request.difficulty,
            split: RsiSplitSizes {
                train: request.split.train,
                dev: request.split.dev,
                sealed: request.split.sealed,
            },
            discovery_seed: request.seed ^ ((r as u64) * 131 + 17),
        };
        let jump = run_jump(&jump_req)?;
        emit(
            observers,
            RsiEvent::new(RsiEventKind::JumpEvaluated, &run_digest, Some(r), &jump),
        );

        let atlas_progress = coevolution
            .rounds
            .iter()
            .find_map(|item| item.atlas.as_ref());
        let parent_old_rate = atlas_progress.map_or(0.75, |a| a.regression_before);
        let parent_new_rate = atlas_progress.map_or(0.50, |a| a.starting_sealed);
        let after_old_rate = atlas_progress.map_or(parent_old_rate, |a| a.regression_after);
        let after_new_rate = atlas_progress.map_or(jump.sealed_after, |a| a.final_sealed);

        let greedy_probe = specimen_proposal.value.probes[POLICY_GREEDY].clone();
        let random_probe = specimen_proposal.value.probes[POLICY_RANDOM].clone();
        let next_ckpt = format!("loop-r{r}");
        let observation = RoundObservation {
            schema: SCHEMA_ROUND_OBSERVATION.into(),
            proposal: specimen_proposal.report_digest.clone(),
            parent_checkpoint: checkpoint.clone(),
            challenge: challenge.id.clone(),
            parent_log_mass: LogMass {
                old: rate_to_log_mass(parent_old_rate),
                new: rate_to_log_mass(parent_new_rate),
            },
            baseline: Some(Branch {
                probe: None,
                checkpoint: format!("{next_ckpt}-baseline"),
                log_mass: LogMass {
                    old: rate_to_log_mass(parent_old_rate),
                    new: rate_to_log_mass(parent_new_rate),
                },
            }),
            trials: BTreeMap::from([
                (
                    POLICY_GREEDY.into(),
                    Branch {
                        probe: greedy_probe,
                        checkpoint: next_ckpt.clone(),
                        log_mass: LogMass {
                            old: rate_to_log_mass(after_old_rate),
                            new: rate_to_log_mass(after_new_rate),
                        },
                    },
                ),
                (
                    POLICY_RANDOM.into(),
                    Branch {
                        probe: random_probe,
                        checkpoint: format!("{next_ckpt}-random"),
                        log_mass: LogMass {
                            old: rate_to_log_mass(parent_old_rate),
                            new: rate_to_log_mass(jump.sealed_before),
                        },
                    },
                ),
            ]),
            repair: Some(Branch {
                probe: Some(challenge.id.clone()),
                checkpoint: format!("{next_ckpt}-repair"),
                log_mass: LogMass {
                    old: rate_to_log_mass(after_old_rate.max(parent_old_rate)),
                    new: rate_to_log_mass(after_new_rate),
                },
            }),
            provenance: format!("closed_loop:round={r}:coevolution+jump"),
        };

        let specimen_feedback =
            observe_round(&specimen_proposal, &observation).map_err(RsiError::Invalid)?;
        emit(
            observers,
            RsiEvent::new(
                RsiEventKind::RoundFeedback,
                &run_digest,
                Some(r),
                &specimen_feedback,
            ),
        );

        if let Some(updated_policy) = specimen_feedback.value.next_policy.clone() {
            current_policy = updated_policy;
        }
        if let Some(updated_ckpt) = specimen_feedback.value.next_checkpoint.clone() {
            checkpoint = updated_ckpt;
        }

        total_accepted_challenges += coevolution.accepted_challenges;
        total_accepted_atlas_improvements += coevolution.accepted_atlas_improvements;
        total_debt_burned += jump.debt_burned;
        open_atlas_gaps += coevolution.open_atlas_gaps;
        current_model = coevolution.final_certificate.spec.clone();
        if let Some(progress) = atlas_progress {
            current_champion = progress.retained_champion.clone();
        }

        let (epistemic_level, epistemic_reason) = classify_epistemic(&coevolution, &jump);
        let mut stage_evidence = vec![
            StageEvidence {
                stage: STAGE_PROPOSAL.into(),
                status: EVIDENCE_SATISFIED.into(),
                reference: format!(
                    "specimen_round:{}:debts={}",
                    specimen_proposal.report_digest, initial_ledger.counts.open
                ),
            },
            StageEvidence {
                stage: STAGE_DIVERGENCE.into(),
                status: if coevolution.accepted_challenges > 0 {
                    EVIDENCE_SATISFIED.into()
                } else {
                    EVIDENCE_REFUTED.into()
                },
                reference: format!("coevolution:{}", coevolution.coevolution_digest),
            },
            StageEvidence {
                stage: STAGE_CALIBRATION.into(),
                status: EVIDENCE_SATISFIED.into(),
                reference: format!("specimen_feedback:{}", specimen_feedback.report_digest),
            },
            StageEvidence {
                stage: STAGE_GATE.into(),
                status: if matches!(epistemic_level.as_str(), "P0" | "P1") {
                    EVIDENCE_SATISFIED.into()
                } else {
                    EVIDENCE_REFUTED.into()
                },
                reference: format!("jump:{}:stratum={epistemic_level}", jump.jump_digest),
            },
            StageEvidence {
                stage: STAGE_REVALIDATION.into(),
                status: if atlas_progress.is_none_or(|a| a.regression_retained) {
                    EVIDENCE_SATISFIED.into()
                } else {
                    EVIDENCE_REFUTED.into()
                },
                reference: format!(
                    "virtual_model:{}",
                    coevolution.final_certificate.spec_digest
                ),
            },
        ];

        let mut dispatched_lab_artifacts = Vec::new();
        if let Some(dispatcher) = lab_dispatcher {
            let needs_lab = request.auto_dispatch_lab
                || matches!(epistemic_level.as_str(), "P2" | "P3" | "P4")
                || coevolution.open_atlas_gaps > 0
                || context.as_ref().is_some_and(|c| c.factor_id.contains("specimen"));
            if needs_lab {
                let dispatch_req = LabDispatchRequest {
                    round: r,
                    seed: round_seed,
                    challenge_id: challenge.id.clone(),
                    carrier_id: summary.selected_factor_id.clone(),
                    carrier_kind: summary.challenge_scope.clone(),
                    epistemic_level: epistemic_level.clone(),
                    open_atlas_gaps: coevolution.open_atlas_gaps,
                    model: current_model.clone(),
                };
                emit(
                    observers,
                    RsiEvent::new(
                        RsiEventKind::LabDispatchRequested,
                        &run_digest,
                        Some(r),
                        &dispatch_req,
                    ),
                );
                let produced = dispatcher(&dispatch_req).map_err(|err| {
                    RsiError::Invalid(format!("第 {r} 轮实验室派单失败：{err}"))
                })?;
                for artifact in &produced {
                    let errs = artifact.violations();
                    if !errs.is_empty() {
                        return Err(RsiError::Invalid(format!(
                            "第 {r} 轮实验室返回不合约 ArtifactRef：{}",
                            errs.join("；")
                        )));
                    }
                    if !collected_lab_artifacts
                        .iter()
                        .any(|seen| seen.digest == artifact.digest && seen.id == artifact.id)
                    {
                        collected_lab_artifacts.push(artifact.clone());
                    }
                }
                if !produced.is_empty() {
                    emit(
                        observers,
                        RsiEvent::new(
                            RsiEventKind::LabArtifactsObserved,
                            &run_digest,
                            Some(r),
                            &produced,
                        ),
                    );
                    stage_evidence.push(StageEvidence {
                        stage: "lab_dispatch".into(),
                        status: EVIDENCE_SATISFIED.into(),
                        reference: format!("lab_artifacts:{}", produced[0].digest),
                    });
                    dispatched_lab_artifacts = produced;
                }
            }
        }

        // 活体债务台账：把本轮实际执行并保留的上下文探针真实产出的契约 id
        // 并入 current_closure.available；只做去重与排序，不引入任何别的 id。
        // 没有上下文探针或没有产出时，本轮台账按原样保留（合并记为空）。
        let mut merged_schemas: Vec<String> = Vec::new();
        let mut next_ledger = ledger.clone();
        let mut next_proposals = proposals.clone();
        if let Some(context_probe) = &context {
            if !context_probe.produced_schemas.is_empty() {
                merged_schemas = context_probe.produced_schemas.clone();
                merged_schemas.sort();
                merged_schemas.dedup();
                current_closure
                    .available
                    .extend(merged_schemas.iter().cloned());
                current_closure.available.sort();
                current_closure.available.dedup();
                next_ledger = inventory_debts(&current_closure);
                next_proposals = run_proposals(&RsiProposalsRequest {
                    closure: current_closure.clone(),
                });
            }
        }
        let debts_open_after_merge = next_ledger.counts.open;

        // 记录自带 round 与 selected_as，直接作为下一轮的近因 / 盲点历史。
        history.extend(summary.audit_trail.iter().cloned());

        prior_feedback = Some(specimen_feedback.clone());
        rounds_out.push(ClosedLoopRound {
            round: r,
            debts_open: initial_ledger.counts.open,
            top_proposal: top_proposal.clone(),
            challenge,
            factor: summary,
            context_probe: context,
            merged_schemas,
            debts_open_after_merge,
            specimen_proposal,
            coevolution,
            jump,
            specimen_feedback,
            epistemic_level,
            epistemic_reason,
            dispatched_lab_artifacts,
            stage_evidence,
        });

        ledger = next_ledger;
        proposals = next_proposals;
    }

    let latest_epistemic_level = rounds_out
        .last()
        .map_or_else(|| "P4".into(), |r| r.epistemic_level.clone());
    let stage_evidence = rounds_out
        .last()
        .map_or_else(Vec::new, |r| r.stage_evidence.clone());

    let mut report = RsiClosedLoop {
        schema: SCHEMA_RSI_CLOSED_LOOP.into(),
        request: request.clone(),
        initial_catalog_debt_tickets,
        caller_roots_seeded,
        catalog_entry_ports: initial_ledger.entry_ports,
        catalog_debts_final: ledger.counts.open,
        rounds: rounds_out,
        total_accepted_challenges,
        total_accepted_atlas_improvements,
        total_debt_burned,
        open_atlas_gaps,
        latest_epistemic_level,
        stage_evidence,
        final_model: current_model,
        final_champion: current_champion,
        latest_round_feedback: prior_feedback,
        lab_artifacts: collected_lab_artifacts,
        authority: PROPOSAL_AUTHORITY.into(),
        loop_digest: String::new(),
    };
    report.loop_digest = sha256_text(&canonical(&report));
    emit(
        observers,
        RsiEvent::new(RsiEventKind::LoopCompleted, &run_digest, None, &report),
    );
    Ok(report)
}
