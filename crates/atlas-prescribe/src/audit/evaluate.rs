//! 审计装配：绑定校验、逐 step 读数、动力学与分层。
//!
//! 入口是 [`build`]。它先证明三份输入（理想轨迹参照、训练侧轨迹测量、probe）
//! 指向同一个基座/语料/切分，再计算读数。任何绑定不一致都返回错误，
//! 不把不同来源的数字拼在一起。

use std::collections::BTreeMap;

use crate::ideal::IdealArtifact;
use crate::ideal_traj::acceptable::{self, PositionSupport};
use crate::ideal_traj::rungs::{chapter_groups, parse_bits, rung_reading};
use crate::ideal_traj::types::IdealTrajectoryArtifact;
use crate::probe::ProbeArtifact;
use crate::stats::{bootstrap_mean_interval, mean};
use crate::stream::TokenStream;

use super::dynamics;
use super::layers;
use super::trace::{self, TrajectoryTrace};
use super::types::{
    AuditArtifact, AuditBindings, AuditHonesty, AuditManifest, AuditMeta, AuditNormalizer,
    AuditRung, AuditStep, StepRung, SCHEMA_AUDIT,
};

/// 审计 bootstrap 固定 seed。
pub const AUDIT_BOOTSTRAP_SEED: u64 = 0x4155_4449_5431;

/// 审计读数 bootstrap 的默认重采样次数。
pub const DEFAULT_AUDIT_BOOTSTRAP: usize = 1000;

/// 审计输入。
pub struct AuditInput<'a> {
    /// 零训练理想轨迹参照。
    pub ideal_traj: &'a IdealTrajectoryArtifact,
    /// 训练侧逐步测量。
    pub trace: &'a TrajectoryTrace,
    /// probe；提供基线、切分与逐章 token 数。
    pub probe: &'a ProbeArtifact,
    /// token 流。
    pub stream: &'a TokenStream,
    /// 可选理想模型；提供 `L*` 与归一化分母。
    pub ideal: Option<&'a IdealArtifact>,
    /// probe 文件字节的 sha256。
    pub probe_digest: &'a str,
    /// bootstrap 次数。
    pub bootstrap_resamples: usize,
    /// t=0 NLL / hit 与 probe 基线的允许偏差。
    pub nll_tolerance: f64,
    /// t=0 档位读数与参照的允许偏差。
    pub base_gap_tolerance: f64,
    /// 创建时间。
    pub created_at: &'a str,
    /// Atlas 版本。
    pub atlas_version: &'a str,
}

/// 审计失败。
#[derive(Debug, thiserror::Error)]
pub enum AuditError {
    /// 输入或绑定不一致。
    #[error("审计输入校验失败：{0}")]
    Invalid(String),
}

impl AuditError {
    fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

/// 构建审计产物。
pub fn build(input: &AuditInput<'_>) -> Result<AuditArtifact, AuditError> {
    validate_lineage(input)?;
    let (rows, holdout_chapters) = rebuild_rows(input)?;
    let reference = &input.ideal_traj;
    // 参照的 R0 若已升级为集合值 top-k，审计必须用同一档位的 top-k 位串；
    // 否则 R0 的 t=0 读数会与参照口径不一致（top-1 只是下界）。
    let r0_set_valued = reference
        .rung("R0")
        .is_some_and(|rung| rung.statistic == "token_set_hit_at_k");
    let base_step = input
        .trace
        .steps
        .first()
        .ok_or_else(|| AuditError::invalid("trace 没有 step 0"))?;
    let base_bits = parse_bits(&base_step.hit_bits, rows.len(), "trace step 0 hit_bits")
        .map_err(AuditError::invalid)?;
    let base_set_bits = if r0_set_valued {
        Some(step_at_k(base_step, rows.len())?)
    } else {
        None
    };
    verify_t0(input, &rows, &base_bits, base_set_bits.as_deref())?;
    let mut normalizer = normalizer(input, base_step.nll);

    let mut rungs = Vec::with_capacity(reference.rungs.len());
    let mut active = Vec::new();
    let mut static_rungs = Vec::new();
    let mut missing_rungs = Vec::new();
    let mut base_distances: BTreeMap<String, f64> = BTreeMap::new();
    for rung in &reference.rungs {
        let is_static = rung.rung == "R1";
        let dynamic = matches!(rung.rung.as_str(), "R0" | "R2" | "R5")
            && matches!(rung.status.as_str(), "measured" | "proxy")
            && !matches!(rung.discriminates, Some(false));
        let r0_bits = if rung.rung == "R0" {
            base_set_bits.as_deref().or(Some(base_bits.as_slice()))
        } else {
            Some(base_bits.as_slice())
        };
        let groups0 = if is_static {
            chapter_groups("R1", &rows, holdout_chapters, None)
        } else if dynamic {
            chapter_groups(&rung.rung, &rows, holdout_chapters, r0_bits)
        } else {
            None
        };
        let base_at_t0 = groups0.as_deref().and_then(rung_reading);
        if dynamic && base_at_t0.is_some() {
            active.push(rung.rung.clone());
            if let Some(value) = base_at_t0 {
                let distance = 1.0 - value;
                base_distances.insert(rung.rung.clone(), distance);
            }
        } else if is_static {
            static_rungs.push(rung.rung.clone());
        } else if rung.status == "missing" {
            missing_rungs.push(rung.rung.clone());
        }
        let base_gap = match (base_at_t0, rung.base_value) {
            (Some(got), Some(want)) => Some(got - want),
            _ => None,
        };
        let used_in_dynamics = dynamic && base_at_t0.is_some();
        let mut note = rung.note.clone();
        if matches!(rung.discriminates, Some(false)) {
            note.push_str("；判别力不足，未进入动力学");
        }
        if is_static {
            note.push_str("；R1 是流侧静态量，训练不改变，未进入动力学");
        }
        rungs.push(AuditRung {
            rung: rung.rung.clone(),
            statistic: rung.statistic.clone(),
            axis: rung.axis.clone(),
            reference_status: rung.status.clone(),
            reading_source: if is_static {
                "static".to_string()
            } else if used_in_dynamics {
                "trace_holdout_hits".to_string()
            } else {
                "none".to_string()
            },
            base_at_t0,
            reference_base: rung.base_value,
            base_gap,
            used_in_dynamics,
            missing_measurements: rung.missing_measurements.clone(),
            note,
        });
    }

    let mut steps = Vec::with_capacity(input.trace.steps.len());
    for step in &input.trace.steps {
        let bits = parse_bits(
            &step.hit_bits,
            rows.len(),
            &format!("trace step {} hit_bits", step.step),
        )
        .map_err(AuditError::invalid)?;
        let set_bits = if r0_set_valued {
            Some(step_at_k(step, rows.len())?)
        } else {
            None
        };
        let mut readings = Vec::with_capacity(reference.rungs.len());
        for rung in &reference.rungs {
            let is_dynamic = active.iter().any(|name| name == &rung.rung);
            let r0_bits = if rung.rung == "R0" {
                set_bits.as_deref().or(Some(bits.as_slice()))
            } else {
                Some(bits.as_slice())
            };
            let groups = if is_dynamic {
                chapter_groups(&rung.rung, &rows, holdout_chapters, r0_bits)
            } else if rung.rung == "R1" {
                chapter_groups("R1", &rows, holdout_chapters, None)
            } else {
                None
            };
            let reading = groups.as_deref().and_then(rung_reading);
            let distance = reading.map(|value| 1.0 - value);
            let rho = match (base_distances.get(&rung.rung).copied(), distance) {
                (Some(base), Some(current)) if base > dynamics::SIGN_EPS => {
                    Some((base - current) / base)
                }
                _ => None,
            };
            let bootstrap = groups.as_deref().and_then(|groups| {
                let chapter_means: Vec<f64> = groups
                    .iter()
                    .filter(|values| !values.is_empty())
                    .map(|values| mean(values))
                    .collect();
                if chapter_means.is_empty() {
                    None
                } else {
                    Some(bootstrap_mean_interval(
                        &chapter_means,
                        input.bootstrap_resamples,
                        AUDIT_BOOTSTRAP_SEED
                            ^ ((step.step + 1) << 8)
                            ^ u64::from(rung.rung.as_bytes()[1]),
                    ))
                }
            });
            readings.push(StepRung {
                rung: rung.rung.clone(),
                reading,
                distance,
                rho,
                bootstrap,
            });
        }
        let delta_distance = active
            .iter()
            .map(|rung| (rung.clone(), None))
            .collect::<BTreeMap<_, _>>();
        let sign = active
            .iter()
            .map(|rung| (rung.clone(), None))
            .collect::<BTreeMap<_, _>>();
        let kappa = active
            .iter()
            .map(|rung| (rung.clone(), None))
            .collect::<BTreeMap<_, _>>();
        let rho_model = normalizer
            .denominator
            .map(|denominator| (base_step.nll - step.nll) / denominator);
        steps.push(AuditStep {
            step: step.step,
            nll: step.nll,
            hit: step.hit,
            rho_model,
            rungs: readings,
            delta_distance,
            sign,
            kappa,
            mixed_sign: false,
        });
    }
    let mut max_rho_model: Option<f64> = None;
    let mut first_exceeded_step: Option<u64> = None;
    for step in &steps {
        if let Some(value) = step.rho_model {
            max_rho_model = Some(max_rho_model.map_or(value, |best| best.max(value)));
            if value > 1.0 + 1e-9 && first_exceeded_step.is_none() {
                first_exceeded_step = Some(step.step);
            }
        }
    }
    normalizer.status = if normalizer.denominator.is_none() {
        "missing".to_string()
    } else if first_exceeded_step.is_some() {
        "exceeded".to_string()
    } else {
        "usable".to_string()
    };
    normalizer.first_exceeded_step = first_exceeded_step;
    normalizer.max_rho_model = max_rho_model;
    if normalizer.status == "exceeded" {
        normalizer
            .note
            .push_str("；ρ_model 超过 1，说明 L* 不是该方法的可达上界，κ 只作相对斜率参考");
    }
    dynamics::annotate(&mut steps, &active);
    let fork = dynamics::fork(&steps);
    let saturation = dynamics::saturation(&steps, &active);
    let (layer_series, region_shift) = layers::build(&rows, input.trace);

    let mut artifact = AuditArtifact {
        schema: SCHEMA_AUDIT.to_string(),
        meta: AuditMeta {
            created_at: input.created_at.to_string(),
            construction: "read_only_audit".to_string(),
            atlas_version: input.atlas_version.to_string(),
        },
        bindings: AuditBindings {
            ideal_traj_digest: reference.digest.clone(),
            trace_digest: trace::content_digest(input.trace),
            probe_digest: input.probe_digest.to_string(),
            ideal_digest: input.ideal.map(|ideal| ideal.digest.clone()),
            model_id: reference.base.model_id.clone(),
            weight_hash: reference.base.weight_hash.clone(),
            corpus_id: reference.corpus.id.clone(),
            stream_sha256: input.stream.sha256.clone(),
            holdout_chapters,
            n_positions: rows.len() as u64,
        },
        normalizer,
        rungs,
        steps,
        fork,
        saturation,
        layers: layer_series,
        region_shift,
        honesty: honesty(input, &active, &static_rungs, &missing_rungs),
        manifest: AuditManifest {
            trace_steps: input.trace.steps.len(),
            rungs_in_dynamics: active.clone(),
            static_rungs: static_rungs.clone(),
            missing_rungs: missing_rungs.clone(),
            bootstrap_resamples: input.bootstrap_resamples,
            bootstrap_seed: AUDIT_BOOTSTRAP_SEED,
            nll_tolerance: input.nll_tolerance,
            base_gap_tolerance: input.base_gap_tolerance,
            recomputable: true,
        },
        digest: String::new(),
    };
    artifact.digest = super::types::content_digest(&artifact);
    super::validate::validate(&artifact).map_err(AuditError::invalid)?;
    Ok(artifact)
}

fn validate_lineage(input: &AuditInput<'_>) -> Result<(), AuditError> {
    trace::validate(input.trace).map_err(AuditError::invalid)?;
    crate::ideal_traj::validate::validate(input.ideal_traj).map_err(AuditError::invalid)?;
    crate::ideal_traj::validate::validate_binding(input.ideal_traj, input.probe)
        .map_err(AuditError::invalid)?;
    input.probe.validate().map_err(AuditError::invalid)?;

    let mut mismatches = Vec::new();
    let reference = &input.ideal_traj;
    if input.stream.sha256 != reference.corpus.stream_sha256 {
        mismatches.push(format!(
            "stream sha256: 流={} vs 参照={}",
            input.stream.sha256, reference.corpus.stream_sha256
        ));
    }
    if input.probe.corpus.stream_sha256 != input.stream.sha256 {
        mismatches.push("probe 的 stream_sha256 与读到的流不一致".to_string());
    }
    if input.stream.chapters.len() != reference.corpus.n_chapters {
        mismatches.push(format!(
            "章数: 流={} vs 参照={}",
            input.stream.chapters.len(),
            reference.corpus.n_chapters
        ));
    }
    if input.stream.vocab_size != reference.corpus.vocab_size
        || input.stream.vocab_size != input.probe.model.vocab_size
        || input.stream.vocab_size != input.trace.bindings.vocab_size
    {
        mismatches.push("词表大小在三方之间不一致".to_string());
    }
    let trace = &input.trace.bindings;
    for (name, want, got) in [
        (
            "model_id",
            reference.base.model_id.as_str(),
            trace.model_id.as_str(),
        ),
        (
            "weight_hash",
            reference.base.weight_hash.as_str(),
            trace.weight_hash.as_str(),
        ),
        (
            "corpus_id",
            reference.corpus.id.as_str(),
            trace.corpus_id.as_str(),
        ),
        (
            "trace stream sha256",
            input.stream.sha256.as_str(),
            trace.stream_sha256.as_str(),
        ),
        (
            "trace probe sha256",
            input.probe_digest,
            trace.probe_sha256.as_str(),
        ),
    ] {
        if normalize_digest(want) != normalize_digest(got) {
            mismatches.push(format!("{name}: 期望 {want} vs 轨迹 {got}"));
        }
    }
    if trace.model_id != input.probe.model.id
        || trace.weight_hash != input.probe.model.weight_hash
        || trace.corpus_id != input.probe.corpus.id
    {
        mismatches.push("轨迹的模型/语料绑定与 probe 不一致".to_string());
    }
    if trace.holdout_chapters != reference.corpus.holdout_chapters {
        mismatches.push(format!(
            "holdout_chapters: 轨迹={} vs 参照={}",
            trace.holdout_chapters, reference.corpus.holdout_chapters
        ));
    }
    if trace.n_positions != reference.corpus.holdout_tokens {
        mismatches.push(format!(
            "n_positions: 轨迹={} vs 参照={}",
            trace.n_positions, reference.corpus.holdout_tokens
        ));
    }
    if let Some(ideal) = input.ideal {
        crate::ideal::validate::validate(ideal).map_err(AuditError::invalid)?;
        crate::ideal_traj::validate::validate_against_ideal(input.ideal_traj, ideal)
            .map_err(AuditError::invalid)?;
        if let Some(model_nll) = ideal.deviance.model_nll {
            if (model_nll - input.probe.eval.baseline_nll).abs() > input.nll_tolerance {
                mismatches.push(format!(
                    "ideal.deviance.model_nll={model_nll} 与 probe 基线 {} 不一致",
                    input.probe.eval.baseline_nll
                ));
            }
        }
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(AuditError::invalid(mismatches.join("；")))
    }
}

fn rebuild_rows(input: &AuditInput<'_>) -> Result<(Vec<PositionSupport>, usize), AuditError> {
    let reference = &input.ideal_traj;
    let train_chapters = reference.corpus.train_chapters;
    let holdout_chapters = reference.corpus.holdout_chapters;
    let end = train_chapters + holdout_chapters;
    if end > input.stream.chapters.len() {
        return Err(AuditError::invalid("切分超出 token 流章数"));
    }
    let train = &input.stream.chapters[..train_chapters];
    let holdout = &input.stream.chapters[train_chapters..end];
    let (acceptable, rows) = acceptable::build(
        train,
        holdout,
        reference.manifest.order,
        reference.manifest.threshold,
        reference.manifest.cap,
    );
    if acceptable.n_positions != reference.acceptable.n_positions
        || acceptable.max_set_size != reference.acceptable.max_set_size
        || (acceptable.mean_set_size - reference.acceptable.mean_set_size).abs() > 1e-9
        || (acceptable.context_support_rate - reference.acceptable.context_support_rate).abs()
            > 1e-9
        || (acceptable.oov_target_rate - reference.acceptable.oov_target_rate).abs() > 1e-9
    {
        return Err(AuditError::invalid(
            "用当前流重建的可接受集合与 ideal_traj 不一致：切分或流不是同一份",
        ));
    }
    Ok((rows, holdout_chapters))
}

fn step_at_k(step: &trace::TraceStep, expected: usize) -> Result<Vec<u8>, AuditError> {
    let rows = step.hit_bits_at_k.as_ref().ok_or_else(|| {
        AuditError::invalid(format!(
            "trace step {} 缺 hit_bits_at_k：集合值 R0 无法与参照同口径",
            step.step
        ))
    })?;
    let last = rows.last().ok_or_else(|| {
        AuditError::invalid(format!("trace step {} 的 hit_bits_at_k 为空", step.step))
    })?;
    parse_bits(
        last,
        expected,
        &format!("trace step {} hit_bits_at_k", step.step),
    )
    .map_err(AuditError::invalid)
}

fn verify_t0(
    input: &AuditInput<'_>,
    rows: &[PositionSupport],
    base_bits: &[u8],
    base_set_bits: Option<&[u8]>,
) -> Result<(), AuditError> {
    let base = &input.trace.steps[0];
    let mut mismatches = Vec::new();
    if (base.nll - input.probe.eval.baseline_nll).abs() > input.nll_tolerance {
        mismatches.push(format!(
            "t=0 nll={} 与 probe 基线 {} 不一致",
            base.nll, input.probe.eval.baseline_nll
        ));
    }
    if (base.hit - input.probe.eval.baseline_hit).abs() > input.nll_tolerance {
        mismatches.push(format!(
            "t=0 hit={} 与 probe 基线 {} 不一致",
            base.hit, input.probe.eval.baseline_hit
        ));
    }
    let expected_lens: Vec<u64> = (0..input.ideal_traj.corpus.holdout_chapters)
        .map(|chapter| rows.iter().filter(|row| row.chapter == chapter).count() as u64)
        .collect();
    let probe_lens: Vec<u64> = input
        .probe
        .eval
        .per_chapter
        .iter()
        .map(|chapter| chapter.n_tokens)
        .collect();
    if expected_lens != probe_lens {
        mismatches.push("流重建的逐章 token 数与 probe 不一致".to_string());
    }
    if let Some(bits) = base_set_bits {
        let Some(probe_rows) = input.probe.eval.holdout_hits_at_k.as_ref() else {
            mismatches.push("参照 R0 是集合值，但 probe 缺 holdout_hits_at_k".to_string());
            return finish(mismatches);
        };
        let Some(probe_last) = probe_rows.last() else {
            mismatches.push("probe 的 holdout_hits_at_k 为空".to_string());
            return finish(mismatches);
        };
        let probe_bits =
            parse_bits(probe_last, rows.len(), "probe top-k").map_err(AuditError::invalid)?;
        let got_groups = chapter_groups("R0", rows, expected_lens.len(), Some(bits))
            .and_then(|groups| rung_reading(&groups));
        let want_groups = chapter_groups("R0", rows, expected_lens.len(), Some(&probe_bits))
            .and_then(|groups| rung_reading(&groups));
        if let (Some(got), Some(want)) = (got_groups, want_groups) {
            if (got - want).abs() > input.base_gap_tolerance {
                mismatches.push(format!(
                    "t=0 集合值 R0 读数 {got} 与 probe {want} 偏差超过 {}",
                    input.base_gap_tolerance
                ));
            }
        } else {
            mismatches.push("t=0 集合值 R0 无法读数".to_string());
        }
    }
    for step in &input.trace.steps {
        let lens: Vec<u64> = step.per_chapter.iter().map(|c| c.n_tokens).collect();
        if lens != expected_lens {
            mismatches.push(format!(
                "trace step {} 的逐章 token 数与 probe 不一致",
                step.step
            ));
            break;
        }
    }
    for rung in &input.ideal_traj.rungs {
        if !matches!(rung.rung.as_str(), "R0" | "R2" | "R5") {
            continue;
        }
        if rung.status == "missing" || rung.base_value.is_none() {
            continue;
        }
        let r0_bits = if rung.rung == "R0" {
            base_set_bits.or(Some(base_bits))
        } else {
            Some(base_bits)
        };
        let Some(groups) = chapter_groups(&rung.rung, rows, expected_lens.len(), r0_bits) else {
            mismatches.push(format!("{} 在 t=0 无法读数", rung.rung));
            continue;
        };
        let Some(reading) = rung_reading(&groups) else {
            mismatches.push(format!("{} 在 t=0 读数为空", rung.rung));
            continue;
        };
        let want = rung.base_value.expect("上面已检查");
        if (reading - want).abs() > input.base_gap_tolerance {
            mismatches.push(format!(
                "{} t=0 读数 {reading} 与参照 {want} 偏差超过 {}",
                rung.rung, input.base_gap_tolerance
            ));
        }
    }
    let Some(r1_groups) = chapter_groups("R1", rows, expected_lens.len(), None) else {
        mismatches.push("R1 无法读数".to_string());
        return finish(mismatches);
    };
    if let (Some(reading), Some(want)) = (
        rung_reading(&r1_groups),
        input.ideal_traj.rung("R1").and_then(|rung| rung.base_value),
    ) {
        if (reading - want).abs() > 1e-9 {
            mismatches.push(format!("R1 流侧读数 {reading} 与参照 {want} 不一致"));
        }
    }
    finish(mismatches)
}

fn finish(mismatches: Vec<String>) -> Result<(), AuditError> {
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(AuditError::invalid(mismatches.join("；")))
    }
}

fn normalizer(input: &AuditInput<'_>, l0_nll: f64) -> AuditNormalizer {
    let (source, l_star, mut note) = match input.ideal {
        None => (
            "missing",
            None,
            "未提供 atlas.ideal/1：L* 缺失，ρ_model 与 κ 无法计算".to_string(),
        ),
        Some(ideal) => {
            let declared = ideal.deviance.normalizer.as_str();
            let source = match declared {
                "class" => "class",
                "absolute_fallback" => "absolute",
                _ => "missing",
            };
            let l_star = ideal.deviance.normalizer_nll;
            let note = match source {
                "class" => "L* 取线性化类内上限（同函数类最优拟合）",
                "absolute" => "L* 取经验分布绝对上限；它可能低于可学轨迹，ρ_model 可能越过 1",
                _ => "ideal 未给出有效归一化分母",
            };
            (source, l_star, note.to_string())
        }
    };
    let denominator = match l_star {
        Some(l_star) if l0_nll - l_star > 1e-9 => Some(l0_nll - l_star),
        Some(_) => {
            note.push_str("；L0 ≤ L*，没有正 headroom，分母置空");
            None
        }
        None => None,
    };
    AuditNormalizer {
        source: source.to_string(),
        l0_nll: Some(l0_nll),
        l_star_nll: l_star,
        denominator,
        status: if denominator.is_none() {
            "missing".to_string()
        } else {
            "usable".to_string()
        },
        first_exceeded_step: None,
        max_rho_model: None,
        note,
    }
}

fn honesty(
    input: &AuditInput<'_>,
    active: &[String],
    static_rungs: &[String],
    missing_rungs: &[String],
) -> AuditHonesty {
    let r0_set_valued = input
        .ideal_traj
        .rung("R0")
        .is_some_and(|rung| rung.statistic == "token_set_hit_at_k");
    let mut missing = vec![
        if r0_set_valued {
            "target_set_c_hit（top-k 是模型候选集，不是任务可接受集合 C）".to_string()
        } else {
            "set_valued_topk_hit（当前只有 top-1 代理）".to_string()
        },
        "self_path_sampling（真自轨迹时间序列）".to_string(),
        "multi_seed_variance_decomposition（A/B 方差分解）".to_string(),
        "drift_H（跨 step 熵漂移测量）".to_string(),
    ];
    if input.ideal.is_none() {
        missing.push("ideal_normalizer（未提供 atlas.ideal/1）".to_string());
    }
    for rung in missing_rungs {
        missing.push(format!("{rung} 档位测量"));
    }
    let mut limitations = vec![
        "ρ_traj 与 D_traj 只在 probe 留出章的目标位置上定义".to_string(),
        "bootstrap 只重采样章，不重采样训练 seed".to_string(),
        "熵分层使用模型预测熵，不是理想模型的全词表熵".to_string(),
        "R2/R5 读数仍是 top-1 命中的代理".to_string(),
    ];
    if static_rungs.iter().any(|rung| rung == "R1") {
        limitations.push("R1 是流侧静态量，不随训练变化".to_string());
    }
    AuditHonesty {
        evidence_level: "measured_trajectory".to_string(),
        missing_measurements: missing,
        assumptions: vec![
            "trace 与 probe 使用同一留出切分，t=0 对齐通过".to_string(),
            "档位读数按章均值再平均；理想值归一化为 1".to_string(),
            "ρ_model 使用 ideal 归一化分母与同一 probe 的 NLL 口径；ρ_model>1 表示 L* 被训练超越"
                .to_string(),
            format!("进入动力学的档位：{}", active.join(", ")),
        ],
        limitations,
    }
}

fn normalize_digest(value: &str) -> &str {
    value.strip_prefix("sha256:").unwrap_or(value)
}
