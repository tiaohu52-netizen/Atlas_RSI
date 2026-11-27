//! 理想轨迹的自检、probe 绑定与理想模型一致性校验。
//!
//! 轨迹参照一旦贴错模型/语料/切分，R0–R5 的读数就会和训练侧比错对象。
//! `screen` 在消费前必须先过这里：模型指纹、语料指纹、流哈希、切分计数、
//! tokenizer 与目标位置数都要对齐；同时提供 `atlas.ideal/1` 时，两者必须
//! 指向同一格。

use crate::ideal::IdealArtifact;
use crate::probe::ProbeArtifact;

use super::types::{IdealTrajectoryArtifact, TrajRung, SCHEMA_IDEAL_TRAJ, TRAJ_MAX_ORDER};

const RUNG_IDS: [&str; 6] = ["R0", "R1", "R2", "R3", "R4", "R5"];
const STATUSES: [&str; 4] = ["measured", "proxy", "missing", "dropped"];
const SOURCES: [&str; 4] = [
    "stream",
    "probe_holdout_hits",
    "probe_holdout_hits_at_k",
    "none",
];

/// 自洽校验：计数、档位结构、校准汇总、冻结声明与 digest。
pub fn validate(artifact: &IdealTrajectoryArtifact) -> Result<(), String> {
    if artifact.schema != SCHEMA_IDEAL_TRAJ {
        return Err(format!(
            "schema 应为 {SCHEMA_IDEAL_TRAJ}，实际 {}",
            artifact.schema
        ));
    }
    if !artifact.frozen.frozen_at_t0 {
        return Err("理想轨迹必须冻结在 t=0".to_string());
    }
    if !artifact.frozen.read_only {
        return Err("理想轨迹必须只读".to_string());
    }
    if artifact.frozen.used_in_loss {
        return Err("理想轨迹绝不能进入 loss".to_string());
    }
    let expected_chapters = artifact.corpus.train_chapters + artifact.corpus.holdout_chapters;
    if expected_chapters != artifact.corpus.n_chapters {
        return Err(format!(
            "train + holdout 章数 {expected_chapters} != n_chapters {}",
            artifact.corpus.n_chapters
        ));
    }
    if artifact.corpus.train_tokens == 0 || artifact.corpus.holdout_tokens == 0 {
        return Err("train_tokens / holdout_tokens 必须为正".to_string());
    }
    if artifact.corpus.stream_sha256.trim().is_empty() {
        return Err("corpus.stream_sha256 为空".to_string());
    }
    if artifact.corpus.vocab_size == 0 {
        return Err("corpus.vocab_size 必须为正".to_string());
    }

    let acceptable = &artifact.acceptable;
    if acceptable.construction != "empirical_ngram_successor_head" {
        return Err(format!(
            "acceptable.construction 未知：{}",
            acceptable.construction
        ));
    }
    if !matches!(acceptable.status.as_str(), "built" | "coverage_gap") {
        return Err(format!("acceptable.status 未知：{}", acceptable.status));
    }
    if acceptable.order == 0 || acceptable.order > TRAJ_MAX_ORDER {
        return Err(format!(
            "acceptable.order {} 必须在 1..={TRAJ_MAX_ORDER}",
            acceptable.order
        ));
    }
    if !(acceptable.threshold > 0.0 && acceptable.threshold <= 1.0) {
        return Err(format!(
            "acceptable.threshold={} 必须在 (0,1]",
            acceptable.threshold
        ));
    }
    if acceptable.cap == 0 {
        return Err("acceptable.cap 必须为正".to_string());
    }
    if !acceptable.include_observed {
        return Err("acceptable.include_observed 必须为 true：T* 需要在词表内存在".to_string());
    }
    if acceptable.n_positions != artifact.corpus.holdout_tokens {
        return Err(format!(
            "acceptable.n_positions {} != corpus.holdout_tokens {}",
            acceptable.n_positions, artifact.corpus.holdout_tokens
        ));
    }
    for (name, value) in [
        ("acceptable.mean_set_size", acceptable.mean_set_size),
        (
            "acceptable.context_support_rate",
            acceptable.context_support_rate,
        ),
        ("acceptable.oov_target_rate", acceptable.oov_target_rate),
    ] {
        if !value.is_finite() {
            return Err(format!("{name} 不是有限数"));
        }
    }
    let cap_ceiling = acceptable.cap as f64 + 1.0;
    if acceptable.mean_set_size < 1.0 || acceptable.mean_set_size > cap_ceiling + 1e-9 {
        return Err(format!(
            "mean_set_size={} 不在 [1, cap+1={cap_ceiling}]",
            acceptable.mean_set_size
        ));
    }
    if acceptable.max_set_size == 0 || acceptable.max_set_size > acceptable.cap + 1 {
        return Err(format!(
            "max_set_size={} 不在 [1, cap+1={}]",
            acceptable.max_set_size,
            acceptable.cap + 1
        ));
    }
    for (name, value) in [
        (
            "acceptable.context_support_rate",
            acceptable.context_support_rate,
        ),
        ("acceptable.oov_target_rate", acceptable.oov_target_rate),
    ] {
        if !(0.0..=1.0).contains(&value) {
            return Err(format!("{name}={value} 不在 [0,1]"));
        }
    }

    if artifact.rungs.len() != RUNG_IDS.len() {
        return Err(format!(
            "档位数 {} != {}",
            artifact.rungs.len(),
            RUNG_IDS.len()
        ));
    }
    for (rung, expected_id) in artifact.rungs.iter().zip(RUNG_IDS) {
        if rung.rung != expected_id {
            return Err(format!(
                "档位顺序错误：期望 {expected_id}，实际 {}",
                rung.rung
            ));
        }
        validate_rung(rung)?;
    }
    let count = |status: &str| artifact.rungs.iter().filter(|r| r.status == status).count();
    let calibration = &artifact.calibration;
    if calibration.measured != count("measured")
        || calibration.proxy != count("proxy")
        || calibration.dropped != count("dropped")
        || calibration.missing != count("missing")
    {
        return Err("calibration 计数与档位状态不一致".to_string());
    }
    if !calibration.min_separation.is_finite() || calibration.min_separation < 0.0 {
        return Err("calibration.min_separation 必须是非负有限数".to_string());
    }
    if calibration.min_separation != artifact.manifest.min_separation {
        return Err("calibration.min_separation != manifest 口径".to_string());
    }

    if artifact.manifest.order != acceptable.order
        || artifact.manifest.threshold != acceptable.threshold
        || artifact.manifest.cap != acceptable.cap
        || artifact.manifest.include_observed != acceptable.include_observed
    {
        return Err("manifest 与 acceptable 构造口径不一致".to_string());
    }
    if artifact.manifest.stream_sha256 != artifact.corpus.stream_sha256 {
        return Err("manifest.stream_sha256 != corpus.stream_sha256".to_string());
    }
    if !artifact.manifest.recomputable {
        return Err("理想轨迹必须声明可复算".to_string());
    }
    if !artifact.frozen.manifest_digest.is_empty()
        && artifact.frozen.manifest_digest != super::types::manifest_digest(artifact)
    {
        return Err("frozen.manifest_digest 与 manifest 不一致".to_string());
    }
    if !artifact.digest.is_empty() && artifact.digest != super::types::content_digest(artifact) {
        return Err("digest 与内容不一致".to_string());
    }
    Ok(())
}

fn validate_rung(rung: &TrajRung) -> Result<(), String> {
    if !STATUSES.contains(&rung.status.as_str()) {
        return Err(format!("{} 的 status 未知：{}", rung.rung, rung.status));
    }
    if !SOURCES.contains(&rung.source.as_str()) {
        return Err(format!("{} 的 source 未知：{}", rung.rung, rung.source));
    }
    if rung.ideal_value != 1.0 {
        return Err(format!("{} 的 ideal_value 必须为 1", rung.rung));
    }
    match rung.status.as_str() {
        "missing" => {
            if rung.base_value.is_some()
                || rung.distance.is_some()
                || rung.sd.is_some()
                || rung.separation.is_some()
                || rung.discriminates.is_some()
                || rung.bootstrap.is_some()
            {
                return Err(format!("{} 标 missing 却带读数", rung.rung));
            }
            if rung.missing_measurements.is_empty() {
                return Err(format!("{} 标 missing 却没写缺什么", rung.rung));
            }
        }
        _ => {
            let base = rung
                .base_value
                .ok_or_else(|| format!("{} 缺 base_value", rung.rung))?;
            let distance = rung
                .distance
                .ok_or_else(|| format!("{} 缺 distance", rung.rung))?;
            let sd = rung.sd.ok_or_else(|| format!("{} 缺 sd", rung.rung))?;
            let discriminates = rung
                .discriminates
                .ok_or_else(|| format!("{} 缺 discriminates", rung.rung))?;
            for (name, value) in [("base_value", base), ("distance", distance), ("sd", sd)] {
                if !value.is_finite() {
                    return Err(format!("{} 的 {name} 不是有限数", rung.rung));
                }
            }
            if !(0.0..=1.0).contains(&base) {
                return Err(format!("{} 的 base_value={base} 不在 [0,1]", rung.rung));
            }
            if (distance - (1.0 - base)).abs() > 1e-9 {
                return Err(format!(
                    "{} 的 distance={distance} != 1 − base={}",
                    rung.rung,
                    1.0 - base
                ));
            }
            if sd > 1e-12 && rung.separation.is_none() {
                return Err(format!("{} 有方差却缺 separation", rung.rung));
            }
            if sd <= 1e-12 && rung.separation.is_some() {
                return Err(format!("{} 方差为 0 却给了 separation", rung.rung));
            }
            if rung.bootstrap.is_none() {
                return Err(format!("{} 缺 bootstrap 区间", rung.rung));
            }
            if rung.status == "dropped" && discriminates {
                return Err(format!("{} 标 dropped 却 discriminates=true", rung.rung));
            }
            if matches!(rung.status.as_str(), "measured" | "proxy") && !discriminates {
                return Err(format!("{} 标 {} 但判别力不足", rung.rung, rung.status));
            }
        }
    }
    Ok(())
}

/// 绑定校验：轨迹参照必须与 probe 指向同一个模型、语料与切分。
pub fn validate_binding(
    artifact: &IdealTrajectoryArtifact,
    probe: &ProbeArtifact,
) -> Result<(), String> {
    probe.validate()?;
    let mut mismatches = Vec::new();
    for (name, want, got) in [
        (
            "model_id",
            artifact.base.model_id.as_str(),
            probe.model.id.as_str(),
        ),
        (
            "weight_hash",
            artifact.base.weight_hash.as_str(),
            probe.model.weight_hash.as_str(),
        ),
        (
            "declaration_hash",
            artifact.base.declaration_hash.as_str(),
            probe.model.declaration_hash.as_str(),
        ),
        (
            "corpus_id",
            artifact.corpus.id.as_str(),
            probe.corpus.id.as_str(),
        ),
        (
            "corpus_path",
            artifact.corpus.path.as_str(),
            probe.corpus.path.as_str(),
        ),
        (
            "corpus_fingerprint",
            artifact.corpus.fingerprint.as_str(),
            probe.corpus.fingerprint.as_str(),
        ),
        (
            "tokenizer_id",
            artifact.corpus.tokenizer_id.as_str(),
            probe.tokenizer.id.as_str(),
        ),
    ] {
        if want != got {
            mismatches.push(format!("{name}: 轨迹={want} vs probe={got}"));
        }
    }
    if artifact.corpus.train_chapters != probe.corpus.train_chapters {
        mismatches.push(format!(
            "train_chapters: 轨迹={} vs probe={}",
            artifact.corpus.train_chapters, probe.corpus.train_chapters
        ));
    }
    if artifact.corpus.holdout_chapters != probe.corpus.holdout_chapters {
        mismatches.push(format!(
            "holdout_chapters: 轨迹={} vs probe={}",
            artifact.corpus.holdout_chapters, probe.corpus.holdout_chapters
        ));
    }
    if artifact.corpus.train_tokens != probe.corpus.train_tokens {
        mismatches.push(format!(
            "train_tokens: 轨迹={} vs probe={}",
            artifact.corpus.train_tokens, probe.corpus.train_tokens
        ));
    }
    if artifact.corpus.holdout_tokens != probe.eval.n_tokens {
        mismatches.push(format!(
            "holdout_tokens: 轨迹={} vs probe.eval.n_tokens={}",
            artifact.corpus.holdout_tokens, probe.eval.n_tokens
        ));
    }
    if artifact.corpus.vocab_size != probe.model.vocab_size {
        mismatches.push(format!(
            "vocab_size: 轨迹={} vs probe={}",
            artifact.corpus.vocab_size, probe.model.vocab_size
        ));
    }
    let want = probe.corpus.stream_sha256.trim_start_matches("sha256:");
    if artifact.corpus.stream_sha256 != want {
        mismatches.push(format!(
            "stream_sha256: 轨迹={} vs probe={want}",
            artifact.corpus.stream_sha256
        ));
    }
    // R0 的读数口径必须与 probe 实际测到的内容一致：有 top-k 就用集合命中，
    // 缺测才允许回退 top-1；不能把 top-1 代理冒充成集合命中。
    if let Some(r0) = artifact.rung("R0") {
        if matches!(r0.status.as_str(), "measured" | "proxy" | "dropped") {
            let expected = if probe.eval.holdout_hits_at_k.is_some() {
                ("token_set_hit_at_k", "probe_holdout_hits_at_k")
            } else {
                ("token_top1_hit", "probe_holdout_hits")
            };
            if r0.statistic != expected.0 || r0.source != expected.1 {
                mismatches.push(format!(
                    "R0 口径: 轨迹=({}, {}) vs probe 要求=({}, {})",
                    r0.statistic, r0.source, expected.0, expected.1
                ));
            }
        }
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(mismatches.join("；"))
    }
}

/// 同时提供理想模型时，两者必须指向同一模型、语料、流与切分。
pub fn validate_against_ideal(
    artifact: &IdealTrajectoryArtifact,
    ideal: &IdealArtifact,
) -> Result<(), String> {
    let mut mismatches = Vec::new();
    for (name, got, want) in [
        (
            "model_id",
            artifact.base.model_id.as_str(),
            ideal.base.model_id.as_str(),
        ),
        (
            "weight_hash",
            artifact.base.weight_hash.as_str(),
            ideal.base.weight_hash.as_str(),
        ),
        (
            "declaration_hash",
            artifact.base.declaration_hash.as_str(),
            ideal.base.declaration_hash.as_str(),
        ),
        (
            "corpus_id",
            artifact.corpus.id.as_str(),
            ideal.corpus.id.as_str(),
        ),
        (
            "corpus_path",
            artifact.corpus.path.as_str(),
            ideal.corpus.path.as_str(),
        ),
        (
            "corpus_fingerprint",
            artifact.corpus.fingerprint.as_str(),
            ideal.corpus.fingerprint.as_str(),
        ),
        (
            "tokenizer_id",
            artifact.corpus.tokenizer_id.as_str(),
            ideal.corpus.tokenizer_id.as_str(),
        ),
        (
            "stream_sha256",
            artifact.corpus.stream_sha256.as_str(),
            ideal.corpus.stream_sha256.as_str(),
        ),
    ] {
        if got != want {
            mismatches.push(format!("{name}: 轨迹={got} vs 理想={want}"));
        }
    }
    if artifact.corpus.train_chapters != ideal.corpus.train_chapters
        || artifact.corpus.holdout_chapters != ideal.corpus.holdout_chapters
    {
        mismatches.push("train/holdout 切分不一致".to_string());
    }
    if artifact.corpus.train_tokens != ideal.corpus.train_tokens {
        mismatches.push(format!(
            "train_tokens: 轨迹={} vs 理想={}",
            artifact.corpus.train_tokens, ideal.corpus.train_tokens
        ));
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(mismatches.join("；"))
    }
}
