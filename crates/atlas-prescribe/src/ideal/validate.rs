//! 理想模型的自检与绑定校验。
//!
//! 理想参照一旦贴错模型或语料，后续所有距离都会比错对象。因此消费方
//! （`screen`）必须先做绑定校验：模型指纹、语料指纹、tokenizer、切分计数、
//! 流哈希与 n-gram 阶数都要对齐；同阶时还要求 NLL 与画像逐位一致。

use crate::ideal::types::{IdealArtifact, IDEAL_MAX_ORDER, SCHEMA_IDEAL};
use crate::probe::ProbeArtifact;
use crate::profile::CorpusProfile;

/// 自洽校验：产物内部计数、区间、冻结声明与 digest。
pub fn validate(artifact: &IdealArtifact) -> Result<(), String> {
    if artifact.schema != SCHEMA_IDEAL {
        return Err(format!(
            "schema 应为 {SCHEMA_IDEAL}，实际 {}",
            artifact.schema
        ));
    }
    if !artifact.frozen.frozen_at_t0 {
        return Err("理想参照必须冻结在 t=0".to_string());
    }
    if !artifact.frozen.read_only {
        return Err("理想参照必须只读".to_string());
    }
    if artifact.frozen.used_in_loss {
        return Err("理想参照绝不能进入 loss".to_string());
    }
    let expected_chapters = artifact.corpus.train_chapters + artifact.corpus.holdout_chapters;
    if expected_chapters != artifact.corpus.n_chapters {
        return Err(format!(
            "train + holdout 章数 {expected_chapters} != n_chapters {}",
            artifact.corpus.n_chapters
        ));
    }
    if artifact.absolute.order == 0 || artifact.absolute.order > IDEAL_MAX_ORDER {
        return Err(format!(
            "absolute.order {} 必须在 1..={IDEAL_MAX_ORDER}",
            artifact.absolute.order
        ));
    }
    if artifact.absolute.per_chapter_tokens.len() != artifact.corpus.holdout_chapters
        || artifact.absolute.per_chapter_nll.len() != artifact.corpus.holdout_chapters
    {
        return Err("absolute 的逐章数组长度 != holdout_chapters".to_string());
    }
    let sum_tokens: u64 = artifact.absolute.per_chapter_tokens.iter().sum();
    if sum_tokens != artifact.absolute.n_tokens {
        return Err(format!(
            "逐章 token 之和 {sum_tokens} != absolute.n_tokens {}",
            artifact.absolute.n_tokens
        ));
    }
    if artifact.reachability.n_positions != artifact.absolute.n_tokens {
        return Err(format!(
            "reachability.n_positions {} != absolute.n_tokens {}",
            artifact.reachability.n_positions, artifact.absolute.n_tokens
        ));
    }
    for (name, value) in [
        ("absolute.nll_per_token", artifact.absolute.nll_per_token),
        (
            "absolute.macro_nll_per_token",
            artifact.absolute.macro_nll_per_token,
        ),
        (
            "reachability.target_seen_rate",
            artifact.reachability.target_seen_rate,
        ),
        (
            "reachability.unreachable_rate",
            artifact.reachability.unreachable_rate,
        ),
        (
            "reachability.low_context_rate",
            artifact.reachability.low_context_rate,
        ),
    ] {
        if !value.is_finite() {
            return Err(format!("{name} 不是有限数"));
        }
    }
    for (name, value) in [
        (
            "reachability.target_seen_rate",
            artifact.reachability.target_seen_rate,
        ),
        (
            "reachability.unreachable_rate",
            artifact.reachability.unreachable_rate,
        ),
        (
            "reachability.low_context_rate",
            artifact.reachability.low_context_rate,
        ),
        ("absolute.top1_hit", artifact.absolute.top1_hit),
        ("absolute.top5_hit", artifact.absolute.top5_hit),
    ] {
        if !(0.0..=1.0).contains(&value) {
            return Err(format!("{name}={value} 不在 [0,1]"));
        }
    }
    match artifact.absolute.status.as_str() {
        "available" => {
            if artifact.absolute.is_upper_bound != Some(true) {
                return Err("absolute 标 available 但 is_upper_bound != true".to_string());
            }
            if artifact
                .absolute
                .bound_gap_nll
                .map_or(true, |gap| gap < -1e-9)
            {
                return Err("available 但 bound_gap_nll 为负".to_string());
            }
        }
        "not_upper_bound" => {
            if artifact.absolute.is_upper_bound != Some(false) {
                return Err("absolute 标 not_upper_bound 但 is_upper_bound != false".to_string());
            }
            if artifact.deviance.d_model_nll.is_some() {
                return Err("绝对上限已证伪，d_model_nll 必须为 null".to_string());
            }
            if artifact
                .absolute
                .bound_gap_nll
                .map_or(true, |gap| gap >= 0.0)
            {
                return Err("not_upper_bound 但 bound_gap_nll 不是负数".to_string());
            }
        }
        "unchecked" => {
            if artifact.absolute.is_upper_bound.is_some() {
                return Err("absolute 标 unchecked 但带 is_upper_bound".to_string());
            }
        }
        "coverage_gap" => {}
        other => return Err(format!("未知 absolute.status={other}")),
    }
    if artifact.class.status == "available" {
        if artifact.class.class_nll.is_none() || artifact.class.class_bpc.is_none() {
            return Err("class 标 available 但 class_nll/class_bpc 缺失".to_string());
        }
    } else if artifact.class.class_nll.is_some() {
        return Err("class 标 coverage_gap 却带 class_nll".to_string());
    }
    if artifact.deviance.normalizer == "class" && artifact.class.class_nll.is_none() {
        return Err("normalizer=class 但 class_nll 缺失".to_string());
    }
    if artifact.manifest.order != artifact.absolute.order {
        return Err(format!(
            "manifest.order {} != absolute.order {}",
            artifact.manifest.order, artifact.absolute.order
        ));
    }
    if artifact.manifest.stream_sha256 != artifact.corpus.stream_sha256 {
        return Err("manifest.stream_sha256 != corpus.stream_sha256".to_string());
    }
    if !artifact.manifest.recomputable {
        return Err("理想参照必须声明可复算".to_string());
    }
    if !artifact.frozen.manifest_digest.is_empty()
        && artifact.frozen.manifest_digest != super::types::manifest_digest(artifact)
    {
        return Err("frozen.manifest_digest 与 manifest 不一致".to_string());
    }
    if let Some(tpc) = artifact.corpus.tokens_per_char {
        if !tpc.is_finite() || tpc <= 0.0 {
            return Err(format!("tokens_per_char={tpc} 必须是有限正数"));
        }
    }
    if !artifact.digest.is_empty() && artifact.digest != super::content_digest(artifact) {
        return Err("digest 与内容不一致".to_string());
    }
    Ok(())
}

/// 绑定校验：理想参照必须与 probe / profile 指向同一个模型和同一份语料。
pub fn validate_binding(
    artifact: &IdealArtifact,
    probe: &ProbeArtifact,
    profile: &CorpusProfile,
) -> Result<(), String> {
    let mut mismatches: Vec<String> = Vec::new();
    let mut check = |name: &str, want: &str, got: &str| {
        if want != got {
            mismatches.push(format!("{name}: ideal={want} vs 输入={got}"));
        }
    };
    check("model_id", &artifact.base.model_id, &probe.model.id);
    check(
        "weight_hash",
        &artifact.base.weight_hash,
        &probe.model.weight_hash,
    );
    check("corpus_id", &artifact.corpus.id, &probe.corpus.id);
    check("corpus_path", &artifact.corpus.path, &probe.corpus.path);
    check(
        "corpus_fingerprint",
        &artifact.corpus.fingerprint,
        &probe.corpus.fingerprint,
    );
    check(
        "stream_sha256",
        &artifact.corpus.stream_sha256,
        probe.corpus.stream_sha256.trim_start_matches("sha256:"),
    );
    check(
        "tokenizer_id",
        &artifact.corpus.tokenizer_id,
        &probe.tokenizer.id,
    );
    check("profile.corpus_id", &artifact.corpus.id, &profile.corpus_id);
    check(
        "profile.model_id",
        &artifact.base.model_id,
        &profile.model_id,
    );
    check(
        "profile.source.fingerprint",
        &artifact.corpus.fingerprint,
        &profile.source.fingerprint,
    );
    if artifact.corpus.vocab_size != probe.model.vocab_size {
        mismatches.push(format!(
            "vocab_size: ideal={} vs probe={}",
            artifact.corpus.vocab_size, probe.model.vocab_size
        ));
    }
    if artifact.corpus.tokenizer_id != profile.tokenizer.id {
        mismatches.push(format!(
            "tokenizer_id: ideal={} vs profile={}",
            artifact.corpus.tokenizer_id, profile.tokenizer.id
        ));
    }
    if artifact.corpus.vocab_size != profile.tokenizer.vocab_size {
        mismatches.push(format!(
            "profile.vocab_size: ideal={} vs profile={}",
            artifact.corpus.vocab_size, profile.tokenizer.vocab_size
        ));
    }
    for (name, ideal, probe_value) in [
        (
            "train_chapters",
            artifact.corpus.train_chapters,
            probe.corpus.train_chapters,
        ),
        (
            "holdout_chapters",
            artifact.corpus.holdout_chapters,
            probe.corpus.holdout_chapters,
        ),
    ] {
        if ideal != probe_value {
            mismatches.push(format!("{name}: ideal={ideal} vs probe={probe_value}"));
        }
    }
    for (name, ideal, profile_value) in [
        (
            "profile.train_chapters",
            artifact.corpus.train_chapters,
            profile.split.train_chapters,
        ),
        (
            "profile.holdout_chapters",
            artifact.corpus.holdout_chapters,
            profile.split.holdout_chapters,
        ),
    ] {
        if ideal != profile_value {
            mismatches.push(format!("{name}: ideal={ideal} vs profile={profile_value}"));
        }
    }
    if artifact.corpus.train_tokens != probe.corpus.train_tokens {
        mismatches.push(format!(
            "train_tokens: ideal={} vs probe={}",
            artifact.corpus.train_tokens, probe.corpus.train_tokens
        ));
    }
    if artifact.corpus.holdout_tokens != probe.corpus.holdout_tokens {
        mismatches.push(format!(
            "holdout_tokens: ideal={} vs probe={}",
            artifact.corpus.holdout_tokens, probe.corpus.holdout_tokens
        ));
    }
    if artifact.corpus.train_tokens != profile.split.train_tokens {
        mismatches.push(format!(
            "profile.train_tokens: ideal={} vs profile={}",
            artifact.corpus.train_tokens, profile.split.train_tokens
        ));
    }
    if artifact.corpus.holdout_tokens != profile.split.holdout_tokens {
        mismatches.push(format!(
            "profile.holdout_tokens: ideal={} vs profile={}",
            artifact.corpus.holdout_tokens, profile.split.holdout_tokens
        ));
    }
    // 同阶时，绝对上限必须与画像的零训练上限逐位一致；不同阶不可比，跳过。
    if profile.ngram.ceiling.order == artifact.absolute.order {
        let delta = (profile.ngram.ceiling.nll_per_token - artifact.absolute.nll_per_token).abs();
        if delta > 1e-9 {
            mismatches.push(format!(
                "nll_per_token: ideal={} vs profile={}（差 {delta:.3e}）",
                artifact.absolute.nll_per_token, profile.ngram.ceiling.nll_per_token
            ));
        }
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(mismatches.join("；"))
    }
}
