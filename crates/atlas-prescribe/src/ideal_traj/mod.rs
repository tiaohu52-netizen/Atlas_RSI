//! `atlas.ideal_traj/1` —— 零训练理想轨迹的构造入口。
//!
//! 模块划分：
//! - [`types`]：产物契约与 digest；
//! - `acceptable`：可接受集合 `C`（训练集上下文后继头部 ∪ 观测 token）；
//! - `rungs`：R0–R5 读数与判别力校准；
//! - `validate`：自检与 probe 绑定校验。
//!
//! 构造只读 token 流与可选的 `atlas.probe/1`，不加载权重、不训练、不写回。
//! 缺测量（R3/R4、无 probe 的 R0/R2/R5）显式写 `missing`，不补默认值。

pub(crate) mod acceptable;
pub(crate) mod rungs;
pub mod types;
pub(crate) mod validate;

#[cfg(test)]
mod tests;

pub use types::{
    content_digest, manifest_digest, AcceptableSet, IdealTrajectoryArtifact, TrajBase,
    TrajCalibration, TrajCorpus, TrajManifest, TrajMeta, TrajRung, DEFAULT_ACCEPTABLE_CAP,
    DEFAULT_ACCEPTABLE_TAU, DEFAULT_MIN_SEPARATION, SCHEMA_IDEAL_TRAJ, TRAJ_BOOTSTRAP_SEED,
    TRAJ_MAX_ORDER,
};
pub use validate::{validate, validate_against_ideal, validate_binding};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::ideal::FrozenRef;
use crate::probe::ProbeArtifact;
use crate::stream::TokenStream;

/// 构造输入。
#[derive(Debug, Clone)]
pub struct TrajInput<'a> {
    /// 模型标识。
    pub model_id: &'a str,
    /// t=0 权重指纹。
    pub weight_hash: &'a str,
    /// 声明产物哈希。
    pub declaration_hash: &'a str,
    /// 语料标识。
    pub corpus_id: &'a str,
    /// 原始语料路径。
    pub corpus_path: &'a str,
    /// 原始语料指纹。
    pub corpus_fingerprint: &'a str,
    /// tokenizer 标识。
    pub tokenizer_id: &'a str,
    /// 训练章数。
    pub train_chapters: usize,
    /// 留出章数。
    pub holdout_chapters: usize,
    /// 可接受集合阶数。
    pub order: usize,
    /// 可接受集合频率阈值。
    pub threshold: f64,
    /// 可接受集合容量上限。
    pub cap: usize,
    /// 判别力阈值。
    pub min_separation: f64,
    /// bootstrap 重采样次数。
    pub bootstrap_resamples: usize,
    /// 创建时间。
    pub created_at: String,
    /// 可选的 t=0 测量；提供时 R0/R2/R5 可读，并做身份校验。
    pub probe: Option<&'a ProbeArtifact>,
}

/// `atlas.ideal_traj_request/1` 的 schema 标识。
pub const SCHEMA_IDEAL_TRAJ_REQUEST: &str = "atlas.ideal_traj_request/1";

/// 构造理想轨迹的调用方参数（`atlas.ideal_traj_request/1`）。
///
/// 身份来源二选一：给 `probe`（身份从探针取），或手填 `model_id` .. `holdout_chapters`。
/// 两侧都不给、或都给、或手填缺项，都由 [`IdealTrajRequest::resolve`] 拒收。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct IdealTrajRequest {
    /// t=0 探针；与手填身份二选一。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<ProbeArtifact>,
    /// 手填身份：模型标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// 手填身份：t=0 权重指纹。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_hash: Option<String>,
    /// 手填身份：声明产物哈希。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declaration_hash: Option<String>,
    /// 手填身份：语料标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus_id: Option<String>,
    /// 手填身份：原始语料路径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus_path: Option<String>,
    /// 手填身份：原始语料指纹。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus_fingerprint: Option<String>,
    /// 手填身份：tokenizer 标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_id: Option<String>,
    /// 手填身份：训练章数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_chapters: Option<usize>,
    /// 手填身份：留出章数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holdout_chapters: Option<usize>,
    /// 可接受集合阶数；1..=TRAJ_MAX_ORDER。
    pub order: usize,
    /// 可接受集合频率阈值；(0,1]。
    pub threshold: f64,
    /// 可接受集合容量上限；> 0。
    pub cap: usize,
    /// 判别力阈值；非负有限。
    pub min_separation: f64,
    /// bootstrap 重采样次数；> 0。
    pub bootstrap_resamples: usize,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
}

/// 解出的身份与参数（`TrajInput` 的扁平形态）。
#[derive(Debug)]
pub struct IdealTrajBinding {
    /// 模型标识。
    pub model_id: String,
    /// t=0 权重指纹。
    pub weight_hash: String,
    /// 声明产物哈希。
    pub declaration_hash: String,
    /// 语料标识。
    pub corpus_id: String,
    /// 原始语料路径。
    pub corpus_path: String,
    /// 原始语料指纹。
    pub corpus_fingerprint: String,
    /// tokenizer 标识。
    pub tokenizer_id: String,
    /// 训练章数。
    pub train_chapters: usize,
    /// 留出章数。
    pub holdout_chapters: usize,
}

impl IdealTrajRequest {
    /// 解出身份；`probe` 与手填身份二选一，参数必须完整且在口径内。
    pub fn resolve(&self) -> Result<(IdealTrajBinding, Option<&ProbeArtifact>), String> {
        if self.order == 0 || self.order > TRAJ_MAX_ORDER {
            return Err(format!("可接受集合阶数必须在 1..={TRAJ_MAX_ORDER}"));
        }
        if !(self.threshold > 0.0 && self.threshold <= 1.0) {
            return Err("频率阈值必须在 (0,1]".to_string());
        }
        if self.cap == 0 {
            return Err("容量上限必须 > 0".to_string());
        }
        if !self.min_separation.is_finite() || self.min_separation < 0.0 {
            return Err("判别力阈值必须是非负有限浮点".to_string());
        }
        if self.bootstrap_resamples == 0 {
            return Err("bootstrap 重采样次数必须 > 0".to_string());
        }
        if let Some(probe) = &self.probe {
            return Ok((
                IdealTrajBinding {
                    model_id: probe.model.id.clone(),
                    weight_hash: probe.model.weight_hash.clone(),
                    declaration_hash: probe.model.declaration_hash.clone(),
                    corpus_id: probe.corpus.id.clone(),
                    corpus_path: probe.corpus.path.clone(),
                    corpus_fingerprint: probe.corpus.fingerprint.clone(),
                    tokenizer_id: probe.tokenizer.id.clone(),
                    train_chapters: probe.corpus.train_chapters,
                    holdout_chapters: probe.corpus.holdout_chapters,
                },
                Some(probe),
            ));
        }
        let pick = |name: &str, value: &Option<String>| {
            value
                .clone()
                .filter(|text| !text.is_empty())
                .ok_or_else(|| format!("手填身份缺 `{name}`（或者改给 `probe`）"))
        };
        Ok((
            IdealTrajBinding {
                model_id: pick("model_id", &self.model_id)?,
                weight_hash: pick("weight_hash", &self.weight_hash)?,
                declaration_hash: pick("declaration_hash", &self.declaration_hash)?,
                corpus_id: pick("corpus_id", &self.corpus_id)?,
                corpus_path: pick("corpus_path", &self.corpus_path)?,
                corpus_fingerprint: pick("corpus_fingerprint", &self.corpus_fingerprint)?,
                tokenizer_id: pick("tokenizer_id", &self.tokenizer_id)?,
                train_chapters: self
                    .train_chapters
                    .ok_or_else(|| "手填身份缺 `train_chapters`（或者改给 `probe`）".to_string())?,
                holdout_chapters: self
                    .holdout_chapters
                    .ok_or_else(|| "手填身份缺 `holdout_chapters`（或者改给 `probe`）".to_string())?,
            },
            None,
        ))
    }
}

/// 构造失败原因。
#[derive(Debug, thiserror::Error)]
pub enum TrajError {
    /// 切分越界。
    #[error("切分越界：训练 {train} + 留出 {holdout} 超过流内章节 {total}")]
    SplitOutOfRange {
        /// 请求的训练章数。
        train: usize,
        /// 请求的留出章数。
        holdout: usize,
        /// 流内总章数。
        total: usize,
    },
    /// 训练集为空。
    #[error("训练集为空：可接受集合无定义")]
    EmptyTrain,
    /// 留出集没有目标位置。
    #[error("留出集没有目标位置（每章至少 2 个 token）：理想轨迹无定义")]
    NoHoldoutTargets,
    /// 与 probe 身份不一致。
    #[error("理想轨迹与 probe 身份不一致：{0}")]
    Identity(String),
    /// 内部数字不合法。
    #[error("理想轨迹构造失败：{0}")]
    Invalid(String),
}

/// 构造 `atlas.ideal_traj/1`。
pub fn build(
    input: &TrajInput<'_>,
    stream: &TokenStream,
) -> Result<IdealTrajectoryArtifact, TrajError> {
    let expected = input.train_chapters + input.holdout_chapters;
    if expected > stream.chapters.len() {
        return Err(TrajError::SplitOutOfRange {
            train: input.train_chapters,
            holdout: input.holdout_chapters,
            total: stream.chapters.len(),
        });
    }
    if !input.min_separation.is_finite() || input.min_separation < 0.0 {
        return Err(TrajError::Invalid(format!(
            "min_separation={} 必须是非负有限数",
            input.min_separation
        )));
    }
    if input.bootstrap_resamples == 0 {
        return Err(TrajError::Invalid(
            "bootstrap_resamples 必须为正".to_string(),
        ));
    }
    let train = &stream.chapters[..input.train_chapters];
    let holdout = &stream.chapters[input.train_chapters..expected];
    let train_tokens: u64 = train.iter().map(|chapter| chapter.len() as u64).sum();
    if train_tokens == 0 {
        return Err(TrajError::EmptyTrain);
    }
    // 与 probe 口径一致：位置 0 没有左上下文，不计目标。
    let holdout_targets: u64 = holdout
        .iter()
        .map(|chapter| chapter.len().saturating_sub(1) as u64)
        .sum();
    if holdout_targets == 0 {
        return Err(TrajError::NoHoldoutTargets);
    }

    if let Some(probe) = input.probe {
        check_probe_identity(input, stream, probe, train_tokens, holdout_targets)?;
    }

    let (acceptable, rows) =
        acceptable::build(train, holdout, input.order, input.threshold, input.cap);
    let (rungs, calibration) = rungs::build(&rungs::RungInput {
        rows: &rows,
        holdout_chapters: input.holdout_chapters,
        probe: input.probe,
        bootstrap_resamples: input.bootstrap_resamples,
        min_separation: input.min_separation,
    });

    let mut artifact = IdealTrajectoryArtifact {
        schema: SCHEMA_IDEAL_TRAJ.to_string(),
        meta: TrajMeta {
            created_at: input.created_at.clone(),
            construction: "zero_training".to_string(),
            atlas_version: env!("CARGO_PKG_VERSION").to_string(),
        },
        base: TrajBase {
            model_id: input.model_id.to_string(),
            weight_hash: input.weight_hash.to_string(),
            declaration_hash: input.declaration_hash.to_string(),
        },
        corpus: TrajCorpus {
            id: input.corpus_id.to_string(),
            path: input.corpus_path.to_string(),
            fingerprint: input.corpus_fingerprint.to_string(),
            tokenizer_id: input.tokenizer_id.to_string(),
            vocab_size: stream.vocab_size,
            n_chapters: expected,
            train_chapters: input.train_chapters,
            holdout_chapters: input.holdout_chapters,
            train_tokens,
            holdout_tokens: holdout_targets,
            stream_sha256: stream.sha256.clone(),
        },
        frozen: FrozenRef {
            frozen_at_t0: true,
            read_only: true,
            used_in_loss: false,
            manifest_digest: String::new(),
        },
        acceptable,
        rungs,
        calibration,
        manifest: TrajManifest {
            order: input.order.clamp(1, TRAJ_MAX_ORDER),
            threshold: input.threshold.clamp(f64::MIN_POSITIVE, 1.0),
            cap: input.cap.max(1),
            include_observed: true,
            min_separation: input.min_separation,
            bootstrap_resamples: input.bootstrap_resamples,
            bootstrap_seed: TRAJ_BOOTSTRAP_SEED,
            stream_sha256: stream.sha256.clone(),
            train_chapters: input.train_chapters,
            holdout_chapters: input.holdout_chapters,
            recomputable: true,
        },
        digest: String::new(),
    };
    artifact.frozen.manifest_digest = types::manifest_digest(&artifact);
    artifact.digest = content_digest(&artifact);
    validate(&artifact).map_err(TrajError::Invalid)?;
    Ok(artifact)
}

fn check_probe_identity(
    input: &TrajInput<'_>,
    stream: &TokenStream,
    probe: &ProbeArtifact,
    train_tokens: u64,
    holdout_targets: u64,
) -> Result<(), TrajError> {
    let mut mismatches = Vec::new();
    let stream_hash = probe.corpus.stream_sha256.trim_start_matches("sha256:");
    if stream_hash != stream.sha256 {
        mismatches.push(format!(
            "stream_sha256: probe={stream_hash} vs 流={}",
            stream.sha256
        ));
    }
    for (name, want, got) in [
        ("model_id", input.model_id, probe.model.id.as_str()),
        (
            "weight_hash",
            input.weight_hash,
            probe.model.weight_hash.as_str(),
        ),
        ("corpus_id", input.corpus_id, probe.corpus.id.as_str()),
        ("corpus_path", input.corpus_path, probe.corpus.path.as_str()),
        (
            "corpus_fingerprint",
            input.corpus_fingerprint,
            probe.corpus.fingerprint.as_str(),
        ),
        (
            "tokenizer_id",
            input.tokenizer_id,
            probe.tokenizer.id.as_str(),
        ),
    ] {
        if want != got {
            mismatches.push(format!("{name}: 输入={want} vs probe={got}"));
        }
    }
    if input.train_chapters != probe.corpus.train_chapters {
        mismatches.push(format!(
            "train_chapters: 输入={} vs probe={}",
            input.train_chapters, probe.corpus.train_chapters
        ));
    }
    if input.holdout_chapters != probe.corpus.holdout_chapters {
        mismatches.push(format!(
            "holdout_chapters: 输入={} vs probe={}",
            input.holdout_chapters, probe.corpus.holdout_chapters
        ));
    }
    if train_tokens != probe.corpus.train_tokens {
        mismatches.push(format!(
            "train_tokens: 流={train_tokens} vs probe={}",
            probe.corpus.train_tokens
        ));
    }
    if holdout_targets != probe.eval.n_tokens {
        mismatches.push(format!(
            "holdout_targets: 流={holdout_targets} vs probe.eval.n_tokens={}",
            probe.eval.n_tokens
        ));
    }
    if stream.vocab_size != probe.model.vocab_size {
        mismatches.push(format!(
            "vocab_size: 流={} vs probe={}",
            stream.vocab_size, probe.model.vocab_size
        ));
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(TrajError::Identity(mismatches.join("；")))
    }
}
