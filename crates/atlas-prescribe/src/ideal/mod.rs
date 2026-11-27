//! `atlas.ideal/1` —— 零训练理想模型的构造与消费入口。
//!
//! 模块划分：
//! - [`types`]：产物契约与 digest；
//! - `score`：逐留出位置的目标 NLL / 排名 / 熵 / 上下文命中；
//! - `absolute`：n-gram 绝对上限的聚合；
//! - `reachability`：OOV、覆盖与频次/段落/熵分层；
//! - `class`：线性化类内上限与归一化分母；
//! - `validate`：自检与 probe/profile 绑定校验。
//!
//! 构造完全零训练：只读 token 流与 `atlas.probe/1` 的 t=0 测量，不加载权重、
//! 不产生梯度、不写回任何模型状态。Python 侧只负责分词，本模块是 Rust。

mod absolute;
mod class;
mod reachability;
mod score;
pub mod types;
pub(crate) mod validate;

#[cfg(test)]
mod tests;

pub use types::{
    content_digest, manifest_digest, AbsoluteCeiling, ClassCeiling, ConstructionRecord, Deviance,
    FrozenRef, IdealArtifact, IdealBase, IdealCorpus, IdealManifest, IdealMeta, ReachabilityReport,
    Stratum, UnreachablePosition, IDEAL_MAX_ORDER, LISTED_UNREACHABLE_CAP, SCHEMA_IDEAL,
};
pub use validate::{validate, validate_binding};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::ngram::build_model;
use crate::probe::ProbeArtifact;
use crate::profile::CorpusProfile;
use crate::stream::TokenStream;
use crate::BACKOFF_DISCOUNT;

/// bootstrap 的固定 seed，保证同输入可复算。
pub const IDEAL_BOOTSTRAP_SEED: u64 = 0x4944_4541;

/// 构造输入。
#[derive(Debug, Clone)]
pub struct IdealInput<'a> {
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
    /// 留出段 tokens / chars；缺失时 bpc 为 null。
    pub tokens_per_char: Option<f64>,
    /// n-gram 阶数。
    pub order: usize,
    /// bootstrap 重采样次数。
    pub bootstrap_resamples: usize,
    /// 创建时间。
    pub created_at: String,
    /// 可选的 t=0 测量；提供时构造类内上限并做身份校验。
    pub probe: Option<&'a ProbeArtifact>,
}

/// `atlas.ideal_request/1` 的 schema 标识。
pub const SCHEMA_IDEAL_REQUEST: &str = "atlas.ideal_request/1";

/// 构造理想模型的调用方参数（`atlas.ideal_request/1`）。
///
/// 身份来源二选一，与 CLI 同口径：
/// - `probe`：模型 / 语料 / 切分身份从探针取，并构造线性化类内上限；
/// - `profile`：身份从语料画像取，另需 `weight_hash` / `declaration_hash`。
///
/// 两者都不给或都给都是误用，[`IdealRequest::resolve`] 拒绝。把这份参数变成注册
/// operation 的入参后，组合链里也能构造理想模型，而不是只有 CLI 子命令能跑。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct IdealRequest {
    /// t=0 探针；与 `profile` 二选一。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<ProbeArtifact>,
    /// 语料画像；与 `probe` 二选一。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<CorpusProfile>,
    /// t=0 权重指纹；`profile` 模式必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_hash: Option<String>,
    /// 声明产物哈希；`profile` 模式必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declaration_hash: Option<String>,
    /// n-gram 阶数；必须 > 0。
    pub order: usize,
    /// bootstrap 重采样次数；必须 > 0。
    pub bootstrap_resamples: usize,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
}

/// 从请求里解出的模型 / 语料身份（`IdealInput` 的扁平形态）。
#[derive(Debug)]
pub struct IdealIdentity {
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
    /// 留出段 tokens / chars。
    pub tokens_per_char: Option<f64>,
}

impl IdealRequest {
    /// An already-frozen trajectory reference can supply the same base, corpus and tokenizer
    /// identity for an empirical-only model reference. No probe readings are synthesized.
    pub fn identity_from_trajectory(&self, artifact: &crate::ideal_traj::IdealTrajectoryArtifact,
        stream: &crate::stream::TokenStreamArtifact) -> Result<IdealIdentity, String> {
        if self.probe.is_some() || self.profile.is_some() || self.weight_hash.is_some() || self.declaration_hash.is_some() {
            return Err("the frozen trajectory and inline checkpoint identities are mutually exclusive".into());
        }
        if self.order == 0 || self.order > types::IDEAL_MAX_ORDER || self.bootstrap_resamples == 0 {
            return Err("invalid ideal-model n-gram order or bootstrap budget".into());
        }
        crate::ideal_traj::validate(artifact)?;
        stream.verify_bytes()?;
        let corpus = &artifact.corpus;
        if artifact.digest.is_empty() || artifact.frozen.manifest_digest.is_empty()
            || corpus.stream_sha256 != stream.sha256 || corpus.vocab_size != stream.vocab_size
            || corpus.n_chapters != stream.chapters.len() {
            return Err("frozen trajectory reference does not identify this token stream".into());
        }
        Ok(IdealIdentity {
            model_id: artifact.base.model_id.clone(), weight_hash: artifact.base.weight_hash.clone(),
            declaration_hash: artifact.base.declaration_hash.clone(), corpus_id: corpus.id.clone(),
            corpus_path: corpus.path.clone(), corpus_fingerprint: corpus.fingerprint.clone(),
            tokenizer_id: corpus.tokenizer_id.clone(), train_chapters: corpus.train_chapters,
            holdout_chapters: corpus.holdout_chapters, tokens_per_char: None,
        })
    }

    /// 解出身份；`probe` / `profile` 二选一，参数必须完整。
    pub fn resolve(&self) -> Result<(IdealIdentity, Option<&ProbeArtifact>), String> {
        if self.probe.is_some() == self.profile.is_some() {
            return Err("ideal 的 t=0 身份来源必须二选一：给 `probe` 或给 `profile` + 权重/声明哈希，不能都给或都不给".to_string());
        }
        if self.order == 0 {
            return Err("n-gram 阶数必须 > 0".to_string());
        }
        if self.bootstrap_resamples == 0 {
            return Err("bootstrap 重采样次数必须 > 0".to_string());
        }
        if let Some(probe) = &self.probe {
            return Ok((
                IdealIdentity {
                    model_id: probe.model.id.clone(),
                    weight_hash: probe.model.weight_hash.clone(),
                    declaration_hash: probe.model.declaration_hash.clone(),
                    corpus_id: probe.corpus.id.clone(),
                    corpus_path: probe.corpus.path.clone(),
                    corpus_fingerprint: probe.corpus.fingerprint.clone(),
                    tokenizer_id: probe.tokenizer.id.clone(),
                    train_chapters: probe.corpus.train_chapters,
                    holdout_chapters: probe.corpus.holdout_chapters,
                    tokens_per_char: Some(probe.corpus.tokens_per_char),
                },
                Some(probe),
            ));
        }
        let profile = self.profile.as_ref().expect("二选一已保证");
        let weight_hash = self
            .weight_hash
            .clone()
            .filter(|value| !value.is_empty())
            .ok_or_else(|| "profile 模式必须给出非空 `weight_hash`".to_string())?;
        let declaration_hash = self
            .declaration_hash
            .clone()
            .filter(|value| !value.is_empty())
            .ok_or_else(|| "profile 模式必须给出非空 `declaration_hash`".to_string())?;
        Ok((
            IdealIdentity {
                model_id: profile.model_id.clone(),
                weight_hash,
                declaration_hash,
                corpus_id: profile.corpus_id.clone(),
                corpus_path: profile.source.path.clone(),
                corpus_fingerprint: profile.source.fingerprint.clone(),
                tokenizer_id: profile.tokenizer.id.clone(),
                train_chapters: profile.split.train_chapters,
                holdout_chapters: profile.split.holdout_chapters,
                tokens_per_char: Some(profile.split.tokens_per_char),
            },
            None,
        ))
    }
}

/// 构造失败原因。
#[derive(Debug, thiserror::Error)]
pub enum IdealError {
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
    /// 流里没有可用 token。
    #[error("流内没有可用 token：理想上限无定义")]
    EmptyStream,
    /// 理想参照与 probe 不是同一格。
    #[error("理想参照与 probe 身份不一致：{0}")]
    Identity(String),
    /// 内部数字不合法。
    #[error("理想模型构造失败：{0}")]
    Invalid(String),
}

/// 构造 `atlas.ideal/1`。
pub fn build(input: &IdealInput<'_>, stream: &TokenStream) -> Result<IdealArtifact, IdealError> {
    let expected = input.train_chapters + input.holdout_chapters;
    if expected > stream.chapters.len() {
        return Err(IdealError::SplitOutOfRange {
            train: input.train_chapters,
            holdout: input.holdout_chapters,
            total: stream.chapters.len(),
        });
    }
    let train = &stream.chapters[..input.train_chapters];
    let holdout = &stream.chapters[input.train_chapters..expected];
    let train_tokens: u64 = train.iter().map(|c| c.len() as u64).sum();
    let holdout_tokens: u64 = holdout.iter().map(|c| c.len() as u64).sum();
    if train_tokens == 0 {
        return Err(IdealError::EmptyStream);
    }

    if let Some(probe) = input.probe {
        check_probe_identity(input, stream, probe, train_tokens, holdout_tokens)?;
    }

    let order = input.order.clamp(1, IDEAL_MAX_ORDER);
    let tokens_per_char = input
        .tokens_per_char
        .or_else(|| input.probe.map(|p| p.corpus.tokens_per_char));
    let model = build_model(train, order);
    let scores = score::score_holdout(&model, holdout, stream.vocab_size);
    let absolute = absolute::build(
        &scores,
        input.holdout_chapters,
        tokens_per_char,
        input.probe.map(|p| p.eval.baseline_nll),
        order,
        input.bootstrap_resamples,
        IDEAL_BOOTSTRAP_SEED,
    );
    let class = class::build(input.probe, tokens_per_char);
    let deviance = class::deviance(
        input.probe.map(|p| p.eval.baseline_nll),
        &absolute,
        &class,
        tokens_per_char,
    );
    let reachability = reachability::build(&scores, train, holdout);
    let constructions = constructions(&class);

    let mut artifact = IdealArtifact {
        schema: SCHEMA_IDEAL.to_string(),
        meta: IdealMeta {
            created_at: input.created_at.clone(),
            construction: "zero_training".to_string(),
            atlas_version: env!("CARGO_PKG_VERSION").to_string(),
        },
        base: IdealBase {
            model_id: input.model_id.to_string(),
            weight_hash: input.weight_hash.to_string(),
            declaration_hash: input.declaration_hash.to_string(),
        },
        corpus: IdealCorpus {
            id: input.corpus_id.to_string(),
            path: input.corpus_path.to_string(),
            fingerprint: input.corpus_fingerprint.to_string(),
            tokenizer_id: input.tokenizer_id.to_string(),
            vocab_size: stream.vocab_size,
            n_chapters: expected,
            train_chapters: input.train_chapters,
            holdout_chapters: input.holdout_chapters,
            train_tokens,
            holdout_tokens,
            stream_sha256: stream.sha256.clone(),
            tokens_per_char,
        },
        frozen: FrozenRef {
            frozen_at_t0: true,
            read_only: true,
            used_in_loss: false,
            manifest_digest: String::new(),
        },
        absolute,
        class,
        deviance,
        reachability,
        constructions,
        manifest: IdealManifest {
            order,
            smoothing: format!("stupid_backoff_d{BACKOFF_DISCOUNT}_add0.1"),
            discount: BACKOFF_DISCOUNT,
            add_smoothing: crate::ADD_SMOOTHING,
            bootstrap_resamples: input.bootstrap_resamples,
            bootstrap_seed: IDEAL_BOOTSTRAP_SEED,
            stream_sha256: stream.sha256.clone(),
            train_chapters: input.train_chapters,
            holdout_chapters: input.holdout_chapters,
            recomputable: true,
        },
        digest: String::new(),
    };
    artifact.frozen.manifest_digest = types::manifest_digest(&artifact);
    artifact.digest = content_digest(&artifact);
    validate(&artifact).map_err(IdealError::Invalid)?;
    Ok(artifact)
}

fn check_probe_identity(
    input: &IdealInput<'_>,
    stream: &TokenStream,
    probe: &ProbeArtifact,
    train_tokens: u64,
    holdout_tokens: u64,
) -> Result<(), IdealError> {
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
    if holdout_tokens != probe.corpus.holdout_tokens {
        mismatches.push(format!(
            "holdout_tokens: 流={holdout_tokens} vs probe={}",
            probe.corpus.holdout_tokens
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
        Err(IdealError::Identity(mismatches.join("；")))
    }
}

fn constructions(class: &ClassCeiling) -> Vec<ConstructionRecord> {
    vec![
        ConstructionRecord {
            id: "empirical_ngram".to_string(),
            status: "built".to_string(),
            zero_training: true,
            note: "开放生成：训练集最大后缀 n-gram 频率 + stupid backoff".to_string(),
        },
        ConstructionRecord {
            id: "operator_subspace_linearized".to_string(),
            status: if class.status == "available" {
                "built".to_string()
            } else {
                "missing".to_string()
            },
            zero_training: true,
            note: "参数级近似：t=0 梯度 / Gauss–Newton 曲率下的候选算子子空间".to_string(),
        },
        ConstructionRecord {
            id: "empirical_oracle".to_string(),
            status: "missing".to_string(),
            zero_training: true,
            note: "需要可枚举答案集；当前语料是开放生成，答案集未提供".to_string(),
        },
        ConstructionRecord {
            id: "forward_greedy".to_string(),
            status: "missing".to_string(),
            zero_training: true,
            note: "需要逐编辑测量；当前没有三值/表项编辑探针".to_string(),
        },
        ConstructionRecord {
            id: "topk_reweight".to_string(),
            status: "missing".to_string(),
            zero_training: true,
            note: "需要基座 top-k 分布；当前 tokenview 未保存逐位置 top-k 概率".to_string(),
        },
    ]
}
