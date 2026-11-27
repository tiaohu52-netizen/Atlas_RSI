//! `atlas prescribe ideal`：t=0 测量 + token 流 → `atlas.ideal/1`。
//!
//! 两种输入模式，二选一：
//! - `--probe`：从探针取模型/语料/切分身份，并构造线性化类内上限；
//! - `--profile`：从画像取语料/切分身份，额外要求 `--weight-hash` 与
//!   `--declaration-hash`；没有 probe 时类内上限显式 `coverage_gap`。
//!
//! 两种模式都只做零训练构造：n-gram 绝对上限；流哈希与切分计数必须与输入
//! 一致，不一致直接失败，不生成带错绑定的参照。

use std::path::{Path, PathBuf};

use atlas_prescribe::ideal::{build, IdealInput};
use atlas_prescribe::probe::ProbeArtifact;
use atlas_prescribe::profile::CorpusProfile;
use atlas_prescribe::read_token_stream;

use crate::{Args, Fault};

use super::{now_iso, read_json, write_json};

pub(super) fn cmd_ideal(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let probe: Option<ProbeArtifact> = match args.flag("probe") {
        Some(path) => {
            let probe: ProbeArtifact = read_json(Path::new(path))?;
            probe
                .validate()
                .map_err(|e| Fault::Runtime(format!("探针不合格：{e}")))?;
            Some(probe)
        }
        None => None,
    };
    let profile: Option<CorpusProfile> = match args.flag("profile") {
        Some(path) => Some(read_json(Path::new(path))?),
        None => None,
    };
    if probe.is_some() == profile.is_some() {
        return Err(Fault::Usage(
            "ideal 需要 --probe 与 --profile 二选一".to_string(),
        ));
    }
    let stream_path = args
        .flag("stream")
        .map(PathBuf::from)
        .or_else(|| probe.as_ref().map(|p| PathBuf::from(&p.corpus.stream)))
        .ok_or_else(|| Fault::Usage("profile 模式必须显式给 --stream <bin>".to_string()))?;
    let stream = read_token_stream(&stream_path)
        .map_err(|e| Fault::Runtime(format!("读流 {} 失败：{e}", stream_path.display())))?;

    let model_id;
    let weight_hash;
    let declaration_hash;
    let corpus_id;
    let corpus_path;
    let corpus_fingerprint;
    let tokenizer_id;
    let train_chapters;
    let holdout_chapters;
    let tokens_per_char;
    match &probe {
        Some(p) => {
            let want = p.corpus.stream_sha256.trim_start_matches("sha256:");
            if stream.sha256 != want {
                return Err(Fault::Runtime(format!(
                    "流哈希 {} != probe 声明 {}",
                    stream.sha256, want
                )));
            }
            model_id = p.model.id.clone();
            weight_hash = p.model.weight_hash.clone();
            declaration_hash = p.model.declaration_hash.clone();
            corpus_id = p.corpus.id.clone();
            corpus_path = p.corpus.path.clone();
            corpus_fingerprint = p.corpus.fingerprint.clone();
            tokenizer_id = p.tokenizer.id.clone();
            train_chapters = p.corpus.train_chapters;
            holdout_chapters = p.corpus.holdout_chapters;
            tokens_per_char = Some(p.corpus.tokens_per_char);
        }
        None => {
            let p = profile.as_ref().expect("profile 模式已由二选一保证");
            weight_hash = args
                .flag("weight-hash")
                .ok_or_else(|| Fault::Usage("profile 模式缺 --weight-hash".to_string()))?
                .to_string();
            declaration_hash = args
                .flag("declaration-hash")
                .ok_or_else(|| Fault::Usage("profile 模式缺 --declaration-hash".to_string()))?
                .to_string();
            model_id = p.model_id.clone();
            corpus_id = p.corpus_id.clone();
            corpus_path = p.source.path.clone();
            corpus_fingerprint = p.source.fingerprint.clone();
            tokenizer_id = p.tokenizer.id.clone();
            train_chapters = p.split.train_chapters;
            holdout_chapters = p.split.holdout_chapters;
            tokens_per_char = Some(p.split.tokens_per_char);
        }
    }

    let order: usize = args.number("ngram-order", "正整数")?;
    if order == 0 {
        return Err(Fault::Usage("--ngram-order 必须 > 0".to_string()));
    }
    let resamples: usize = args.number("bootstrap-resamples", "正整数")?;
    if resamples == 0 {
        return Err(Fault::Usage("--bootstrap-resamples 必须 > 0".to_string()));
    }
    let input = IdealInput {
        model_id: &model_id,
        weight_hash: &weight_hash,
        declaration_hash: &declaration_hash,
        corpus_id: &corpus_id,
        corpus_path: &corpus_path,
        corpus_fingerprint: &corpus_fingerprint,
        tokenizer_id: &tokenizer_id,
        train_chapters,
        holdout_chapters,
        tokens_per_char,
        order,
        bootstrap_resamples: resamples,
        created_at: now_iso(),
        probe: probe.as_ref(),
    };
    let artifact = build(&input, &stream).map_err(|e| Fault::Runtime(e.to_string()))?;
    let out = args
        .flag("out")
        .ok_or_else(|| Fault::Usage("ideal 缺 --out".to_string()))?;
    write_json(Path::new(out), &artifact)?;
    eprintln!(
        "理想模型 {out}: absolute nll={:.4} nats/token bpc={} status={} reach={:.4} oov={:.4} class={} normalizer={}",
        artifact.absolute.nll_per_token,
        artifact
            .absolute
            .bpc
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "null".to_string()),
        artifact.absolute.status,
        artifact.reachability.target_seen_rate,
        artifact.reachability.unreachable_rate,
        artifact.class.status,
        artifact.deviance.normalizer
    );
    Ok(())
}
