//! `atlas prescribe profile`：token 流 → `atlas.corpus_profile/1`。

use std::path::{Path, PathBuf};

use atlas_prescribe::probe::ProbeArtifact;
use atlas_prescribe::profile::{build_profile, ProfileInput, SCHEMA_CORPUS_PROFILE};
use atlas_prescribe::read_token_stream;

use crate::{Args, Fault};

use super::{read_json, write_json};

pub(super) fn cmd_profile(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let probe_file = PathBuf::from(
        args.flag("probe")
            .ok_or_else(|| Fault::Usage("profile 缺 --probe".to_string()))?,
    );
    let probe: ProbeArtifact = read_json(&probe_file)?;
    probe
        .validate()
        .map_err(|e| Fault::Runtime(format!("探针不合格：{e}")))?;
    let stream_path = args
        .flag("stream")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&probe.corpus.stream));
    let stream = read_token_stream(&stream_path)
        .map_err(|e| Fault::Runtime(format!("读流 {} 失败：{e}", stream_path.display())))?;
    let want = probe.corpus.stream_sha256.trim_start_matches("sha256:");
    if stream.sha256 != want {
        return Err(Fault::Runtime(format!(
            "流哈希 {} != probe 声明 {}",
            stream.sha256, want
        )));
    }
    let order: usize = args.number("ngram-order", "正整数")?;
    if order == 0 {
        return Err(Fault::Usage("--ngram-order 必须 > 0".to_string()));
    }
    let bootstrap: usize = args.number("bootstrap-resamples", "正整数")?;
    if bootstrap == 0 {
        return Err(Fault::Usage("--bootstrap-resamples 必须 > 0".to_string()));
    }
    let chapters_total: usize = args
        .flag("chapters-total")
        .map(|v| {
            v.parse()
                .map_err(|_| Fault::Usage("--chapters-total 必须是整数".to_string()))
        })
        .transpose()?
        .unwrap_or(probe.corpus.n_chapters_total);
    let input = ProfileInput {
        corpus_id: &probe.corpus.id,
        model_id: &probe.model.id,
        tokenizer_id: &probe.tokenizer.id,
        source_path: &probe.corpus.path,
        source_fingerprint: &probe.corpus.fingerprint,
        n_chapters_total: chapters_total,
        train_chapters: probe.corpus.train_chapters,
        holdout_chapters: probe.corpus.holdout_chapters,
        train_chars: probe.corpus.train_chars,
        holdout_chars: probe.corpus.holdout_chars,
        ngram_order: order,
        bootstrap_resamples: bootstrap,
    };
    let profile =
        build_profile(&stream, &input).map_err(|e| Fault::Runtime(format!("画像失败：{e}")))?;
    if profile.schema != SCHEMA_CORPUS_PROFILE {
        return Err(Fault::Runtime("画像 schema 异常".to_string()));
    }
    let out = args
        .flag("out")
        .ok_or_else(|| Fault::Usage("profile 缺 --out".to_string()))?;
    write_json(Path::new(out), &profile)?;
    eprintln!(
        "画像写入 {out}：{} tokens（train {} / holdout {}），bpc={:.4}",
        profile.split.train_tokens + profile.split.holdout_tokens,
        profile.split.train_tokens,
        profile.split.holdout_tokens,
        profile.ngram.ceiling.bpc
    );
    Ok(())
}
