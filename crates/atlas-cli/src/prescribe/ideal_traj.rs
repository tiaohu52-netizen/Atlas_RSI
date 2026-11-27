//! `atlas prescribe ideal-traj`：token 流（+ 可选 probe）→ `atlas.ideal_traj/1`。
//!
//! 零训练：只读流构造可接受集合，给 probe 时从 `holdout_hits` 填 R0/R2/R5。
//! 与 `ideal` 共用探测源，但构造的是路径侧集合值参照，不是模型侧上限。
//! 身份/切分/流哈希不一致直接失败，不生成错绑定的轨迹。

use std::path::{Path, PathBuf};

use atlas_prescribe::ideal_traj::{build, TrajInput, TRAJ_MAX_ORDER};
use atlas_prescribe::probe::ProbeArtifact;
use atlas_prescribe::read_token_stream;

use crate::{Args, Fault};

use super::{now_iso, read_json, write_json};

/// 语料/模型身份；probe 模式与手填模式都归一到这里。
struct Binding {
    model_id: String,
    weight_hash: String,
    declaration_hash: String,
    corpus_id: String,
    corpus_path: String,
    corpus_fingerprint: String,
    tokenizer_id: String,
    train_chapters: usize,
    holdout_chapters: usize,
}

pub(super) fn cmd_ideal_traj(argv: &[String]) -> Result<(), Fault> {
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
    let stream_path = args
        .flag("stream")
        .map(PathBuf::from)
        .or_else(|| probe.as_ref().map(|p| PathBuf::from(&p.corpus.stream)))
        .ok_or_else(|| Fault::Usage("必须给 --stream <bin>（或由 --probe 提供）".to_string()))?;
    let stream = read_token_stream(&stream_path)
        .map_err(|e| Fault::Runtime(format!("读流 {} 失败：{e}", stream_path.display())))?;

    let order: usize = args.number("order", "1..=4 的正整数")?;
    if order == 0 || order > TRAJ_MAX_ORDER {
        return Err(Fault::Usage(format!("--order 必须在 1..={TRAJ_MAX_ORDER}")));
    }
    let threshold: f64 = args.number("threshold", "(0,1] 的浮点")?;
    if !(threshold > 0.0 && threshold <= 1.0) {
        return Err(Fault::Usage("--threshold 必须在 (0,1]".to_string()));
    }
    let cap: usize = args.number("cap", "正整数")?;
    if cap == 0 {
        return Err(Fault::Usage("--cap 必须 > 0".to_string()));
    }
    let min_separation: f64 = args.number("min-separation", "非负浮点")?;
    if min_separation < 0.0 || !min_separation.is_finite() {
        return Err(Fault::Usage(
            "--min-separation 必须是非负有限浮点".to_string(),
        ));
    }
    let resamples: usize = args.number("bootstrap-resamples", "正整数")?;
    if resamples == 0 {
        return Err(Fault::Usage("--bootstrap-resamples 必须 > 0".to_string()));
    }

    let binding = match &probe {
        Some(p) => {
            let want = p.corpus.stream_sha256.trim_start_matches("sha256:");
            if stream.sha256 != want {
                return Err(Fault::Runtime(format!(
                    "流哈希 {} != probe 声明 {}",
                    stream.sha256, want
                )));
            }
            Binding {
                model_id: p.model.id.clone(),
                weight_hash: p.model.weight_hash.clone(),
                declaration_hash: p.model.declaration_hash.clone(),
                corpus_id: p.corpus.id.clone(),
                corpus_path: p.corpus.path.clone(),
                corpus_fingerprint: p.corpus.fingerprint.clone(),
                tokenizer_id: p.tokenizer.id.clone(),
                train_chapters: p.corpus.train_chapters,
                holdout_chapters: p.corpus.holdout_chapters,
            }
        }
        None => Binding {
            model_id: required(&args, "model-id")?,
            weight_hash: required(&args, "weight-hash")?,
            declaration_hash: required(&args, "declaration-hash")?,
            corpus_id: required(&args, "corpus-id")?,
            corpus_path: required(&args, "corpus-path")?,
            corpus_fingerprint: required(&args, "corpus-fingerprint")?,
            tokenizer_id: required(&args, "tokenizer-id")?,
            train_chapters: parse_required(&args, "train-chapters", "正整数")?,
            holdout_chapters: parse_required(&args, "holdout-chapters", "正整数")?,
        },
    };

    let input = TrajInput {
        model_id: &binding.model_id,
        weight_hash: &binding.weight_hash,
        declaration_hash: &binding.declaration_hash,
        corpus_id: &binding.corpus_id,
        corpus_path: &binding.corpus_path,
        corpus_fingerprint: &binding.corpus_fingerprint,
        tokenizer_id: &binding.tokenizer_id,
        train_chapters: binding.train_chapters,
        holdout_chapters: binding.holdout_chapters,
        order,
        threshold,
        cap,
        min_separation,
        bootstrap_resamples: resamples,
        created_at: now_iso(),
        probe: probe.as_ref(),
    };
    let artifact = build(&input, &stream).map_err(|e| Fault::Runtime(e.to_string()))?;
    let out = args
        .flag("out")
        .ok_or_else(|| Fault::Usage("ideal-traj 缺 --out".to_string()))?;
    write_json(Path::new(out), &artifact)?;
    let rung_line = artifact
        .rungs
        .iter()
        .map(|rung| format!("{}:{}", rung.rung, rung.status))
        .collect::<Vec<_>>()
        .join(" ");
    eprintln!(
        "理想轨迹 {out}: C n={} mean={:.2} 支持={:.3} OOV={:.3} | {rung_line}",
        artifact.acceptable.n_positions,
        artifact.acceptable.mean_set_size,
        artifact.acceptable.context_support_rate,
        artifact.acceptable.oov_target_rate
    );
    Ok(())
}

fn required(args: &Args, name: &str) -> Result<String, Fault> {
    args.required(name, "语料/模型身份")
        .map(|value| value.to_string())
}

fn parse_required<T>(args: &Args, name: &str, what: &str) -> Result<T, Fault>
where
    T: std::str::FromStr,
{
    args.number(name, what)
}
