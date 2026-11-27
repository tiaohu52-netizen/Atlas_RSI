//! `atlas tokens` —— 读 little-endian u32 token 流，输出覆盖 JSON。
//!
//! 原 `atlas-tokens` 二进制已折叠进 `atlas`（单一入口）；能力不变：
//!
//! ```text
//! atlas tokens --vocab-size 50257 --top 10 \
//!     --train work/exp/streams/train_00.bin ... \
//!     --holdout work/exp/streams/holdout_00.bin ... \
//!     --out work/exp/coverage.json
//! ```
//!
//! 每个文件是一章的 token 流（文件边界处 bigram 断开，避免章间伪 pair）。
//! JSON 写到 stdout；给 `--out` 时同时落盘。

use std::path::PathBuf;

use atlas_tokens::{coverage, read_u32_le};

use crate::Fault;

const USAGE: &str = "用法: atlas tokens --vocab-size N [--top K] [--out FILE] \
--train FILE... --holdout FILE...";

struct TokenArgs {
    train: Vec<PathBuf>,
    holdout: Vec<PathBuf>,
    vocab_size: usize,
    top: usize,
    out: Option<PathBuf>,
}

fn parse(args: &[String]) -> Result<TokenArgs, Fault> {
    let mut train = Vec::new();
    let mut holdout = Vec::new();
    let mut vocab_size: Option<usize> = None;
    let mut top: usize = 10;
    let mut out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                return Err(Fault::Usage(USAGE.to_string()));
            }
            "--vocab-size" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| Fault::Usage("--vocab-size 缺参数".to_string()))?;
                vocab_size = Some(
                    v.parse()
                        .map_err(|_| Fault::Usage(format!("非法 --vocab-size {v}")))?,
                );
            }
            "--top" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| Fault::Usage("--top 缺参数".to_string()))?;
                top = v
                    .parse()
                    .map_err(|_| Fault::Usage(format!("非法 --top {v}")))?;
            }
            "--out" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| Fault::Usage("--out 缺参数".to_string()))?;
                out = Some(PathBuf::from(v));
            }
            "--train" | "--holdout" => {
                let is_train = args[i] == "--train";
                i += 1;
                let start = i;
                while i < args.len() && !args[i].starts_with("--") {
                    if is_train {
                        train.push(PathBuf::from(&args[i]));
                    } else {
                        holdout.push(PathBuf::from(&args[i]));
                    }
                    i += 1;
                }
                if i == start {
                    return Err(Fault::Usage(format!(
                        "{} 后至少需要一个文件",
                        args[start - 1]
                    )));
                }
                continue;
            }
            other => return Err(Fault::Usage(format!("未知参数 {other}\n{USAGE}"))),
        }
        i += 1;
    }
    let vocab_size = vocab_size.ok_or_else(|| Fault::Usage("必须给 --vocab-size".to_string()))?;
    if vocab_size == 0 {
        return Err(Fault::Usage("--vocab-size 必须 > 0".to_string()));
    }
    if train.is_empty() && holdout.is_empty() {
        return Err(Fault::Usage("--train / --holdout 至少给一边".to_string()));
    }
    Ok(TokenArgs {
        train,
        holdout,
        vocab_size,
        top,
        out,
    })
}

/// `atlas tokens` 的入口。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let args = parse(argv)?;
    let read_all = |paths: &[PathBuf]| -> Result<Vec<Vec<u32>>, Fault> {
        paths
            .iter()
            .map(|p| {
                read_u32_le(p).map_err(|e| Fault::Runtime(format!("读 {} 失败：{e}", p.display())))
            })
            .collect()
    };
    let train = read_all(&args.train)?;
    let holdout = read_all(&args.holdout)?;
    let report = coverage(&train, &holdout, args.vocab_size, args.top)
        .map_err(|e| Fault::Runtime(e.to_string()))?;
    let text = serde_json::to_string_pretty(&report)
        .map_err(|e| Fault::Runtime(format!("序列化 JSON 失败：{e}")))?;
    if let Some(path) = &args.out {
        std::fs::write(path, text.as_bytes())
            .map_err(|e| Fault::Runtime(format!("写 {} 失败：{e}", path.display())))?;
    }
    println!("{text}");
    Ok(())
}
