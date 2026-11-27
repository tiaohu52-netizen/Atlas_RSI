//! 结构闸：源码文件必须 ≤800 行，且整个 workspace 只有一个二进制入口。
//!
//! 为什么用测试而不是脚本：巨石文件会随每次「先塞进去再说」悄悄长回来；
//! 只有门禁能阻止回归。这里不依赖 cargo，直接读文件系统，因此对布局变化敏感——
//! 这正是目的：新增一个 `main.rs` 或某个文件越过 800 行都会在这里失败。
//!
//! 上限是工程约束（ATLAS §5「禁止巨石文件；单一入口」），不是行为契约。

use std::fs;
use std::path::{Path, PathBuf};

/// 单文件行数上限。
const MAX_LINES: usize = 800;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("CARGO_MANIFEST_DIR 应在 <root>/crates/atlas-cli")
        .to_path_buf()
}

fn collect_rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().and_then(|name| name.to_str()) == Some("target") {
                continue;
            }
            collect_rust_files(&path, out);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn rust_files() -> Vec<PathBuf> {
    let mut files = Vec::new();
    collect_rust_files(&workspace_root().join("crates"), &mut files);
    files.sort();
    assert!(!files.is_empty(), "没有找到任何 Rust 源文件");
    files
}

#[test]
fn every_source_file_stays_within_800_lines() {
    let mut offenders = Vec::new();
    for file in rust_files() {
        let text = fs::read_to_string(&file).expect("读取源文件");
        let lines = text.lines().count();
        if lines > MAX_LINES {
            offenders.push(format!("{}: {lines} 行", file.display()));
        }
    }
    assert!(
        offenders.is_empty(),
        "以下文件超过 {MAX_LINES} 行，必须按职责拆分（禁止巨石文件）：\n{}",
        offenders.join("\n")
    );
}

#[test]
fn only_atlas_cli_owns_a_binary_entry() {
    let mains: Vec<PathBuf> = rust_files()
        .into_iter()
        .filter(|path| path.file_name().and_then(|name| name.to_str()) == Some("main.rs"))
        .collect();
    assert_eq!(
        mains.len(),
        1,
        "整个 workspace 只允许一个二进制入口（atlas-cli），实际找到：{mains:?}"
    );
    assert!(
        mains[0].ends_with("crates/atlas-cli/src/main.rs"),
        "唯一的 main.rs 必须在 atlas-cli，实际是 {}",
        mains[0].display()
    );
}
