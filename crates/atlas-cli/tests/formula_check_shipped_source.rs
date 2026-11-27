//! 分发库自己的文件必须能被 `atlas formula check` 检查；改了体的覆盖仍然拒绝。
//!
//! 为什么单独钉这条：`atlas formula check` 的语义是「把这份用户源叠在随二进制分发的库上编译」，
//! 于是直接检查 `crates/atlas-formula/formulas/*.atlas` 会把同一份源加两次，报
//! 「公式 `entropy` 重复定义」——「改公式不改 Rust」这条路线里，最该能被直接检查的恰恰是
//! 分发库自己的文件（我在 2026-11-03 加新公式时两次撞到它，只能把新增的三条抄到临时文件里检查）。
//! 现在按**内容**去重：逐字节相同的那份额外源就是分发文件本身，不是第二个定义；
//! 而改了体的覆盖与重名一样被拒（去重只看内容，不看名字，所以替换的空间仍然存在闸）。

mod common;

use std::fs;

use common::{atlas, combined, temp_dir, workspace_root};
use std::path::{Path, PathBuf};

fn shipped_formula_sources() -> Vec<PathBuf> {
    let dir = workspace_root().join("crates").join("atlas-formula").join("formulas");
    let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|err| panic!("读 {} 失败：{err}", dir.display()))
        .filter_map(|entry| entry.ok().map(|item| item.path()))
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("atlas"))
        .collect();
    paths.sort();
    paths
}

fn check(path: &Path) -> (bool, String) {
    let out = atlas(&["formula", "check", path.to_str().expect("utf-8 path")]);
    (out.status.success(), combined(&out))
}

#[test]
fn every_shipped_formula_source_checks_clean() {
    let sources = shipped_formula_sources();
    assert!(
        !sources.is_empty(),
        "一份 `.atlas` 分发源都没扫到 ⇒ 这条检查在空转"
    );
    for path in &sources {
        let (ok, text) = check(path);
        assert!(ok, "分发源 {} 通不过自己的检查：{text}", path.display());
    }
}

#[test]
fn a_user_source_redefining_a_shipped_formula_is_still_refused() {
    // 同名但**体不同**：不是去重对象，必须按重定义拒掉（不静默替换分发定义）。
    let dir = temp_dir("shadow-rms");
    let path = dir.join("shadow.atlas");
    fs::write(&path, "formula rms<u>(x: u[pos, feat]) -> u = mean(x)\n").unwrap();
    let (ok, text) = check(&path);
    assert!(!ok, "改了体的覆盖不该通过：{text}");
    assert!(
        text.contains("重复定义"),
        "拒绝要说清是重定义，而不是含糊失败：{text}"
    );
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_new_formula_still_compiles_against_the_shipped_library() {
    // 去重不能把正常的新公式路径带歪：引用分发原语的额外源照旧通过。
    let dir = temp_dir("new-formula");
    let path = dir.join("extra.atlas");
    fs::write(
        &path,
        "formula masked_mean_squared<u>(x: u[], keep: flag[]) -> u =\n  mean((x .* keep) .* (x .* keep))\n",
    )
    .unwrap();
    let (ok, text) = check(&path);
    assert!(ok, "新公式引用分发原语本应通过：{text}");
    fs::remove_dir_all(&dir).ok();
}
