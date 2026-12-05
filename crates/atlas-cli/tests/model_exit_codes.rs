//! `atlas model` 的帮助文案与真实退出码：以 PROTOCOL「0 成功 / 1 运行失败 / 2 用法错」为准。

mod common;

use common::{atlas, combined};

#[test]
fn help_states_protocol_exit_codes() {
    let output = atlas(&["model", "--help"]);
    assert!(output.status.success(), "{}", combined(&output));
    let text = String::from_utf8_lossy(&output.stdout).to_string();
    assert!(
        text.contains("0 成功 / 1 运行失败 / 2 用法错"),
        "帮助里的退出码语义必须与 PROTOCOL 一致：{text}"
    );
    assert!(
        !text.contains("Rust validator"),
        "`atlas model` 的退出码不是 validator 判定：{text}"
    );
}

#[test]
fn usage_errors_exit_two() {
    for argv in [vec!["model"], vec!["model", "run_plan", "--json", "[]"]] {
        let out = atlas(&argv);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{} 应当是用法错：{}",
            argv.join(" "),
            combined(&out)
        );
    }
}

#[test]
fn help_is_not_a_usage_error() {
    let out = atlas(&["model", "--list", "--help"]);
    assert_eq!(out.status.code(), Some(0), "{}", combined(&out));
}
