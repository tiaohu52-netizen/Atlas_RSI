//! 命令组独立帮助与人面入口的判据（G5 / G6）。
//!
//! 为什么单独一个 test binary：`cli_help.rs` 覆盖的是「所有已登记组都能回答
//! 帮助」，这里覆盖的是「回答的是本组参数，不是顶层帮助的复制」——前者绿了
//! 也挡不住静默退化。

mod common;

use common::{atlas, combined};

/// 读路由登记表：判据对着登记表跑，不手抄名单。
fn groups() -> Vec<String> {
    let routes: serde_json::Value =
        serde_json::from_str(include_str!("../data/command_routes.json"))
            .expect("command_routes.json 必须是合法 JSON");
    routes["routes"]
        .as_object()
        .expect("登记表要有 routes")
        .keys()
        .cloned()
        .collect()
}

fn help_of(group: &str) -> String {
    let output = atlas(&[group, "--help"]);
    assert!(
        output.status.success(),
        "atlas {group} --help 退出非 0：{}",
        combined(&output)
    );
    String::from_utf8_lossy(&output.stdout).to_string()
}

/// G5：任何已登记命令组的 `--help` 都不得等于顶层帮助。
#[test]
fn no_group_help_is_the_root_help_copied() {
    let root = String::from_utf8_lossy(&atlas(&["--help"]).stdout).to_string();
    for group in groups() {
        let help = help_of(&group);
        assert!(
            help != root,
            "atlas {group} --help 退化成顶层帮助（用户拿不到本组参数）"
        );
    }
}

/// 退化的 8 个组必须给出自己的用法行；compute 的用法由 compute.rs 自带。
#[test]
fn degraded_groups_print_their_own_usage() {
    for group in [
        "check", "consume", "discipline", "ir", "protocol", "schema", "store", "tool",
    ] {
        let help = help_of(group);
        assert!(
            help.contains(&format!("用法：atlas {group}")),
            "atlas {group} --help 缺 `用法：atlas {group}`\n{help}"
        );
    }
    let compute = help_of("compute");
    assert!(compute.contains("用法："), "{compute}");
    assert!(compute.contains("atlas compute check"), "{compute}");
}

/// 帮助里点名的子命令必须与分派器自己报出的清单一致：
/// `atlas store` / `atlas ir` 的用法错文本就是分派器的子命令表。
#[test]
fn group_help_matches_the_dispatcher_roster() {
    let store = combined(&atlas(&["store"]));
    assert!(store.contains("（put / ls / show）"), "分派器的 store 子命令表变了：{store}");
    let help = help_of("store");
    for sub in ["put", "ls", "show"] {
        assert!(help.contains(sub), "atlas store --help 漏了子命令 {sub}\n{help}");
    }
    let ir = combined(&atlas(&["ir"]));
    assert!(ir.contains("derive|check|guard"), "分派器的 ir 子命令表变了：{ir}");
    let help = help_of("ir");
    for sub in ["derive", "check", "guard"] {
        assert!(help.contains(sub), "atlas ir --help 漏了子命令 {sub}\n{help}");
    }
}

/// G6：`atlas doctor` 必须能跑，且与 `atlas capability doctor` 是同一次自检。
#[test]
fn doctor_is_a_real_command_with_one_implementation() {
    let doctor = atlas(&["doctor", "--json"]);
    assert!(
        doctor.status.success(),
        "atlas doctor --json 退出非 0：{}",
        combined(&doctor)
    );
    let value: serde_json::Value =
        serde_json::from_slice(&doctor.stdout).expect("atlas doctor --json 要输出 JSON");
    let checks = value["checks"].as_array().expect("doctor 输出要有 checks 数组");
    assert!(checks.len() >= 7, "doctor 只有 {} 项检查", checks.len());
    assert_eq!(value["ok"], serde_json::json!(true), "doctor 未通过");

    let capability = atlas(&["capability", "doctor", "--json"]);
    assert!(capability.status.success(), "{}", combined(&capability));
    assert_eq!(
        String::from_utf8_lossy(&doctor.stdout),
        String::from_utf8_lossy(&capability.stdout),
        "atlas doctor 与 atlas capability doctor 输出不一致（成了两份实现）"
    );

    // 人照着 guide 敲命令时拿到的必须是真用法。
    let help = help_of("doctor");
    assert!(help.contains("atlas capability doctor"), "{help}");
}
