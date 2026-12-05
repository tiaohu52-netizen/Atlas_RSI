//! 顶层和已登记的命令组接受 `--help`、`-h` 和 `help`。

mod common;

use common::{atlas, combined};

/// 三种写法都必须等价；都不需要值。
const FLAGS: [&str; 3] = ["--help", "-h", "help"];

/// 读路由登记表，另加入顶层命令。
fn paths() -> Vec<String> {
    let routes: serde_json::Value =
        serde_json::from_str(include_str!("../data/command_routes.json"))
            .expect("command_routes.json 必须是合法 JSON");
    let mut out = vec![String::new()];
    if let Some(map) = routes["routes"].as_object() {
        out.extend(map.keys().cloned());
    }
    out
}

/// 跑一条路径 + 一个帮助写法；返回 stdout。断言「退出 0、有用法文本、没被当成缺值参数」。
fn run_help(argv: &str, flag: &str) -> String {
    let mut command: Vec<&str> = argv.split_whitespace().collect();
    command.push(flag);
    let label = format!("atlas {}", command.join(" "));
    let output = atlas(&command);
    assert!(output.status.success(), "{label}：{}", combined(&output));
    let text = String::from_utf8_lossy(&output.stdout).to_string();
    assert!(text.contains("用法"), "{label}：没有打印用法\n{text}");
    assert!(!text.contains("后面缺值"), "{label}：把帮助当成了需要值的参数");
    text
}

#[test]
fn every_command_path_answers_help() {
    for argv in &paths() {
        for flag in FLAGS {
            run_help(argv.as_str(), flag);
        }
    }
}

#[test]
fn help_is_a_switch_in_a_longer_command_line() {
    // 帮助写在位置参数和真参数之后也一样生效，不要求它出现在第一个。
    assert!(run_help("compute compare", "--help").contains("atlas compute compare"));
    let tail = run_help("check", "--help");
    assert!(tail.contains("atlas check"), "缺少 check 的用法");
}

/// 顶层帮助里的命令组枚举行：一行一个组名，行内只有组名本身。
///
/// 枚举由 `command_routes.json` 派生，所以这里断言的是「派生没断」，
/// 不是「某份手抄名单还在」。新增命令组忘了进枚举 → 这条断言立刻红。
fn listed_groups(help: &str) -> Vec<String> {
    help.lines()
        .filter_map(|line| {
            let rest = line.strip_prefix("  atlas ")?;
            if rest.is_empty() || rest.contains(char::is_whitespace) {
                return None;
            }
            Some(rest.to_string())
        })
        .collect()
}

#[test]
fn help_enumerates_every_registered_command_group_with_rsi_first() {
    let output = atlas(&["--help"]);
    assert!(output.status.success(), "{}", combined(&output));
    let help = String::from_utf8_lossy(&output.stdout).to_string();
    let listed = listed_groups(&help);
    let routes: serde_json::Value =
        serde_json::from_str(include_str!("../data/command_routes.json"))
            .expect("command_routes.json 必须是合法 JSON");
    let declared: Vec<String> = routes["routes"]
        .as_object()
        .expect("登记表要有 routes")
        .keys()
        .cloned()
        .collect();
    for group in &declared {
        assert!(
            listed.contains(group),
            "顶层帮助必须枚举已登记的命令组 atlas {group}\n{help}"
        );
    }
    assert_eq!(
        listed.len(),
        declared.len(),
        "帮助里的命令组必须与登记表一一对应\n{help}"
    );
    assert_eq!(
        listed.first().map(String::as_str),
        Some("rsi"),
        "RSI 必须是第一功能，排在其它命令组之前\n{help}"
    );
}
