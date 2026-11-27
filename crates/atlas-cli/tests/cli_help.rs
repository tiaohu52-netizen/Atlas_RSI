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
