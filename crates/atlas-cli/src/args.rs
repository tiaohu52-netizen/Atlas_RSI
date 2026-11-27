//! 手写参数解析与错误类型（理由见 crate 文档）。

use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// 参数解析（手写，理由见文件头）
// ---------------------------------------------------------------------------
/// 用法错与运行失败要分开：**调用方靠退出码区分「我写错了」和「它跑挂了」**。
#[derive(Debug, thiserror::Error)]
pub(crate) enum Fault {
    /// 用法错 ⇒ 退出码 2。
    #[error("{0}")]
    Usage(String),
    /// 运行失败 ⇒ 退出码 1。
    #[error("{0}")]
    Runtime(String),
    /// 子进程退出码原样透传（`atlas model` 转发 Python 运行时）。
    #[error("子进程退出码 {0}")]
    Exit(i32),
}

/// 在解析参数前处理 `-h` / `--help` / `help`：打印用法并返回 `true`。
pub(crate) fn print_help(usage: &str, argv: &[String]) -> bool {
    let wanted = argv
        .iter()
        .any(|item| matches!(item.as_str(), "-h" | "--help" | "help"));
    if wanted {
        println!("{}", usage.trim_end_matches('\n'));
    }
    wanted
}

/// 解析后的命令行：位置参数 + `--flag value` + 布尔开关。
pub(crate) struct Args {
    pub(crate) positional: Vec<String>,
    pub(crate) flags: BTreeMap<String, String>,
    pub(crate) switches: Vec<String>,
}

impl Args {
    /// `bool_flags` 里的开关不带值（写 `--json` 而不是 `--json true`）。
    pub(crate) fn parse(argv: &[String], bool_flags: &[&str]) -> Result<Args, Fault> {
        let mut positional = Vec::new();
        let mut flags = BTreeMap::new();
        let mut switches = Vec::new();
        let mut i = 0usize;
        while i < argv.len() {
            let arg = &argv[i];
            if let Some(rest) = arg.strip_prefix("--") {
                if let Some((k, v)) = rest.split_once('=') {
                    flags.insert(k.to_string(), v.to_string());
                    i += 1;
                    continue;
                }
                if bool_flags.contains(&rest) {
                    switches.push(rest.to_string());
                    i += 1;
                    continue;
                }
                let value = argv
                    .get(i + 1)
                    .ok_or_else(|| Fault::Usage(format!("--{rest} 后面缺值")))?;
                flags.insert(rest.to_string(), value.clone());
                i += 2;
                continue;
            }
            positional.push(arg.clone());
            i += 1;
        }
        Ok(Args {
            positional,
            flags,
            switches,
        })
    }

    pub(crate) fn flag(&self, name: &str) -> Option<&str> {
        self.flags.get(name).map(|s| s.as_str())
    }

    /// 必填字符串：缺失即用法错。阈值/预算/策略参数一律走这里，不给默认值。
    pub(crate) fn required(&self, name: &str, what: &str) -> Result<&str, Fault> {
        self.flag(name).ok_or_else(|| {
            Fault::Usage(format!(
                "缺 --{name}：{what}必须由调用方给出（不能硬编码默认值）"
            ))
        })
    }

    /// 必填数值参数。
    pub(crate) fn number<T>(&self, name: &str, what: &str) -> Result<T, Fault>
    where
        T: std::str::FromStr,
    {
        self.required(name, what)?
            .parse()
            .map_err(|_| Fault::Usage(format!("--{name} 必须是{what}")))
    }

    pub(crate) fn switch(&self, name: &str) -> bool {
        self.switches.iter().any(|s| s == name)
    }

    pub(crate) fn at(&self, idx: usize, what: &str) -> Result<&str, Fault> {
        self.positional
            .get(idx)
            .map(|s| s.as_str())
            .ok_or_else(|| Fault::Usage(format!("缺{what}")))
    }
}
