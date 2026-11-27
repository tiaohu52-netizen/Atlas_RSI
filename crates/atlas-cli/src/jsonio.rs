//! CLI 的 JSON 读写：唯一的落盘与解析入口。
//!
//! 各子命令共享同一组错误措辞、pretty 输出与末尾换行，避免每个模块
//! 各写一份 `read_to_string` / `to_string_pretty`。

use std::fs;
use std::path::Path;

use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::{Args, Fault};

/// 读取一份 JSON；错误信息带真实路径。
pub(crate) fn read_json<T, P>(path: P) -> Result<T, Fault>
where
    T: DeserializeOwned,
    P: AsRef<Path>,
{
    let path = path.as_ref();
    let text = fs::read_to_string(path)
        .map_err(|err| Fault::Runtime(format!("读 {} 失败：{err}", path.display())))?;
    serde_json::from_str(&text)
        .map_err(|err| Fault::Runtime(format!("解析 {} 失败：{err}", path.display())))
}

/// 写一份 pretty JSON（末尾换行），父目录不存在时自动创建。
///
/// 先写同目录隐藏临时文件再 rename，避免中途失败留下半份产物；临时名带
/// 进程号，两个进程写同一路径也不会互相覆盖临时文件。
pub(crate) fn write_json<T, P>(path: P, value: &T) -> Result<(), Fault>
where
    T: Serialize,
    P: AsRef<Path>,
{
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|err| {
                Fault::Runtime(format!("建目录 {} 失败：{err}", parent.display()))
            })?;
        }
    }
    let text = serde_json::to_string_pretty(value)
        .map_err(|err| Fault::Runtime(format!("序列化失败：{err}")))?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("output.json");
    let temporary = path.with_file_name(format!(
        ".{file_name}.{}.tmp",
        std::process::id()
    ));
    fs::write(&temporary, format!("{text}\n")).map_err(|err| {
        Fault::Runtime(format!("写 {} 失败：{err}", temporary.display()))
    })?;
    if let Err(err) = fs::rename(&temporary, path) {
        let _ = fs::remove_file(&temporary);
        return Err(Fault::Runtime(format!(
            "替换 {} 失败：{err}",
            path.display()
        )));
    }
    Ok(())
}

/// 按 `--out` 落盘，否则打到 stdout；两处共用同一份 pretty 序列化。
pub(crate) fn emit<T: Serialize>(args: &Args, value: &T) -> Result<(), Fault> {
    match args.flag("out") {
        Some(path) => {
            write_json(Path::new(path), value)?;
            eprintln!("结果写入 {path}");
        }
        None => {
            let text = serde_json::to_string_pretty(value)
                .map_err(|err| Fault::Runtime(format!("序列化失败：{err}")))?;
            println!("{text}");
        }
    }
    Ok(())
}
