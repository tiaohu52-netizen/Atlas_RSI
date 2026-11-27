//! Double-click entry for the same Atlas application, without a console window on Windows.
#![cfg_attr(windows, windows_subsystem = "windows")]

use std::{
    io,
    path::Path,
    process::{Command, ExitCode},
};

fn launch() -> io::Result<bool> {
    let exe = std::env::current_exe()?;
    let dir = exe
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "应用目录不存在"))?;
    let cli = dir.join(if cfg!(windows) { "atlas.exe" } else { "atlas" });
    let mut command = Command::new(&cli);
    let options: Vec<_> = std::env::args_os().skip(1).collect();
    command.arg("workspace").args(&options);
    if options.is_empty() {
        if dir.join("package.json").is_file() && dir.join("runtime").is_dir() {
            command.current_dir(dir);
        } else if let Some(root) = dir.ancestors().find(|p| is_checkout(p)) {
            command.current_dir(root);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    Ok(command.status()?.success())
}

fn is_checkout(path: &Path) -> bool {
    path.join("ATLAS.md").is_file() && path.join("Cargo.toml").is_file()
}

fn main() -> ExitCode {
    match launch() {
        Ok(true) => ExitCode::SUCCESS,
        result => {
            let message = format!("Atlas 桌面端启动失败。请检查同目录的 Atlas CLI。{result:?}");
            atlas_desktop::show_error(&message);
            ExitCode::FAILURE
        }
    }
}
