//! 契约：stdout 的读端先消失时，atlas 必须安静走完，而不是 panic（EPIPE 不是崩溃）。
//!
//! 造管道只用 std，不依赖 head 之类的宿主工具：先起一个立刻退出的 atlas 子进程，
//! 拿它的 stdin 当管道读端；等它退出（读端随之关闭），再把这个管道的写端交给被测进程
//! 当 stdout。于是第一次写必然落在「没有读端」的管道上——时序确定，不靠 sleep 或重试。

use std::process::{ChildStdin, Command, Stdio};

/// 起一个立即结束的 atlas 子进程，返回它 stdin 管道的写端（读端随子进程退出而关闭）。
fn sink_write_end() -> ChildStdin {
    let mut sink = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .arg("version")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("起 sink 子进程");
    let write_end = sink.stdin.take().expect("sink 的 stdin 管道");
    let status = sink.wait().expect("等 sink 退出");
    assert!(status.success(), "sink 应正常退出：{status:?}");
    write_end
}

#[test]
fn closed_stdout_pipe_is_not_a_panic() {
    let write_end = sink_write_end();
    let output = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .args(["schema", "--list"])
        .stdout(Stdio::from(write_end))
        .stderr(Stdio::piped())
        .output()
        .expect("跑 atlas");
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        !stderr.contains("panicked"),
        "stdout 读端关闭时不应 panic，stderr 是：{stderr}"
    );
    assert!(
        !matches!(output.status.code(), Some(101)),
        "退出码不应是 panic 的 101，实际 {:?}（stderr：{stderr}）",
        output.status.code()
    );
    assert!(
        output.status.success(),
        "下游关闭管道时命令仍应跑完自身工作并正常退出，实际 {:?}（stderr：{stderr}）",
        output.status
    );
}
