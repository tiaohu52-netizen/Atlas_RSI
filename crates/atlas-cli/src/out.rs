//! CLI 的统一输出层：print! / println! / eprint! / eprintln! 的唯一写口。
//!
//! 为什么在 crate 根覆盖 std 的同名宏：std 的这四个宏在 stdout / stderr 的读端已经
//! 消失时（EPIPE，ErrorKind::BrokenPipe）直接 panic，用户把 atlas 接进 head / less /
//! grep -q / sed -n '1,5p' 就会看到崩溃栈，退出码变成 101。输出调用点有 300 多处、
//! 散在 60 多个文件里，逐个改成返回 Result 等于给同一件事写 300 份影子实现；这里在
//! crate 根最前面用 #[macro_use] mod out; 覆盖一次，全部调用点自动落到同一个写口。
//!
//! 只有「读端已关闭」被安静吸收：某次写判到 BrokenPipe 后，本进程对同一条流的后续
//! 输出直接跳过（管道已经没人读，再发系统调用没有意义），命令继续跑完并按自身结果
//! 退出——既不中断在途工作，也不把「下游不要了」伪造成运行失败。
//!
//! 其它写失败（磁盘满、EBADF、只读重定向……）照旧 panic：peer_gone 只认 BrokenPipe
//! 与平台的 EPIPE 原始错误码，别的 io::Error 一个都不放过，所以真正的写失败仍然响亮。

use std::fmt::Arguments;
use std::io::{ErrorKind, Write};
use std::sync::atomic::{AtomicBool, Ordering};

/// stdout 已判定「读端关闭」：后续输出直接跳过。
static STDOUT_GONE: AtomicBool = AtomicBool::new(false);
/// stderr 已判定「读端关闭」：后续输出直接跳过。
static STDERR_GONE: AtomicBool = AtomicBool::new(false);

/// 平台上的「读端关闭」原始错误码：unix 是 EPIPE(32)，Windows 是
/// ERROR_BROKEN_PIPE(109) 与 ERROR_NO_DATA(232)。除 ErrorKind::BrokenPipe 之外
/// 再认这几个码，是为了不依赖各平台 kind() 映射的完备程度。
#[cfg(unix)]
const PEER_GONE_CODES: &[i32] = &[32];
#[cfg(windows)]
const PEER_GONE_CODES: &[i32] = &[109, 232];
#[cfg(not(any(unix, windows)))]
const PEER_GONE_CODES: &[i32] = &[];

/// 这次失败是不是「读端已经没了」——只有这种失败允许安静。
fn peer_gone(err: &std::io::Error) -> bool {
    err.kind() == ErrorKind::BrokenPipe
        || err
            .raw_os_error()
            .is_some_and(|code| PEER_GONE_CODES.contains(&code))
}

/// 一条流；stdout 与 stderr 各有一份独立的「读端关闭」标记。
#[derive(Clone, Copy)]
enum Stream {
    /// 标准输出。
    Out,
    /// 标准错误。
    Err,
}

impl Stream {
    /// 本流的「读端关闭」标记。
    fn gone(self) -> &'static AtomicBool {
        match self {
            Stream::Out => &STDOUT_GONE,
            Stream::Err => &STDERR_GONE,
        }
    }

    /// 报错时用的流名。
    fn name(self) -> &'static str {
        match self {
            Stream::Out => "stdout",
            Stream::Err => "stderr",
        }
    }
}

/// 写一条到 stdout（覆盖 print!）。
pub(crate) fn plain(args: Arguments<'_>) {
    emit(Stream::Out, args, false);
}

/// 写一行到 stdout（覆盖 println!）。
pub(crate) fn line(args: Arguments<'_>) {
    emit(Stream::Out, args, true);
}

/// 写一条到 stderr（覆盖 eprint!）。
pub(crate) fn err_plain(args: Arguments<'_>) {
    emit(Stream::Err, args, false);
}

/// 写一行到 stderr（覆盖 eprintln!）。
pub(crate) fn err_line(args: Arguments<'_>) {
    emit(Stream::Err, args, true);
}

/// 唯一的写口：成功即返回；读端关闭就标记本流并安静返回；其它失败 panic。
fn emit(stream: Stream, args: Arguments<'_>, newline: bool) {
    let gone = stream.gone();
    if gone.load(Ordering::Relaxed) {
        return;
    }
    let written = match stream {
        Stream::Out => {
            let mut handle = std::io::stdout();
            if newline {
                writeln!(handle, "{args}")
            } else {
                write!(handle, "{args}")
            }
        }
        Stream::Err => {
            let mut handle = std::io::stderr();
            if newline {
                writeln!(handle, "{args}")
            } else {
                write!(handle, "{args}")
            }
        }
    };
    if let Err(err) = written {
        if peer_gone(&err) {
            gone.store(true, Ordering::Relaxed);
            return;
        }
        panic!("写 {} 失败：{err}", stream.name());
    }
}

/// 覆盖 std 的 print!：全部调用点走 [plain]。
macro_rules! print {
    () => { $crate::out::plain(format_args!("")) };
    ($($arg:tt)*) => { $crate::out::plain(format_args!($($arg)*)) };
}

/// 覆盖 std 的 println!：全部调用点走 [line]。
macro_rules! println {
    () => { $crate::out::line(format_args!("")) };
    ($($arg:tt)*) => { $crate::out::line(format_args!($($arg)*)) };
}

/// 覆盖 std 的 eprint!：全部调用点走 [err_plain]。
macro_rules! eprint {
    () => { $crate::out::err_plain(format_args!("")) };
    ($($arg:tt)*) => { $crate::out::err_plain(format_args!($($arg)*)) };
}

/// 覆盖 std 的 eprintln!：全部调用点走 [err_line]。
macro_rules! eprintln {
    () => { $crate::out::err_line(format_args!("")) };
    ($($arg:tt)*) => { $crate::out::err_line(format_args!($($arg)*)) };
}
