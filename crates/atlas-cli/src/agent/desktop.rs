//! The window observes the model host. A viewer never advances a running model.

use crate::Fault;
use std::path::Path;

#[cfg(windows)]
use {
    super::{local_host, task::runtime, telemetry::Cursor},
    atlas_core::dynamics::DynamicsBatch,
    atlas_desktop::MonitorUpdate,
    std::{
        io::{BufRead, BufReader},
        os::windows::process::CommandExt,
        path::PathBuf,
        process::{Child, Command, Stdio},
        sync::{
            atomic::{AtomicBool, Ordering},
            mpsc, Arc,
        },
        thread,
        time::Duration,
    },
};

#[cfg(windows)]
fn host(root: &Path, port: u16) -> Result<Option<Child>, Fault> {
    if let Some(url) = local_host::address(root) {
        if port != 0 && url != format!("http://127.0.0.1:{port}") {
            return Err(Fault::Usage(format!("该任务根的宿主已在 {url} 运行")));
        }
        return Ok(None);
    }
    let mut child = Command::new(std::env::current_exe().map_err(runtime)?)
        .args(["agent", "host", "--desktop-owned", "--root"])
        .arg(root)
        .arg("--port")
        .arg(port.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .creation_flags(0x0800_0000)
        .spawn()
        .map_err(runtime)?;
    let mut line = String::new();
    BufReader::new(child.stdout.take().expect("piped host stdout"))
        .read_line(&mut line)
        .map_err(runtime)?;
    // Two windows can start together. The host that acquired the lock publishes its
    // endpoint after opening the event journal, even if our own child has already exited.
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    loop {
        if let Some(url) = local_host::address(root) {
            if port != 0 && url != format!("http://127.0.0.1:{port}") {
                return Err(Fault::Usage(format!("该任务根的宿主已在 {url} 运行")));
            }
            if line.trim() == url || child.try_wait().map_err(runtime)?.is_some() {
                return Ok(Some(child));
            }
        }
        if std::time::Instant::now() >= deadline {
            break;
        }
        thread::sleep(Duration::from_millis(40));
    }
    let _ = child.kill();
    let _ = child.wait();
    Err(Fault::Runtime(
        "本机模型宿主启动失败。运行 atlas workspace --headless 可查看启动详情".into(),
    ))
}

#[cfg(windows)]
fn observe(root: PathBuf, tx: mpsc::SyncSender<MonitorUpdate>, stop: Arc<AtomicBool>) {
    let mut cursor = Cursor {
        wait_ms: 750,
        ..Cursor::default()
    };
    let mut last_error = None;
    while !stop.load(Ordering::Acquire) {
        match local_host::post::<_, DynamicsBatch>(&root, "/api/dynamics", &cursor) {
            Ok(batch) => {
                let announce = last_error.take().is_some()
                    || cursor.stream.as_ref() != Some(&batch.stream)
                    || batch.lost
                    || !batch.events.is_empty();
                cursor.after = batch.cursor;
                cursor.stream = Some(batch.stream.clone());
                if announce && tx.send(MonitorUpdate::Batch(batch)).is_err() {
                    break;
                }
            }
            Err(error) => {
                let reason = error.to_string();
                if last_error.as_ref() != Some(&reason) {
                    if tx
                        .send(MonitorUpdate::Disconnected(reason.clone()))
                        .is_err()
                    {
                        break;
                    }
                    last_error = Some(reason);
                }
                thread::sleep(Duration::from_millis(600));
            }
        }
    }
}

#[cfg(windows)]
pub(super) fn open(root: &Path, port: u16) -> Result<(), Fault> {
    let lease = local_host::attach_viewer(root)?;
    let mut owned = host(root, port)?;
    let (tx, rx) = mpsc::sync_channel(4);
    let stop = Arc::new(AtomicBool::new(false));
    let reader_stop = Arc::clone(&stop);
    let path = root.to_owned();
    let reader = thread::spawn(move || observe(path, tx, reader_stop));
    let result = atlas_desktop::run(rx).map_err(Fault::Runtime);
    stop.store(true, Ordering::Release);
    let _ = reader.join();
    drop(lease);
    let idle: Result<serde_json::Value, _> = local_host::post(
        root,
        "/api/host/stop-if-idle",
        &serde_json::json!({"viewer_closed":true}),
    );
    if idle.as_ref().is_ok_and(|v| v["stopped"] == true) {
        if let Some(child) = &mut owned {
            let _ = child.wait();
        }
    }
    result
}

#[cfg(not(windows))]
pub(super) fn open(_: &Path, _: u16) -> Result<(), Fault> {
    Err(Fault::Usage(
        "当前原生观察窗适用于 Windows。此平台可用 atlas workspace --headless 提供同一模型事件流"
            .into(),
    ))
}
