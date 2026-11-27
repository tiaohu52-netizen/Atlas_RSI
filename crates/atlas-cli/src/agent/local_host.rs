//! Discover the one resident model host for this task root, including across CLI processes.

use super::{live::LiveCall, task::runtime};
use crate::Fault;
use fs2::FileExt;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpStream};
use std::path::{Path, PathBuf};

const LEASE: &str = "workspace.lock";
const ENDPOINT: &str = "workspace.endpoint";

fn viewer_lock(root: &Path) -> Result<File, Fault> {
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(root.join("desktop-viewers.lock"))
        .map_err(runtime)
}

#[cfg(windows)]
pub(super) fn attach_viewer(root: &Path) -> Result<File, Fault> {
    fs::create_dir_all(root).map_err(runtime)?;
    let file = viewer_lock(root)?;
    FileExt::lock_shared(&file).map_err(runtime)?;
    Ok(file)
}

/// Hold this lease until shutdown is committed, so a second window cannot be lost in the check.
pub(super) fn no_viewers(root: &Path) -> Result<Option<File>, Fault> {
    let file = viewer_lock(root)?;
    match FileExt::try_lock_exclusive(&file) {
        Ok(()) => Ok(Some(file)),
        Err(e) if e.raw_os_error() == fs2::lock_contended_error().raw_os_error() => Ok(None),
        Err(e) => Err(runtime(e)),
    }
}

#[derive(Deserialize, Serialize)]
struct Endpoint {
    port: u16,
    instance: String,
}

pub(super) struct Host {
    _lease: File,
    path: PathBuf,
    pub instance: String,
}

impl Host {
    pub fn register(root: &Path, port: u16) -> Result<Self, Fault> {
        fs::create_dir_all(root).map_err(runtime)?;
        let lease = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(root.join(LEASE))
            .map_err(runtime)?;
        lease.try_lock_exclusive().map_err(|error| {
            Fault::Runtime(format!(
            "该任务根已有工作台或无法取得锁（{error}）。用 atlas agent environment --json 查看地址"
        ))
        })?;
        let mut bytes = [0_u8; 32];
        getrandom::fill(&mut bytes).map_err(|error| Fault::Runtime(error.to_string()))?;
        let instance = hex::encode(bytes);
        let path = root.join(ENDPOINT);
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(runtime)?;
        let temp = root.join(format!(
            ".workspace-{}-{}.tmp",
            std::process::id(),
            time.as_nanos()
        ));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&temp).map_err(runtime)?;
        let publish = (|| {
            serde_json::to_writer(
                &mut file,
                &Endpoint {
                    port,
                    instance: instance.clone(),
                },
            )
            .map_err(runtime)?;
            file.flush().map_err(runtime)?;
            drop(file);
            fs::rename(&temp, &path).map_err(runtime)
        })();
        if publish.is_err() {
            let _ = fs::remove_file(temp);
        }
        publish?;
        Ok(Self {
            _lease: lease,
            path,
            instance,
        })
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn endpoint(root: &Path) -> Result<Endpoint, Fault> {
    let missing = || {
        Fault::Runtime(
            "该任务根没有运行中的 Atlas 工作台。先启动 atlas workspace --root <同一目录>".into(),
        )
    };
    let lease = File::open(root.join(LEASE)).map_err(|_| missing())?;
    match FileExt::try_lock_shared(&lease) {
        Ok(()) => return Err(missing()),
        Err(error) if error.raw_os_error() == fs2::lock_contended_error().raw_os_error() => {}
        Err(error) => return Err(runtime(error)),
    }
    let file = File::open(root.join(ENDPOINT)).map_err(|_| missing())?;
    serde_json::from_reader(file).map_err(runtime)
}

pub(super) fn address(root: &Path) -> Option<String> {
    endpoint(root)
        .ok()
        .map(|endpoint| format!("http://127.0.0.1:{}", endpoint.port))
}

pub(super) fn call(root: &Path, request: &LiveCall) -> Result<Value, Fault> {
    post(root, "/api/live", request)
}

pub(super) fn post<T: Serialize, R: DeserializeOwned>(
    root: &Path,
    route: &str,
    request: &T,
) -> Result<R, Fault> {
    let endpoint = endpoint(root)?;
    let body = serde_json::to_vec(request).map_err(runtime)?;
    let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, endpoint.port)).map_err(runtime)?;
    if route.starts_with("/api/dynamics") {
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(18)))
            .map_err(runtime)?;
    }
    // HTTP/1.0 requests receive unchunked bodies from the local tiny_http server.
    write!(stream, "POST {route} HTTP/1.0\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nX-Atlas-Instance: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        endpoint.port, endpoint.instance, body.len()).map_err(runtime)?;
    stream.write_all(&body).map_err(runtime)?;
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).map_err(runtime)?;
    let status = line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| Fault::Runtime("工作台返回了无效的 HTTP 状态".into()))?;
    loop {
        line.clear();
        if reader.read_line(&mut line).map_err(runtime)? == 0 {
            return Err(Fault::Runtime("工作台响应中断".into()));
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
    }
    let mut response = String::new();
    reader.read_to_string(&mut response).map_err(runtime)?;
    if status != 200 {
        return Err(Fault::Runtime(format!(
            "工作台 {route} 请求失败（{status}）：{response}"
        )));
    }
    serde_json::from_str(&response).map_err(runtime)
}
