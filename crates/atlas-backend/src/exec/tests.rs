use super::*;
use crate::contract::{
ComponentProtocol,
    BackendCapability, BackendManifest, BackendRequest, ModelRef, RequestProvenance,
    TransportDecl,
};
use crate::{SCHEMA_BACKEND, SCHEMA_BACKEND_REQUEST};
use atlas_core::{OpenName, Unit};
use serde_json::json;

fn entry(command: Vec<&str>, transport: &str) -> BackendEntry {
    BackendEntry {
        manifest: BackendManifest {
            protocol: ComponentProtocol::default(),
            schema: SCHEMA_BACKEND.to_string(),
            id: "t".to_string(),
            kind: OpenName::new("test"),
            available: Some(true),
            transport: TransportDecl {
                kind: OpenName::new(transport),
                command: command.into_iter().map(|part| part.to_string()).collect(),
                handler: None,
                env: Default::default(),
                cwd: None,
                timeout_ms: None,
                meta: Map::new(),
            },
            capabilities: vec![BackendCapability {
                protocol: ComponentProtocol::default(),
                quantity: "corpus.line_count".to_string(),
                pathways: vec!["file".to_string()],
                units: vec![Unit::Count],
                required_parameters: vec![],
                models: vec![],
                corpora: vec![],
                meta: Map::new(),
            }],
            models: vec![],
            corpora: vec![],
            limits: Map::new(),
            provenance: Map::new(),
            meta: Map::new(),
        },
        source: "<test>".to_string(),
    }
}

fn request() -> BackendRequest {
    BackendRequest {
        protocol: ComponentProtocol::default(),
        schema: SCHEMA_BACKEND_REQUEST.to_string(),
        backend: "t".to_string(),
        quantity: "corpus.line_count".to_string(),
        pathway: "file".to_string(),
        model: ModelRef {
            id: "m0".to_string(),
            uri: None,
            format: None,
            meta: Map::new(),
        },
        corpus: None,
        unit: None,
        seed: None,
        steps: None,
        params: Map::new(),
        provenance: RequestProvenance::default(),
        meta: Map::new(),
    }
}

/// Windows 上的夹具 shell：优先 PowerShell 7（`pwsh`），没有就用系统自带的
/// Windows PowerShell（`powershell`）。三者用到的命令在两个版本里语法一致，
/// 测试不该因为没装 PS7 而假红。
fn ps_exe() -> &'static str {
    static EXE: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    EXE.get_or_init(|| {
        let works = std::process::Command::new("pwsh")
            .args(["-NoProfile", "-Command", "exit 0"])
            .output()
            .map(|out| out.status.success())
            .unwrap_or(false);
        if works {
            "pwsh"
        } else {
            "powershell"
        }
    })
}

fn shell(body: &str) -> Vec<String> {
    if cfg!(windows) {
        vec![
            ps_exe().to_string(),
            "-NoProfile".to_string(),
            "-Command".to_string(),
            format!("Write-Output '{}'", body.replace('\'', "''")),
        ]
    } else {
        vec![
            "sh".to_string(),
            "-c".to_string(),
            format!("printf '%s' '{body}'"),
        ]
    }
}

fn exit_command(code: i32) -> Vec<String> {
    if cfg!(windows) {
        vec![
            ps_exe().to_string(),
            "-NoProfile".to_string(),
            "-Command".to_string(),
            format!("exit {code}"),
        ]
    } else {
        vec!["sh".to_string(), "-c".to_string(), format!("exit {code}")]
    }
}

fn sleep_command(millis: u64) -> Vec<String> {
    if cfg!(windows) {
        vec![
            ps_exe().to_string(),
            "-NoProfile".to_string(),
            "-Command".to_string(),
            format!("Start-Sleep -Milliseconds {millis}"),
        ]
    } else {
        vec!["sh".to_string(), "-c".to_string(), format!("sleep {}", millis / 1000)]
    }
}

fn result_body(extra: &str) -> String {
    format!(
        "{{\"schema\":\"atlas.backend_result/1\",\
             \"identity\":{{\"backend\":\"t\",\"quantity\":\"corpus.line_count\",\"pathway\":\"file\",\"model\":\"m0\"}},\
             {extra}}}"
    )
}

#[test]
fn ok_result_is_accepted_and_provenance_is_filled() {
    let body = result_body("\"status\":\"ok\",\"value\":3,\"unit\":\"count\"");
    let mut entry = entry(vec![], "exec");
    entry.manifest.transport.command = shell(&body);
    let result = invoke(&entry, &request(), None);
    assert!(result.violations().is_empty(), "{:?}", result.violations());
    assert_eq!(result.status, BackendStatus::Ok, "reason={:?}", result.reason);
    assert_eq!(result.value, Some(json!(3)));
    assert_eq!(result.unit, Some(Unit::Count));
    assert_eq!(result.provenance.backend, "t");
    assert_eq!(result.provenance.exit_code, Some(0));
    assert!(result.provenance.elapsed_ms.is_some());
}

#[test]
fn unsupported_transport_is_needs_backend() {
    let entry = entry(vec![], "hf-transformers");
    let result = invoke(&entry, &request(), None);
    assert_eq!(result.status, BackendStatus::NeedsBackend);
    assert!(result
        .reason
        .as_deref()
        .unwrap()
        .contains("尚未由本运行时实现"));
    assert!(result.value.is_none());
}

#[test]
fn nonzero_exit_is_error_with_exit_code() {
    let mut entry = entry(vec![], "exec");
    entry.manifest.transport.command = exit_command(3);
    let result = invoke(&entry, &request(), None);
    assert_eq!(result.status, BackendStatus::Error);
    assert_eq!(result.provenance.exit_code, Some(3));
    assert!(result.reason.as_deref().unwrap().contains("退出码 3"));
}

#[test]
fn timeout_is_error_and_kills_the_process() {
    let mut entry = entry(vec![], "exec");
    entry.manifest.transport.command = sleep_command(5_000);
    let result = invoke(&entry, &request(), Some(Duration::from_millis(50)));
    assert_eq!(result.status, BackendStatus::Error);
    assert!(result.reason.as_deref().unwrap().contains("超时"));
    assert!(result.provenance.elapsed_ms.unwrap() >= 40);
}

#[test]
fn malformed_stdout_is_error() {
    let mut entry = entry(vec![], "exec");
    entry.manifest.transport.command = shell("not-json");
    let result = invoke(&entry, &request(), None);
    assert_eq!(result.status, BackendStatus::Error);
    assert!(result
        .reason
        .as_deref()
        .unwrap()
        .contains("不是 atlas.backend_result/1"));
}

#[test]
fn wrong_identity_is_error() {
    let body = "{\"schema\":\"atlas.backend_result/1\",\
                    \"identity\":{\"backend\":\"t\",\"quantity\":\"other\",\"pathway\":\"file\",\"model\":\"m0\"},\
                    \"status\":\"ok\",\"value\":3,\"unit\":\"count\"}";
    let mut entry = entry(vec![], "exec");
    entry.manifest.transport.command = shell(body);
    let result = invoke(&entry, &request(), None);
    assert_eq!(result.status, BackendStatus::Error);
    assert!(result
        .reason
        .as_deref()
        .unwrap()
        .contains("identity.quantity"));
}

#[test]
fn ok_without_unit_is_rejected() {
    let body = result_body("\"status\":\"ok\",\"value\":3");
    let mut entry = entry(vec![], "exec");
    entry.manifest.transport.command = shell(&body);
    let result = invoke(&entry, &request(), None);
    assert_eq!(result.status, BackendStatus::Error);
    assert!(result.reason.as_deref().unwrap().contains("unit"));
}

#[test]
fn non_ok_result_without_reason_is_rejected() {
    let body = result_body("\"status\":\"missing\"");
    let mut entry = entry(vec![], "exec");
    entry.manifest.transport.command = shell(&body);
    let result = invoke(&entry, &request(), None);
    assert_eq!(result.status, BackendStatus::Error);
    assert!(result.reason.as_deref().unwrap().contains("reason"));
}
