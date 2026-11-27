//! worker 线格式闸：Python `worker_protocol.adapt_stream_row` 产出的行必须被
//! Rust `WorkerResponse` 逐行解析，且流引用只出现在变体 payload 内部。

use atlas_core::{
    worker_protocol_contract, worker_protocol_interface, worker_protocol_version, WorkerResponse,
};
use serde_json::Value;

/// 变体名也来自唯一协议数据文件，测试不另立一份词表。
fn variant_names() -> Vec<String> {
    worker_protocol_contract()["variants"]
        .as_object()
        .unwrap()
        .values()
        .map(|item| item.as_str().unwrap().to_string())
        .collect()
}

fn fixture_lines() -> Vec<Value> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/worker_stream_adapter.ndjson");
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn python_fixture_shape_is_rust_compatible() {
    let variants = variant_names();
    for value in fixture_lines() {
        let object = value.as_object().unwrap();
        assert_eq!(object.len(), 1, "响应行顶层必须恰好有一个变体键：{value}");
        let kind = variants.iter().find(|kind| object.contains_key(kind.as_str())).unwrap();

        let response: WorkerResponse = serde_json::from_value(value.clone()).unwrap();
        match response.stream_refs() {
            None => assert_eq!(kind, "bundle", "只有 bundle 行没有流引用槽"),
            Some(refs) => {
                assert_ne!(kind, "bundle");
                assert_eq!(refs.version.as_deref(), Some(worker_protocol_version()));
                assert_eq!(refs.interface.as_deref(), Some(worker_protocol_interface()));
                let expected_operation = format!("worker.{kind}");
                assert_eq!(refs.operation.as_deref(), Some(expected_operation.as_str()));
            }
        }
        assert_eq!(serde_json::to_value(&response).unwrap(), value, "行必须无损往返");
    }
}

#[test]
fn legacy_done_fields_survive_parsing() {
    let line = r#"{"done":{"n_rows":1,"n_skipped":0,"n_errors":0,"version":"1"}}"#;
    match serde_json::from_str::<WorkerResponse>(line).unwrap() {
        WorkerResponse::Done(done) => {
            assert_eq!(done.n_rows, Some(1));
            assert_eq!(done.refs.version.as_deref(), Some(worker_protocol_version()));
        }
        other => panic!("期望 done 行，收到 {other:?}"),
    }
}
