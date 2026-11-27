//! 契约快照闸：`schemas/` 必须与注册表生成的 schema 内容一致（行尾归一后比较）。
//!
//! 为什么用测试而不是文档约定：`schemas/` 是提交进仓库的**快照**，供 Python
//! 侧与外部工具消费。它不会自己更新——`atlas schema --all --out schemas` 才是
//! 唯一更新方式。没有门禁时，代码改了、快照没改，消费方就会拿着旧契约说话，
//! 而且没人会发现。这里把「快照是否过期」变成一次可失败的检查。
//!
//! 例外只有一个：`atlas.plan.schema.json`。`atlas.plan/1` 的权威校验器在
//! atlas-flow，但它没有对应的 Rust schema 类型（校验是手写逻辑而非 schemars），
//! 因此这份 schema 是手写契约，不在注册表里。它单独列在白名单中。

mod common;

use common::workspace_root;

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use serde_json::Value;

/// 计划契约的文件名由 `atlas-flow` 的 Rust 常量推导，不手抄白名单。
/// 它不注册进 `atlas-registry`：计划语法由 `atlas-flow` 自己解析，
/// 换成类型生成的封闭 schema 会缩窄可表达的计划。
fn plan_schema_file() -> String {
    format!(
        "{}.schema.json",
        atlas_flow::SCHEMA_PLAN.split('/').next().unwrap_or("atlas.plan")
    )
}

fn schema_dir() -> PathBuf {
    workspace_root().join("schemas")
}

#[test]
fn committed_schemas_match_the_registry() {
    let dir = schema_dir();
    let mut stale = Vec::new();
    let mut missing = Vec::new();

    for entry in atlas_registry::entries() {
        let file = dir.join(atlas_registry::file_name(entry.kind));
        let generated = atlas_registry::schema_of(entry.kind)
            .unwrap_or_else(|| panic!("注册表 kind `{}` 无法生成 schema", entry.kind));
        let expected = serde_json::to_string_pretty(&generated).expect("schema 必须能序列化");

        match fs::read_to_string(&file) {
            // 行尾按 LF 归一后比较：快照闸检查的是「内容与注册表一致」，
            // 不是检出平台的 CRLF/LF 转换（Windows 检出会让逐字节比较无故变红）。
            Ok(actual) if actual.replace("\r\n", "\n") == expected => {}
            Ok(_) => stale.push(format!(
                "{}（kind={}）：快照与注册表生成结果不一致，请跑 \
                 `atlas schema --all --out schemas`",
                file.display(),
                entry.kind
            )),
            Err(err) => missing.push(format!("{}：{err}", file.display())),
        }
    }

    assert!(
        missing.is_empty(),
        "以下契约快照缺失（`schemas/` 由 `atlas schema --all --out schemas` 生成）：\n{}",
        missing.join("\n")
    );
    assert!(
        stale.is_empty(),
        "以下契约快照已过期（代码里的类型改了，快照没跟着更新）：\n{}",
        stale.join("\n")
    );
}

#[test]
fn schemas_directory_has_no_orphans() {
    let dir = schema_dir();
    let registered: BTreeSet<String> = atlas_registry::entries()
        .iter()
        .map(|entry| atlas_registry::file_name(entry.kind))
        .collect();
    let plan_schema = plan_schema_file();

    let mut orphans = Vec::new();
    for entry in fs::read_dir(&dir).expect("读取 schemas 目录") {
        let path = entry.expect("目录项").path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_string();
        if registered.contains(&name) || name == plan_schema {
            continue;
        }
        orphans.push(name);
    }

    assert!(
        orphans.is_empty(),
        "schemas/ 里有既不属于注册表、也不在白名单的契约文件（多半是改名 / 合并后 \
         遗留的旧快照，应删除）：{orphans:?}"
    );
}

#[test]
fn plan_schema_id_matches_the_rust_source() {
    let path = schema_dir().join(plan_schema_file());
    let text = fs::read_to_string(&path).expect("plan schema 必须存在");
    let schema: Value = serde_json::from_str(&text).expect("plan schema 必须是合法 JSON");
    assert_eq!(
        schema["properties"]["schema"]["const"],
        Value::from(atlas_flow::SCHEMA_PLAN),
        "计划契约 id 必须与 atlas-flow 的 Rust 常量一致（测试里不抄版本号）"
    );
}