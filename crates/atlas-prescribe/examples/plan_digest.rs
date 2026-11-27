//! 读一个 `atlas.training_plan/1` JSON，打印 `content_digest`。
//!
//! 用途：手写处方时确认 digest 与内容一致（AUDIT §15 的教训——digest 留空会被
//! `atlas check` 拒，而 Python 侧复现 serde_json 的字节序太脆，必须走真函数）。
//!
//! ```text
//! cargo run -p atlas-prescribe --example plan_digest -- <plan.json>
//! ```

use atlas_prescribe::plan::content_digest;

fn main() {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("用法: plan_digest <plan.json>");
        std::process::exit(2);
    };
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("读取 {path} 失败：{e}");
        std::process::exit(1);
    });
    let value: serde_json::Value = serde_json::from_str(&text).unwrap_or_else(|e| {
        eprintln!("JSON 解析失败：{e}");
        std::process::exit(1);
    });
    let plan: atlas_prescribe::plan::TrainingPlan =
        serde_json::from_value(value.clone()).unwrap_or_else(|e| {
            eprintln!("不是合法 TrainingPlan：{e}");
            std::process::exit(1);
        });
    let full = content_digest(&plan);
    let bare = full.trim_start_matches("sha256:");
    println!("digest           = {full}");
    println!("digest_no_prefix = {bare}");
    println!("stored_in_file   = {}", plan.provenance.digest);
    println!("stored_matches   = {}", plan.provenance.digest == bare);

    // 手写处方算完 digest 后要写回文件；写回必须改变内容本身之外的字节以外的一切，
    // 而 digest 恰好忽略 provenance.digest，所以写回不会自相矛盾。
    if std::env::args().any(|a| a == "--inplace") && plan.provenance.digest != bare {
        let mut patched = plan.clone();
        patched.provenance.digest = bare.to_string();
        let text = serde_json::to_string_pretty(&patched).expect("必须可序列化");
        std::fs::write(&path, format!("{text}\n")).unwrap_or_else(|e| {
            eprintln!("写回 {path} 失败：{e}");
            std::process::exit(1);
        });
        println!("inplace          = 已写回（重写后请再跑一次确认 stored_matches=true）");
    }

    // 磁盘 JSON 里被类型丢掉的键：它们不参与 digest，也不会被任何 lint 看到
    let canonical: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&plan).expect("必须可序列化")).expect("a");
    let mut dropped = Vec::new();
    find_extra_keys(&value, &canonical, "", &mut dropped);
    if dropped.is_empty() {
        println!("extra_keys_dropped = none");
    } else {
        println!("extra_keys_dropped = {}", dropped.join(", "));
    }
}

/// 收集 `found` 里有、`kept` 里没有的对象键路径（类型未声明的字段会被静默丢弃）。
fn find_extra_keys(found: &serde_json::Value, kept: &serde_json::Value, path: &str, out: &mut Vec<String>) {
    match (found, kept) {
        (serde_json::Value::Object(a), serde_json::Value::Object(b)) => {
            for (k, v) in a {
                let p = format!("{path}.{k}");
                match b.get(k) {
                    None => out.push(p),
                    Some(kv) => find_extra_keys(v, kv, &p, out),
                }
            }
        }
        (serde_json::Value::Array(a), serde_json::Value::Array(b))
            if a.len() == b.len() =>
        {
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                find_extra_keys(x, y, &format!("{path}[{i}]"), out);
            }
        }
        _ => {}
    }
}
