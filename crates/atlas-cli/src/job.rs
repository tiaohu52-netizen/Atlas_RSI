use std::fs;
use std::path::Path;

use serde_json::{json, Value};

use atlas_store::Digest;

use crate::commands::open_store;
use crate::{Args, Fault};

/// `atlas plan` / `atlas report` 的用法（两个入口共用一份命令组说明）。
const USAGE: &str = "\
用法：
  atlas plan <spec> [--n N] [--cut N] [--rowset <名>] [--probes a,b] [--store <目录>]
        （probes 必须由 spec 文件或 --probes 显式给出；Atlas 不预置探针集合）
        作业图：这个 spec 要跑哪些节点、哪些命中缓存（命中 = 库里已有该快照）
  atlas report <snapshot> [--store <目录>]
        终端绑定：结构 + 每个量的单位/形状/n/估计器 + 人话卡片
";

// ---------------------------------------------------------------------------
// atlas plan
// ---------------------------------------------------------------------------
struct JobSpec {
    model: String,
    adapter: String,
    rowset: String,
    n: u64,
    cut: u64,
    probes: Vec<String>,
}

impl JobSpec {
    /// spec 可以是「模型 spec 字符串」，也可以是一个 JSON 文件。
    ///
    /// **为什么两种都收**：控制面手上通常只有模型 spec（"bonsai2:2000"），
    /// 而要复跑一份完整的作业时手上有的是当次作业的 JSON —— 两种都得能直接喂进来。
    fn load(arg: &str, args: &Args) -> Result<JobSpec, Fault> {
        let mut spec = JobSpec {
            model: String::new(),
            adapter: String::new(),
            rowset: String::new(),
            n: 32,
            cut: 256,
            // 探针集合是作业声明，不是 Atlas 常量：必须由 spec 文件或
            // `--probes` 给出，代码里不预置「某几个探针」。
            probes: Vec::new(),
        };
        let path = Path::new(arg);
        if path.is_file() {
            let text = fs::read_to_string(path)
                .map_err(|err| Fault::Runtime(format!("读 {arg} 失败：{err}")))?;
            let doc: Value = serde_json::from_str(&text)
                .map_err(|err| Fault::Runtime(format!("{arg} 不是合法 JSON：{err}")))?;
            spec.model = str_field(&doc, "model");
            spec.adapter = str_field(&doc, "adapter");
            spec.rowset = str_field(&doc, "rowset");
            if let Some(n) = doc.get("n").and_then(|v| v.as_u64()) {
                spec.n = n;
            }
            if let Some(cut) = doc.get("cut").and_then(|v| v.as_u64()) {
                spec.cut = cut;
            }
            if let Some(probes) = doc.get("probes").and_then(|v| v.as_array()) {
                let list: Vec<String> = probes
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect();
                if !list.is_empty() {
                    spec.probes = list;
                }
            }
        } else {
            spec.model = arg.to_string();
        }
        // 命令行覆盖文件里的值（命令行是「这一次怎么跑」）。
        if let Some(v) = args.flag("n") {
            spec.n = v
                .parse::<u64>()
                .map_err(|_| Fault::Usage(format!("--n 要一个非负整数，收到 {v:?}")))?;
        }
        if let Some(v) = args.flag("cut") {
            spec.cut = v
                .parse::<u64>()
                .map_err(|_| Fault::Usage(format!("--cut 要一个非负整数，收到 {v:?}")))?;
        }
        if let Some(v) = args.flag("rowset") {
            spec.rowset = v.to_string();
        }
        if let Some(v) = args.flag("adapter") {
            spec.adapter = v.to_string();
        }
        if let Some(v) = args.flag("probes") {
            let list: Vec<String> = v
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if list.is_empty() {
                return Err(Fault::Usage("--probes 后面要逗号分隔的探针名".to_string()));
            }
            spec.probes = list;
        }
        if spec.probes.is_empty() {
            return Err(Fault::Usage(format!(
                "{arg} 没有声明 probes：plan 的节点必须由调用方给出（spec 文件里的 probes 或 --probes），Atlas 不预置探针集合"
            )));
        }
        if spec.model.is_empty() {
            return Err(Fault::Usage("spec 里没有 model".to_string()));
        }
        Ok(spec)
    }

    /// 一个节点的快照 id（= 缓存键）。
    ///
    /// **为什么用快照 id 而不是内容摘要**：CLI 允许的依赖里没有 sha2，
    /// 算不出内容摘要；而「同一次作业 = 同一个快照 id」这件事本身就够用：
    /// 库里已经有这个 id ⇒ 这次的量已经量过了。
    fn node_id(&self, probe: &str) -> String {
        format!(
            "{}__{}__{}__n{}__c{}__{}",
            slug(&self.model),
            slug(if self.adapter.is_empty() {
                "noadapter"
            } else {
                &self.adapter
            }),
            slug(if self.rowset.is_empty() {
                "norowset"
            } else {
                &self.rowset
            }),
            self.n,
            self.cut,
            slug(probe)
        )
    }

    /// 这个节点对应的 worker 请求（PROTOCOL §1.1）。
    fn request(&self, probe: &str) -> Value {
        json!({
            "op": "probe",
            "probe": probe,
            "model": self.model,
            "adapter": self.adapter,
            "rows": [],
            "cut": self.cut,
            "rowset": self.rowset,
        })
    }
}

/// JSON 里的字符串字段（缺了就空串）。
fn str_field(doc: &Value, key: &str) -> String {
    doc.get(key)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

/// 把任意串变成能当目录名的 slug（快照 id 会变成目录名 ⇒ 不能带分隔符）。
fn slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('-');
        }
    }
    out
}

/// 作业图：哪些节点要跑、哪些命中缓存。
pub(crate) fn cmd_plan(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let args = Args::parse(argv, &[])?;
    let spec_arg = args.at(0, "作业 spec（模型 spec 或 spec 文件路径）")?;
    let job = JobSpec::load(spec_arg, &args)?;
    let store = open_store(args.flag("store"))?;
    let have = store
        .list_snapshots()
        .map_err(|err| Fault::Runtime(err.to_string()))?;

    println!(
        "作业图：model={} adapter={} rowset={} n={} cut={}",
        job.model,
        if job.adapter.is_empty() {
            "-"
        } else {
            &job.adapter
        },
        if job.rowset.is_empty() {
            "-"
        } else {
            &job.rowset
        },
        job.n,
        job.cut
    );
    let mut hits = 0usize;
    for probe in &job.probes {
        let id = job.node_id(probe);
        let hit = have.iter().any(|h| h == &id);
        if hit {
            hits += 1;
        }
        println!(
            "[node] {:<9} cache={} snapshot={}",
            probe,
            if hit { "HIT " } else { "MISS" },
            id
        );
        if !hit {
            println!(
                "       请求：{}",
                serde_json::to_string(&job.request(probe))
                    .map_err(|err| Fault::Runtime(err.to_string()))?
            );
        }
    }
    println!("命中 {hits} / 共 {}", job.probes.len());
    Ok(())
}

// ---------------------------------------------------------------------------
// atlas report
// ---------------------------------------------------------------------------
/// 终端绑定：结构 + 每个量的单位/形状/n/估计器 + 人话卡片。
pub(crate) fn cmd_report(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let args = Args::parse(argv, &[])?;
    let id = args.at(0, "快照 id")?;
    let store = open_store(args.flag("store"))?;
    // 清单按 schema 决定迁移路径（PROTOCOL §2）：v1 的键数组在这里迁移成
    // {key: digest} 映射，读不出量时是**报错**，不是「没有量可报」。
    let manifest = store
        .read_manifest_migrated(id)
        .map_err(|err| Fault::Runtime(format!("读快照 {id} 失败：{err}")))?;

    println!("【结构】");
    println!(
        "  快照：{}",
        manifest
            .get("snapshot_id")
            .and_then(|v| v.as_str())
            .unwrap_or(id)
    );
    println!(
        "  创建：{}",
        manifest
            .get("created")
            .and_then(|v| v.as_str())
            .unwrap_or("-")
    );
    println!(
        "  模型：{}",
        manifest
            .get("model")
            .map(|v| v.to_string())
            .unwrap_or_else(|| "-".to_string())
    );
    println!(
        "  量数：{}",
        manifest
            .get("n_bundles")
            .map(|v| v.to_string())
            .unwrap_or_else(|| "-".to_string())
    );

    let bundles = match manifest.get("bundles") {
        Some(Value::Object(map)) => map.clone(),
        Some(other) => {
            // 形状与声明的版本对不上 ⇒ 点名报错。
            // 一个装满读数的快照被报成「没有量」并退出 0，比报错更坏：
            // 缺失不折叠（PROTOCOL §3）。
            return Err(Fault::Runtime(format!(
                "快照 {id} 的清单 bundles 不是 {{key: digest}} 映射（实际是 {}）⇒ 格式版本与形状不符；不按「没有量可报」处理",
                crate::commands::json_kind(other)
            )));
        }
        None => {
            return Err(Fault::Runtime(format!(
                "快照 {id} 的清单没有 bundles 字段 ⇒ 格式版本与形状不符；不按「没有量可报」处理"
            )));
        }
    };

    println!();
    println!("【量】");
    let mut missing = 0usize;
    for (key, digest) in &bundles {
        let digest = digest.as_str().unwrap_or("");
        let sidecar = match store.get_sidecar_json(&Digest(digest.to_string())) {
            Ok(v) => v,
            Err(err) => {
                eprintln!(
                    "missing edge: snapshot {id} reaches {key}（sidecar {digest} 读不到）：{err}"
                );
                missing += 1;
                continue;
            }
        };
        println!("{}", crate::present::bundle_card(key, &sidecar));
    }
    if missing > 0 {
        return Err(Fault::Runtime(format!(
            "{missing} 个量的 sidecar 读不到（产物与库对不上）"
        )));
    }
    Ok(())
}
