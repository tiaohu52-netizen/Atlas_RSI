//! 8 个命令组的独立帮助：`atlas <组> --help` 的参数说明。
//!
//! **为什么单独成文件**：这 8 个组的入口在 `commands.rs`，此前由 `main.rs`
//! 的派发前拦截统一换成顶层帮助——`atlas check --help` 拿到的是 41 个组的名单，
//! 等于没有参数说明（用户只能猜或读源码）。
//!
//! **事实源**：
//! - 组的定位行（Agent 面怎么访问）取自 `data/command_routes.json`，与
//!   `atlas agent coverage --json` 同一份数据；组改名或说明改动时这里跟着变。
//! - 用法行必须与分派实现一致：`tests/cli_help.rs` 拿分派器自己报出的子命令表
//!   （`atlas store` / `atlas ir` 的用法错文本）反向核对，只改一边会立刻红。
//!
//! `compute` 不在这里：它的用法由 `compute.rs` 的 USAGE 自带，`compute compare`
//! 另有 `compare.rs` 的 USAGE。

const CHECK: &str = "\
用法：atlas check <产物.json> [--json] [--kind <种类>] [--store <库根>]
      atlas check --bundle <bundle.json> [--json]
      atlas check --list-rules [--json]

  <产物.json>      走三层闸（结构 / 契约 / 复算），报告形如 {ok, checks}
  --bundle <文件>  跨产物身份校验：同一 bundle 内互相引用的产物一起复算
  --list-rules     打印规则表（层、规则 id、适用 kind），末行是两层计数
  --kind <种类>    显式指定产物种类；缺省按产物自身声明判定
  --store <库根>   外部引用 store:<digest> 的库根；缺省读 ATLAS_STORE，再缺省 ./atlas-store
  --json           机器可读输出（--list-rules 时是 total / layers / rules）

退出码：0 合格 / 1 复算不合格 / 2 用法错
";

const CONSUME: &str = "\
用法：atlas consume --input <ndjson 文件> [--json]
      ... | atlas consume [--json]

  不带 --input 时读 stdin；每行一条 JSON（worker 响应行与组件产物都接受）
  --json  输出带来源与协议版本的标注包裹；缺省经统一呈现层渲染

只标注来源与协议版本，不计算结果；形状错误由消费方报出，不兜底。
退出码：0 成功 / 1 运行失败 / 2 用法错（没有可消费的结果）
";

const DISCIPLINE: &str = "\
用法：atlas discipline [--json]

  运行源码纪律引擎，规则表在 discipline/rules.json
  --json  输出引擎的原始报告；缺省经统一消费出口呈现

退出码：0 通过 / 1 有违规或引擎失败 / 2 用法错
";

const IR: &str = "\
用法：atlas ir derive [--input <请求.json>] [--json]
      atlas ir check <IR 文档.json> [--json]
      atlas ir guard [<IR 目录>] [--json]

  derive      从读数与折叠程序化生成并求值 IR；缺 --input 时读 stdin
  check       判定文档能否作为契约（手写未标注者一律失败）
  guard       目录级守卫；缺省目录读 ATLAS_IR_ROOT，再缺省 <Atlas 源码>/ir

ir 没有子命令级帮助页：参数以本页为准。
退出码：0 通过 / 1 判定失败 / 2 用法错
";

const PROTOCOL: &str = "\
用法：atlas protocol [--json]

  打印 Worker 协议契约（唯一事实源是 atlas-core，不在这里手写词表）
  --json  单行输出；缺省为缩进格式

退出码：0 成功 / 2 用法错
";

const SCHEMA: &str = "\
用法：atlas schema --list
      atlas schema --versions
      atlas schema --kind <kind> [--out <目录>]
      atlas schema --all --out <目录>

  --list        每行：kind、schema id、family
  --versions    每行：name、version、schema id、state、family
  --kind <kind> 打印或导出一个契约
  --all         导出全部注册类型（必须配 --out）
  --out <目录>  输出目录；--kind 缺省打印到 stdout

契约由类型生成，CLI 只落盘，不手写第二份 schema。
退出码：0 成功 / 1 运行失败 / 2 用法错
";

const STORE: &str = "\
用法：atlas store put <文件...>
      atlas store ls [快照 id]
      atlas store show <快照 id>

  put           按契约类型解析后存入；形状不对立即报错，不当普通 blob 收下
  ls            列出快照；给快照 id 时按 key 打印该快照的 bundles
  show <id>     打印快照清单（manifest.json）
  --store <库根> 缺省读 ATLAS_STORE，再缺省 ./atlas-store

store 没有子命令级帮助页：参数以本页为准。
退出码：0 成功 / 1 运行失败 / 2 用法错
";

const TOOL: &str = "\
用法：atlas tool <name> [args...]

  <name>  工具清单的唯一数据表：atlas_runtime/data/py_discipline.json（tables.tools）
          工具模块由 Rust CLI 拉起，自己不解析 argv，也不持有 __main__
  args... 原样交给该工具模块的 main(argv)

退出码：0 成功 / 1 工具报错 / 2 用法错（缺工具名）
";

const DOCTOR: &str = "\
用法：atlas doctor [--json] [--probe] [--out <doctor.json>]

  本机自检：catalog、registry、端口覆盖、plan、shared_plan_run、规则挂载、可用性
  与 atlas capability doctor 是同一条实现，输出逐字段相同
  输出始终是同一份 JSON（--json 为兼容保留，不改变形态）
  --probe 现场把 worker.* 挂到目录克隆上测一次，报 manifest 全量 = native + worker.*
  --out   同时把 JSON 写到文件

等价命令：atlas capability doctor
退出码：0 全部通过 / 1 有检查未通过 / 2 用法错
";

/// 某组的用法文本；不是本模块登记的组返回 `None`。
pub(crate) fn usage(group: &str) -> Option<String> {
    let body = match group {
        "check" => CHECK,
        "consume" => CONSUME,
        "discipline" => DISCIPLINE,
        "ir" => IR,
        "protocol" => PROTOCOL,
        "schema" => SCHEMA,
        "store" => STORE,
        "tool" => TOOL,
        _ => return None,
    };
    Some(compose(group, body))
}

/// `atlas doctor` 的帮助：别名与 `atlas capability doctor` 共用实现。
pub(crate) fn doctor_usage() -> String {
    compose("capability", DOCTOR)
}

/// 组定位行取自登记表；登记表里没有这一组就不加这一行（不编造）。
fn compose(group: &str, body: &str) -> String {
    let mut text = String::from(body.trim_end());
    text.push('\n');
    if let Some(access) = agent_access(group) {
        text.push_str("\nAgent 面：");
        text.push_str(&access);
        text.push('\n');
    }
    text
}

/// `data/command_routes.json` 里该组的 `agent_access` 原文。
fn agent_access(group: &str) -> Option<String> {
    let routes: serde_json::Value =
        serde_json::from_str(crate::agent::task::worker_step::ROUTES).ok()?;
    let access = routes.get("routes")?.get(group)?.get("agent_access")?.as_str()?;
    Some(access.to_string())
}
