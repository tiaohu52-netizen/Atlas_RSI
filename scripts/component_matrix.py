#!/usr/bin/env python3
"""把组件目录、检查规则和 Schema 列表排成 Markdown 表。

事实源是三条 `atlas` 命令的输出，本脚本读它们的落盘结果：

    atlas component catalog --out /tmp/catalog.json
    atlas check --list-rules --json > /tmp/rules.json
    atlas schema --list > /tmp/schemas.txt
    python3 scripts/component_matrix.py \
        /tmp/catalog.json /tmp/rules.json /tmp/schemas.txt \
        work/component-contract-matrix.md "$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M CST')" schemas

`availability`、端口、闸数、确定性/只读来自上面的输出；
`callable` / `dispatchable` / `executable` / `observed` 四列是脚本写死的静态口径列，
不是命令输出。改代码后重跑即可。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

STATIC_STATUS_VALUES = {
    "callable": "yes",
    "dispatchable": "where contract exists",
    "executable": "current operation path",
    "observed": "separate evidence record",
}
STATIC_STATUS_NOTE = (
    "`callable`、`dispatchable`、`executable`、`observed` 四列是**静态口径列**："
    "值由本脚本固定写出，表示四个判定层级的口径，不是命令输出。"
)


def _bool_cell(op: dict, key: str) -> str:
    value = op.get(key)
    if value is True:
        return "是"
    if value is False:
        return "否"
    return "未声明"


def _kind_of(schema: str):
    head = schema.split("/", 1)[0]
    if not head.startswith("atlas.") or "." not in head:
        return None
    return head.split(".", 1)[1]


catalog = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
rules = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
schemas = [line.split("\t") for line in Path(sys.argv[3]).read_text(encoding="utf-8-sig").splitlines()
           if line.strip()]
out_path = Path(sys.argv[4])
now = sys.argv[5]

components = catalog["components"]
rule_by_kind = defaultdict(list)
for r in rules["rules"]:
    rule_by_kind[r["kind"]].append(r)
registered = {}
for kind, sid, layer in schemas:
    registered[kind] = sid

n_ops = sum(len(c["operations"]) for c in components)
n_rules = len(rules["rules"])
layers = json.dumps(rules["layers"], ensure_ascii=False)

L = []
A = L.append
A("# 组件分工矩阵（实测生成）")
A("")
A("> **状态口径**：`callable` 表示统一入口可调用；`dispatchable` 表示存在可形成/接收的派发契约；`executable` 表示当前 operation 路径有实现；`observed` 只表示另有真实对象/真实模型运行证据。`availability=ready` 只覆盖调用/构造层，不自动升级为 `observed` 或 `real_evidence`。")
A("> **列来源**：`availability`、端口、闸数、确定性/只读由下面三条命令输出派生；`callable`、`dispatchable`、`executable`、`observed` 是静态口径列，不是命令输出。")
A("> 本文是 **CLI 实测快照**：`availability`、端口、闸数、确定性/只读来自下面三条 `atlas` 命令的输出，生成时间 %s。" % now)
A("> **不要手改**：除四个静态口径列外，矩阵每个格子都来自命令输出。改代码后重跑即可。")
A("> 唯一来源命令：`atlas component catalog --out <f>`、`atlas check --list-rules --json`、`atlas schema --list`。")
A("> 排版器是 `scripts/component_matrix.py`：它只把上面三条命令的输出排成表，")
A("> 不是事实源（旧版只排版的那份已于 2026-11-05 归档到")
A("> `Atlas/archive/experiment_scripts_20261105/`，本质相同，只是补上了 kind↔契约名的对齐规则）。")
A("")
A("- 组件 %d 个，operation %d 个，注册 schema %d 条，检查规则 %d 条（分层：%s）。"
  % (len(components), n_ops, len(schemas), n_rules, layers))
A("- 顶层 authority：%s" % catalog["authority"])
A("")
A("## 1. 组件清单：权限与不权限")
A("")
A("| 组件 | version | operation 数 | 明确不拥有的权限（non_authorities） |")
A("|---|---|---|---|")
for c in components:
    A("| `%s` | %s | %d | %s |" % (c["id"], c["version"], len(c["operations"]),
                                     "；".join(c["non_authorities"])))
A("")
A("## 2. 组件内部：每个 operation 的端口与状态")
A("")
A("端口只写 schema id，写法为 `名字: schema`；`availability` 直接取目录值，不做乐观解释。`闸` 列表示该输出 kind 是否已有 `atlas check` 规则可校验。")
A(STATIC_STATUS_NOTE)
A("")
for c in components:
    A("")
    A("### `%s`" % c["id"])
    A("")
    A("| operation | availability | callable（静态口径） | dispatchable（静态口径） | executable（静态口径） | observed（静态口径） | 确定性 | 只读 | 输入端口 | 输出端口 | 输出 kind 的闸 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for op in c["operations"]:
        ins = "、".join("`%s: %s`" % (p["name"], p["schema"]) for p in op["inputs"]) or "—"
        outs = "、".join("`%s: %s`" % (p["name"], p["schema"]) for p in [op["output"]])
        kind = _kind_of(op["output"]["schema"])
        n = len(rule_by_kind.get(kind, [])) if kind else 0
        if n:
            gate = "%d 条" % n
        elif kind is None:
            gate = "—（非 atlas schema）"
        else:
            gate = "无"
        A("| `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
          % (op["id"], op["availability"],
             STATIC_STATUS_VALUES["callable"], STATIC_STATUS_VALUES["dispatchable"],
             STATIC_STATUS_VALUES["executable"], STATIC_STATUS_VALUES["observed"],
             _bool_cell(op, "deterministic"), _bool_cell(op, "read_only"),
             ins, outs, gate))
A("")
A("## 3. 组件之间：谁生产、谁消费")
A("")
A("按 schema 聚合的实测数据流。`生产` 列出把该 schema 作为输出的 operation；`消费` 列出把它作为输入的 operation。生产为空表示该端口只能由外部（CLI 参数、后端响应、人工产物）注入——这是入口，不是缺口。")
A("")
A("| schema | kind | 生产 | 消费 |")
A("|---|---|---|---|")
producers = defaultdict(list)
consumers = defaultdict(list)
for c in components:
    for op in c["operations"]:
        producers[op["output"]["schema"]].append(op["id"])
        for p in op["inputs"]:
            consumers[p["schema"]].append(op["id"])
sid_to_kind = {sid: kind for kind, sid in registered.items()}
all_schemas = sorted(set(producers) | set(consumers))
for sid in all_schemas:
    kind_disp = sid_to_kind.get(sid, "未注册")
    prod = "、".join("`%s`" % x for x in sorted(set(producers[sid]))) or "—（外部注入）"
    cons = "、".join("`%s`" % x for x in sorted(set(consumers[sid]))) or "—（终端产物）"
    A("| `%s` | %s | %s | %s |" % (sid, kind_disp, prod, cons))
A("")
A("## 4. 端口 schema 与契约的对应关系")
A("")
A("`atlas schema --list` 是注册表导出的唯一事实来源；`schemas/` 目录是磁盘上存在的契约文件。两者按注册表的 kind 对齐：kind `<kind>` ↔ `atlas.<kind>.schema.json`（文件名用 kind 的下划线形式，不是 schema id 的点形式）。")
A("")
# 磁盘契约文件名取自**注册表的 kind**（下划线），不是 schema id（点）：
# kind `capture_result` -> `atlas.capture_result.schema.json`，
# 而它的 schema id 是 `atlas.capture.result/1`。
disk_ids = {p.name[: -len(".schema.json")]
            for p in Path(sys.argv[6]).glob("*.schema.json")}
missing_on_disk = sorted(kind for kind in registered
                         if ("atlas.%s" % kind) not in disk_ids)
extra_on_disk = sorted(d for d in disk_ids
                       if d[len("atlas."):] not in registered)
A("- 注册表已登记但磁盘缺生成契约（%d 条）。" % len(missing_on_disk))
for sid in missing_on_disk:
    A("  - `%s`" % sid)
A("- 注册表未导出、但磁盘上有契约文件（%d 条）：契约存在，注册表没有对应的 kind 条目，`atlas schema --all` 不会重新生成它。" % len(extra_on_disk))
for sid in extra_on_disk:
    A("  - `%s` → `%s.schema.json`" % (sid, sid))
A("")
A("## 5. 有闸的 kind 与无闸的 kind")
A("")
gated = sorted(rule_by_kind)
ungated = sorted(k for k in registered if k not in rule_by_kind)
A("- 有检查规则的 kind（%d 个）：%s" % (len(gated), "、".join("`%s`" % k for k in gated)))
A("- 已注册但没有任何检查规则的 kind（%d 个）：%s" % (len(ungated), "、".join("`%s`" % k for k in ungated)))
A("")
out_path.write_text("\n".join(L), encoding="utf-8")
print("wrote", out_path, len(L), "lines")
print("missing_on_disk", missing_on_disk)
print("extra_on_disk", extra_on_disk)
print("gated", len(gated), "ungated", len(ungated))
