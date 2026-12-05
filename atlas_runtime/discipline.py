"""Atlas 纪律反向检查引擎（**库模块，不是第二进程入口**）。

规则写在 `discipline/rules.json`，是结构谓词（"某个判据只能有一处实现"、
"事实源声明的值不能出现在生产代码"、"同一 schema id 只能在一个 crate 定义"、
"每个命令组都要登记生产方"），不是抄一份词表进闸。检查器按规则里的
`kind` 动态发现（函数名 `check_<kind>`）：新增纪律 = 加一条规则 + 一个
同名函数，不需要维护名单，也不需要在任何闸里列入豁免。检查器声明 ``facts`` 参数时，
``run()`` 把它回报的事实字段并入报告的 ``facts`` 段。

`atlas discipline` 由 Rust CLI 调用本模块的 `run()` 并统一消费结果——
Python 生产检查结果，CLI 是唯一出口。

**扫描范围是模块，不是单个文件**：声明 `crates/x/src/foo`（或 `crates/x/src/foo.rs`）
表示模块根文件加同名子目录的整棵源码树；目录拆分把代码搬进 `foo/` 时规则照样扫到它，
不会因为搬家而漏判。

**冻结额度台账按文件计**：台账键是**逐文件**的额度——键指向哪个文件，额度就只覆盖那个
文件。模块树里的其它文件（新文件、搬进来的文件）不共享额度，所以「同一模块内 A 文件
修一处、B 文件加一处」这种**等量置换**会被抓到；新文件也不白拿额度。台账键指向的
文件改名或搬走时，额度随模块树走（目录拆分不丢额度），额度总量只减不增。
"""
from __future__ import annotations

import inspect
import json
import re
from collections import Counter

from . import formal_gate
from .formal import claim_identity
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable

ROOT = Path(__file__).resolve().parents[1]
RULES_FILE = ROOT.joinpath("discipline", "rules.json")


def _sources(scope: List[str], exclude: List[str], suffixes: List[str]):
    for rel_dir in scope:
        base = ROOT.joinpath(rel_dir)
        paths = [base] if base.is_file() else (base.rglob("*") if base.is_dir() else [])
        for path in sorted(paths):
            if not path.is_file() or path.suffix not in suffixes:
                continue
            if any(part in exclude for part in path.parts):
                continue
            yield path.relative_to(ROOT).as_posix(), path


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _module_id(declared: str) -> str:
    """把「生产源」声明规范成**模块 id**（模块根路径，去掉 .rs 后缀）。

    声明的是模块，不是单个文件：`crates/x/src/optimizer` 表示
    `crates/x/src/optimizer.rs`（模块根）＋ `crates/x/src/optimizer/**`（同名子目录），
    两者是同一个生产源。目录拆分/搬家不改变判定。
    """
    return declared[:-3] if declared.endswith(".rs") else declared


def _module_files(declared: str, exclude: List[str], suffixes: List[str]) -> List[Any]:
    """生产源模块 → 整棵源码树（模块根文件 + 同名子目录下的全部文件）。

    规则与生成器都按这棵树判，不再把「生产源」钉死在一个文件路径上：
    拆目录只改变文件在树里的位置，不改变「这个模块是哪个生产源」。
    测试 oracle（模块树内的 tests.rs / tests/ 目录）不计入生产源；排除按**模块树内
    相对位置**判定，模块自身所在目录里的同名目录不算（模块自测夹具不是 oracle）。
    """
    module = ROOT.joinpath(_module_id(declared))
    candidates: List[Any] = []
    root_file = module.parent / (module.name + ".rs")
    if root_file.is_file():
        candidates.append((root_file, ""))
    if module.is_dir():
        for path in sorted(module.rglob("*")):
            if path.is_file():
                candidates.append((path, path.relative_to(module).as_posix()))
    files: List[Any] = []
    for path, tail in candidates:
        if path.suffix not in suffixes:
            continue
        parts = tail.split("/")
        if parts[-1] in exclude:
            continue
        if any(part in exclude for part in parts[:-1]):
            continue
        files.append((path.relative_to(ROOT).as_posix(), path))
    return sorted(files)


def _module_text(declared: str, exclude: List[str], suffixes: List[str]) -> str:
    """模块整棵源码树拼成的文本——一个模块就是一个生产源。"""
    return "\n".join(_text(path) for _rel, path in _module_files(declared, exclude, suffixes))


def _ledger_trees(keys: Any) -> Dict[str, List[str]]:
    """台账键 → 模块树：树根 → 这棵树里的台账键。

    台账键是**文件**（`.../foo.rs`）：它自己的额度只覆盖它那个文件；同名子目录
    `.../foo/` 是同一模块的源码树，但额度不自动共享给树里的其它文件。
    """
    trees: Dict[str, List[str]] = {}
    for key in keys:
        trees.setdefault(_module_id(key), []).append(key)
    return trees


def _tree_of(rel: str, trees: Dict[str, List[str]]) -> Optional[str]:
    """命中文件属于哪棵模块树（最长前缀）；不在任何台账模块里就是 None。"""
    owner: Optional[str] = None
    for module in trees:
        if rel == module + ".rs" or rel.startswith(module + "/"):
            if owner is None or len(module) > len(owner):
                owner = module
    return owner


def _released_quota(module: str, keys: List[str], baseline: Dict[str, Any]) -> int:
    """随搬家一起走的额度：台账键指向的文件已经不在树里 ⇒ 它的额度留给这棵模块树。

    目录拆分把 `foo.rs` 搬成 `foo/xxx.rs` 时，键指向的文件消失了，额度跟着模块树走：
    判据不因搬家失效，额度总量也不变（不给新文件白送额度）。
    """
    return sum(int(baseline[key]) for key in keys
               if not ROOT.joinpath(key).is_file())


def _doc_values(doc: Any, dotted: str) -> List[str]:
    cur = doc
    for key in dotted.split("."):
        cur = cur[key]
    found: List[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(cur)
    return found


def _violation(rule: Dict[str, Any], file: str, detail: str) -> Dict[str, str]:
    return {"rule": rule["id"], "file": file, "detail": detail}


def check_single_source_values(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    fact = json.loads(_text(ROOT.joinpath(rule["fact_source"])))
    paths = fact.get("discipline", {}).get("single_source_values", [])
    if not paths:
        return [_violation(rule, rule["fact_source"], "事实源没有声明 single_source_values")]
    values = {value for dotted in paths for value in _doc_values(fact, dotted) if len(value) >= 4}
    offenders = []
    for rel, path in _sources(rule["scope"], rule["exclude"], rule.get("suffixes", [".py", ".rs"])):
        if rel == rule["fact_source"]:
            continue
        text = _text(path)
        for value in sorted(values):
            if value in text:
                offenders.append(_violation(rule, rel, "协议常量值 %r 出现在生产代码" % value))
    return offenders


def check_unique_implementation(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    pattern = re.compile(rule["pattern"])
    owners = [rel for rel, path in _sources(rule["scope"], rule["exclude"], [".py", ".rs"])
              if pattern.search(_text(path))]
    if not owners:
        return [_violation(rule, rule["scope"][0], "判据实现丢失（一处都没有）")]
    if len(owners) > rule["max_files"]:
        return [_violation(rule, ", ".join(owners),
                           "判据出现在 %d 个文件，上限 %d" % (len(owners), rule["max_files"]))]
    return []


def check_unique_skeleton_per_kind(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """按 kind 分组统计骨架装配点；不同 kind 各一份不是重复。"""
    pattern = re.compile(rule["pattern"])
    owners: Dict[str, List[str]] = {}
    for rel, path in _sources(rule["scope"], rule["exclude"], [".py"]):
        for kind in pattern.findall(_text(path)):
            owners.setdefault(kind, []).append(rel)
    return [_violation(rule, ", ".join(sorted(set(files))),
                       "schema kind %r 有 %d 处骨架装配" % (kind, len(files)))
            for kind, files in sorted(owners.items()) if len(set(files)) > 1]


def check_unique_schema_id_definitions(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """只查「同一个 schema id 常量」是否在多个 crate 定义。

    Rust 允许不同 crate 有同名类型（各自命名空间），那不是两套协议；
    真正会漂移的是同一个 `atlas.xxx/N` 身份被两处各自声明。
    """
    pattern = re.compile(
        r"^\s*pub\s+const\s+\w+\s*:\s*&str\s*=\s*\"(atlas\.[a-z0-9_]+/\d+)\"",
        re.MULTILINE)
    owners: Dict[str, set] = {}
    for rel, path in _sources(rule["scope"], rule["exclude"], [".rs"]):
        crate = rel.split("/")[1] if rel.startswith("crates/") else rel
        for schema_id in pattern.findall(_text(path)):
            owners.setdefault(schema_id, set()).add(crate)
    return [_violation(rule, schema_id, "同一 schema id 在多个 crate 定义：%s"
                       % ", ".join(sorted(crates)))
            for schema_id, crates in sorted(owners.items()) if len(crates) > 1]


def check_route_coverage(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    routes = json.loads(_text(ROOT.joinpath(rule["fact_source"])))["routes"]
    branches = set(re.findall(r'^\s*"([a-z][a-z0-9_-]*)"\s*=>',
                              _text(ROOT.joinpath(rule["dispatch_source"])), re.MULTILINE))
    branches.discard("help")
    declared = set(routes)
    offenders = []
    for name in sorted(branches - declared):
        offenders.append(_violation(rule, rule["dispatch_source"], "命令组 %r 未登记生产方" % name))
    for name in sorted(declared - branches):
        offenders.append(_violation(rule, rule["fact_source"], "登记了不存在的命令组 %r" % name))
    for name, row in sorted(routes.items()):
        if not row.get("producer") or not row.get("consumer"):
            offenders.append(_violation(rule, rule["fact_source"],
                                        "%r 缺 producer 或 consumer" % name))
    return offenders


def check_no_silent_fallback(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """静默兜底：冻结额度按**文件**比，模块树里的文件不共享额度。

    台账键是一个**文件**的额度：那个文件里的命中数不得超过它的额度；模块树里的
    其它文件（新文件、搬进来的文件）不共享额度，必须自己入账。于是
    「同一模块内 A 文件修一处、B 文件加一处」这种**等量置换**会被抓到
    （B 文件没有冻结额度 ⇒ 新增违例）。
    拆分不打断判据：台账键指向的文件改名/搬走时，额度随模块树走
    （见 `_released_quota`），目录拆分不丢额度；额度总量只减不增。
    """
    patterns = [re.compile(pattern, re.MULTILINE) for pattern in rule["patterns"]]
    hits: List[Any] = []
    for rel, path in _sources(rule["scope"], rule["exclude"], [".py", ".rs"]):
        for number, line in enumerate(_text(path).splitlines(), 1):
            if any(pattern.search(line) for pattern in patterns):
                hits.append((rel, number, line.strip()))
    baseline_ref = rule.get("baseline")
    if baseline_ref is None:
        return [_violation(rule, "%s:%d" % (rel, number), "静默兜底：%s" % text)
                for rel, number, text in hits]
    # 按**逐文件**的冻结额度比对已有违规基线，只报告超过额度的数量。
    # 台账键绑定到它自己那个文件：额度不与模块树里的其它文件共享，
    # 所以「同模块 A 文件修一处 + B 文件加一处」的等量置换会被抓到。
    # 键指向的文件消失（改名/搬家）⇒ 额度随模块树走，目录拆分不丢额度。
    # 存量按批次减少（修一处计数降一处），新增违例必须红，不得洗成存量。
    baseline_path = Path(baseline_ref)
    if not baseline_path.is_absolute():
        baseline_path = ROOT.joinpath(baseline_ref)
    baseline = json.loads(_text(baseline_path)) if baseline_path.is_file() else {}
    counts: Counter = Counter()
    by_file: Dict[str, List[str]] = {}
    for rel, number, text in hits:
        counts[rel] += 1
        by_file.setdefault(rel, []).append("%s:%d: %s" % (rel, number, text))
    trees = _ledger_trees(baseline.keys())
    offenders = []
    for rel in sorted(counts):
        actual = counts[rel]
        if rel in baseline:
            # 台账里有这个文件：额度就是它自己的额度。
            allowed = int(baseline[rel])
            if actual > allowed:
                offenders.append(_violation(
                    rule, rel,
                    "静默兜底 %d 处超出冻结基线 %d 处（新增违例不得洗成存量）：%s"
                    % (actual, allowed, "; ".join(by_file[rel]))))
            continue
        # 台账里没有这个文件：只有「随搬家一起走的额度」可以兜住它，
        # 其余情况一律算新增违例（新文件不白拿额度）。
        module = _tree_of(rel, trees)
        released = _released_quota(module, trees[module], baseline) if module else 0
        if released <= 0:
            offenders.append(_violation(
                rule, rel,
                "静默兜底 %d 处没有冻结额度（台账里没有这个文件；新文件不白拿额度，"
                "新增违例不得洗成存量）：%s" % (actual, "; ".join(by_file[rel]))))
    # 模块树总额：额度 = 这棵树里台账键之和（键消失也不丢额度），总额超冻即红。
    for module in sorted(trees):
        quota = sum(int(baseline[key]) for key in trees[module])
        inside = sum(count for rel, count in counts.items()
                     if _tree_of(rel, trees) == module)
        if inside > quota:
            offenders.append(_violation(
                rule, module,
                "静默兜底 %d 处超出冻结基线 %d 处（模块树总额超冻，新增违例不得洗成存量）"
                % (inside, quota)))
    return offenders


def check_formula_single_source(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """P0-B §5.1/§5.4：公式执行 operation 的生产路径必须绑定求值器且无影子算式。

    清单（manifest，数据非门 logic）逐迁移批次登记 crate / 生产源 / formula_ids /
    被删影子算式。结构谓词三件：①生产源含求值器绑定标记；②每个 formula_id 在生产源
    必须出现在绑定位置（求值调用实参 / formula_bindings 的值 / 被求值调用引用的常量），
    注释与映射键不算绑定；③被删的同义手写算式不得复现。差分算式只许在测试 oracle，
    故只扫生产源、不扫 tests。清单为空＝没有任何已迁移登记，如实报红（不空转）。
    """
    from . import formula_binding

    manifest_path = ROOT.joinpath(rule["manifest"])
    entries = json.loads(_text(manifest_path)) if manifest_path.is_file() else []
    if not entries:
        return [_violation(rule, rule["manifest"], "公式单一实现清单为空（没有任何已迁移 operation 登记）")]
    exclude = rule.get("exclude", ["tests", "tests.rs"])
    suffixes = rule.get("suffixes", [".rs"])
    offenders: List[Dict[str, str]] = []
    for entry in entries:
        rel = entry["source"]
        # 生产源是**模块**（模块根文件 + 同名子目录的整棵源码树），不是单个文件：
        # 目录拆分不改变判定，代码搬进子目录也不丢绑定。
        files = _module_files(rel, exclude, suffixes)
        if not files:
            offenders.append(_violation(rule, rel, "登记的生产源模块不存在或没有生产源码文件"))
            continue
        texts = [_text(path) for _rel, path in files]
        text = "\n".join(texts)
        marker = entry.get("binding_marker", "library().eval")
        if marker not in text:
            offenders.append(_violation(
                rule, rel, "生产路径缺公式求值器绑定 %r（operation 必须经 formula_id→evaluator）" % marker))
        bound = formula_binding.binding_ids(texts, [marker])
        for formula_id in entry["formula_ids"]:
            if formula_id not in bound:
                offenders.append(_violation(
                    rule, rel,
                    "生产源未在绑定位置引用 formula_id %r（绑定不可解析；注释/note/映射键不算绑定）"
                    % formula_id))
        for shadow in entry.get("shadow_patterns", []):
            if shadow in text:
                offenders.append(_violation(
                    rule, rel, "迁移后仍保留同义手写算式 %r（影子算式必须删除，差分只许在测试 oracle）" % shadow))
    return offenders


def check_execution_manifest_covers_migration(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """P0-B §5.2：公共执行清单必须由迁移台账派生且逐项覆盖。

    判的是**覆盖与解析**，不是清单存在：每个已迁移 crate 都要有条目，生产源与绑定
    标记与台账一致，`operation_ids` 与 `port_bindings` 非空，派生未决项为空。任何
    一项缺失都说明执行面没有真的收敛，不能靠一份大清单冒充。
    """
    migration = json.loads(_text(ROOT.joinpath(rule["migration_manifest"])))
    execution_path = ROOT.joinpath(rule["execution_manifest"])
    if not execution_path.is_file():
        return [_violation(rule, rule["execution_manifest"], "执行清单不存在（必须由源派生）")]
    execution = json.loads(_text(execution_path))
    by_crate = {entry.get("crate"): entry for entry in execution.get("entries", [])}
    offenders: List[Dict[str, str]] = []
    for item in migration:
        crate = item["crate"]
        entry = by_crate.get(crate)
        if entry is None:
            offenders.append(_violation(rule, rule["execution_manifest"],
                                        "%s 已迁移但执行清单没有条目" % crate))
            continue
        if entry.get("source") != item["source"]:
            offenders.append(_violation(rule, crate, "执行清单生产源与迁移台账不一致"))
        expected_marker = item.get("binding_marker", "library().eval")
        if entry.get("binding_marker") != expected_marker:
            offenders.append(_violation(rule, crate, "执行清单绑定标记与迁移台账不一致"))
        if not entry.get("operation_ids"):
            offenders.append(_violation(rule, crate, "执行清单缺 operation_id"))
        if not entry.get("port_bindings"):
            offenders.append(_violation(rule, crate, "执行清单缺端口绑定（公式未被任何量引用）"))
        for note in entry.get("unresolved") or []:
            offenders.append(_violation(rule, crate, "执行清单派生未决：%s" % note))
    return offenders


def check_migrated_source_uses_public_executor(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """P0-B §5.2：已迁移生产源不得保留私有求值四分支映射。"""
    migration = json.loads(_text(ROOT.joinpath(rule["migration_manifest"])))
    patterns = [re.compile(pattern) for pattern in rule["forbidden_patterns"]]
    offenders: List[Dict[str, str]] = []
    exclude = rule.get("exclude", ["tests", "tests.rs"])
    suffixes = rule.get("suffixes", [".rs"])
    for item in migration:
        rel = item["source"]
        # 同上：生产源＝模块根文件 + 同名子目录的整棵源码树。
        if not _module_files(rel, exclude, suffixes):
            offenders.append(_violation(rule, rel, "登记的生产源模块不存在或没有生产源码文件"))
            continue
        text = _module_text(rel, exclude, suffixes)
        for pattern in patterns:
            if pattern.search(text):
                offenders.append(_violation(
                    rule, rel, "已迁移生产源仍含私有执行形态 %r" % pattern.pattern))
    return offenders


def check_no_name_based_gate(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """按名字判能力的结构形态扫描；名单本身不在规则里，模式只认形状。"""
    patterns = [re.compile(pattern, re.MULTILINE) for pattern in rule["patterns"]]
    offenders = []
    for rel, path in _sources(rule["scope"], rule["exclude"], [".py", ".rs"]):
        for number, line in enumerate(_text(path).splitlines(), 1):
            for pattern in patterns:
                if pattern.search(line):
                    offenders.append(_violation(rule, "%s:%d" % (rel, number),
                                                "按名字判能力：%s" % line.strip()))
    return offenders


def check_ir_guard_directory(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """直接调用 IR 保障器的实现来分类文档，不是读一份声明就放行。"""
    from . import ir_guard

    report = ir_guard.guard_directory(ROOT.joinpath(rule["root"]).as_posix())
    return [_violation(rule, row["file"], "; ".join(row["problems"]))
            for row in report["documents"] if row["status"] == "invalid"]


def check_no_exemption_lists(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """测试源码里不得出现「把现状钉死」的常量/名单；模式只认结构，不认具体名字。"""
    patterns = [re.compile(pattern, re.MULTILINE) for pattern in rule["patterns"]]
    offenders = []
    for rel, path in _sources(rule["scope"], rule["exclude"], [".py", ".rs", ".json"]):
        for number, line in enumerate(_text(path).splitlines(), 1):
            for pattern in patterns:
                if pattern.search(line):
                    offenders.append(_violation(rule, "%s:%d" % (rel, number),
                                                "冻结现状的常量/名单：%s" % line.strip()))
                    break
    return offenders


def check_cli_consumers_are_wired(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """CLI 是统一消费方——但判据是**接线**，不是计数。

    旧规则数 ``cli:output`` 的个数、给一个只能下调的 ceiling。那是**虚假纪律**：
    它没有检查统一消费方到底接没接，只是给「现状」发了一张上限许可证。

    现在查两件事（都是结构谓词）：
      1. 每个命令组的 ``consumer`` 必须取自登记处声明的 ``consumer_kinds``；
      2. 声明 ``cli:unified-export`` 的组，CLI 源码里必须**真的**有统一消费调用
         （``consume_value`` / ``emit_consumed``）——声明与实现不能各说各话。
    """
    document = json.loads(_text(ROOT.joinpath(rule["fact_source"])))
    routes = document["routes"]
    kinds = set(document.get("consumer_kinds") or [])
    if not kinds:
        return [_violation(rule, rule["fact_source"], "登记处没有声明 consumer_kinds")]
    offenders: List[Dict[str, str]] = []
    for name, row in sorted(routes.items()):
        consumer = row.get("consumer")
        if consumer not in kinds:
            offenders.append(_violation(rule, rule["fact_source"],
                                        "%r 的 consumer %r 不在声明表 %s 里"
                                        % (name, consumer, sorted(kinds))))
    # 声明走统一消费出口的组，每一组都要在 CLI 源码里留下真实的消费调用。
    # 只查「文件里有没有这个函数」是空转：那等于只要别处接一次，所有声明就都算接了。
    source = _text(ROOT.joinpath(rule["unified_export_source"]))
    call_sites = len(re.findall(r"consume_value\(", source))
    claimed = sorted(name for name, row in routes.items()
                     if row.get("consumer") == "cli:unified-export")
    if len(claimed) > call_sites:
        offenders.append(_violation(
            rule, rule["unified_export_source"],
            "%d 个组声明走统一消费出口，但源码里只有 %d 处 consume_value 调用：%s"
            % (len(claimed), call_sites, ", ".join(claimed))))
    return offenders


def check_gate_rules_have_self_tests(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """每条闸规则都要有「真违规必须被抓」的自测。

    没有自测的规则可能空转：PY-9 曾只扫总入口（atlas_worker.py 里没有 op_*），
    基线为零却无人发现。扫描函数名从闸源码推导，不在这里抄名单。
    """
    defined = set()
    for rel in ("scripts/py_standard_gate.py", "scripts/py_standard_rules_a.py"):
        path = ROOT.joinpath(rel)
        if path.is_file():
            defined.update(re.findall(r"def\s+(scan_py_\d+)\s*\(", _text(path)))
    if not defined:
        return [_violation(rule, "scripts/py_standard_gate.py",
                           "找不到任何 scan_py_* 扫描函数")]
    tests = "".join(_text(path)
                    for _rel, path in _sources(rule["scope"], rule["exclude"], [".py"]))
    # 只查「名字出现过」是**代理检查**：一句注释、一个 import 就能满足它。
    # 要求出现在**调用位置**（`scan_py_<n>(`）——规则有没有被真的驱动起来。
    missing = sorted(fn for fn in defined if ("%s(" % fn) not in tests)
    if missing:
        return [_violation(rule, ", ".join(rule["scope"]),
                           "这些闸规则没有自测**调用**（只提及名字不算）：%s"
                           % ", ".join(missing))]
    return []


def check_refusal_inventory(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """拒绝行为分类账（2026-11-16，误拒率仪表的声明半环）。

    具名 refusal code（`code: detail` 约定）分三类：
    - `missing_fact`：输入缺声明事实（默认类，不入表）；
    - `math_nonidentifiable`：数学不可识别（`declared_non_implementation` 显式登记）；
    - `not_registered`：可实现未实现 = **实现债**（`declared_implementation_debt`
      显式登记，棘轮只减不增）。

    三条判定：
    ① 源里发现的每个 `*_not_registered` code 都必须在 declared_implementation_debt
       里（新实现债不许静默长出来）；
    ② declared_implementation_debt 里的每个 code 都必须仍能在源里找到（修掉即摘牌，
       该表不许留死条目）；
    ③ declared_non_implementation 同理核对存在性。
    实现债率 = |not_registered| / |全部具名 code|，由本规则的扫描结果可直接算出。
    """
    pattern_undetermined = re.compile(
        r'undetermined\(\s*(?:format!\()\s*"([a-z][a-z0-9_]+):')
    pattern_into = re.compile(r'"([a-z][a-z0-9_]+):[^"]*"\.into\(\)')
    found: Counter = Counter()
    details: Dict[str, List[str]] = {}
    for rel, path in _sources(rule.get("scan", ["crates"]),
                              rule.get("exclude", ["tests", "tests.rs", "target",
                                                   "generated", "fixtures"]),
                              [".rs"]):
        for number, line in enumerate(_text(path).splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("//"):
                continue  # 文档注释里的 `undetermined(code)` 提及不算发射点
            for pattern in (pattern_undetermined, pattern_into):
                for match in pattern.finditer(line):
                    code = match.group(1)
                    found[code] += 1
                    details.setdefault(code, []).append("%s:%d" % (rel, number))

    implementation_debt = set(rule.get("declared_implementation_debt", []))
    non_implementation = set(rule.get("declared_non_implementation", []))
    offenders: List[Dict[str, str]] = []

    discovered_debt = {code for code in found if code.endswith("_not_registered")}
    undisclosed = sorted(discovered_debt - implementation_debt)
    if undisclosed:
        offenders.append(_violation(
            rule, ", ".join(details[code][0] for code in undisclosed),
            "发现未登记的实现债拒绝（not_registered 类必须显式入账，不许静默生长）：%s"
            % ", ".join(undisclosed)))
    stale_debt = sorted(implementation_debt - set(found))
    if stale_debt:
        offenders.append(_violation(
            rule, rule.get("id", "refusal_inventory"),
            "实现债台账里有源里已不存在的 code（修掉即摘牌，不许留死条目）：%s"
            % ", ".join(stale_debt)))
    stale_non = sorted(non_implementation - set(found))
    if stale_non:
        offenders.append(_violation(
            rule, rule.get("id", "refusal_inventory"),
            "math_nonidentifiable 台账里有源里已不存在的 code：%s" % ", ".join(stale_non)))

    # 未分类的非后缀 code（既非 missing_fact 惯例也非声明类）不做硬闸——默认归
    # missing_fact，但把数量写进违例外的事实字段由 report 承载（run() 只收违例）。
    return offenders


def check_scientific_claim_binding(rule: Dict[str, Any],
                                   facts: Optional[Dict[str, Any]] = None
                                   ) -> List[Dict[str, str]]:
    """科学性主张的证据：具名 Lean 声明、登记在册的可复跑命令、真实的断言位置。

    声明文件（catalog）逐条登记一条科学主张：Lean 声明名、生产源里的断言位置
    （path::symbol）、承载它的核验方法与命令、证据档与轴归属，以及整表的来源摘要。
    判四件结构事实：

    ① 声明是形式化层的投影：provenance_keys 逐项是互相独立的 sha256 摘要；
    ② 证据是登记在册的机器义务：status 从 statuses 解析且计入已验证、该状态要求的
       字段在条目上齐全、method 是 verify_commands 的键、verify_command 逐字等于
       登记处的一条命令——手写散文与临时命令都不等于登记命令；
    ③ Lean 绑定一对一：lean_declaration 非空、是合法 Lean 标识符、全表不重复；
       id 与声明名的映射由 claim_identity 从登记来源派生，要求规范名逐字一致且全宇宙单射；
    ④ 断言位置真实：path::symbol 的 path 是仓库内的生产源文件，symbol 的每一段都
       以标识符边界出现在该文件里；断言不落在 site_exclude 声明的目录。

    计数逐项对账（counts 与 by_axis）：漏记一条主张即红。

    登记自洽之外，``formal_gate`` 把每条登记项落成可执行判据：Lean 声明真实
    声明在形式化包里且编译产物存在、provenance 摘要对形式化工件逐字节复算、
    核验命令可执行、断言符号出现在剥掉注释的代码里；完整档另起一次 Lean 进程
    ``#check`` 全部声明。环境不提供判定条件时记 undetermined，
    ``ATLAS_FORMAL_STRICT=1`` 把它并入违例。
    """
    catalog = rule["catalog"]
    catalog_path = ROOT.joinpath(catalog)
    if not catalog_path.is_file():
        return [_violation(rule, catalog, "科学主张声明文件不存在")]
    document = json.loads(_text(catalog_path))
    claims = document.get("claims") or []
    if not claims:
        return [_violation(rule, catalog, "声明里没有任何科学主张（空表不得放行）")]

    commands = document.get("verify_commands") or {}
    statuses = {row["id"]: row for row in document.get("statuses") or []}
    axes = {row["id"]: row for row in document.get("axes") or []}
    tiers = {row["id"] for row in document.get("evidence_tiers") or []}
    sources = document.get("sources") or {}
    digest = re.compile(r"^sha256:[0-9a-f]{64}$")
    offenders: List[Dict[str, str]] = []

    keys = list(rule["provenance_keys"])
    digests = [sources.get(key) for key in keys]
    for key, value in zip(keys, digests):
        if not isinstance(value, str) or not digest.match(value):
            offenders.append(_violation(rule, catalog,
                                        "来源摘要 %r 不是 sha256 摘要：%r" % (key, value)))
    if len({value for value in digests if isinstance(value, str)}) != len(keys):
        offenders.append(_violation(rule, catalog,
                                    "来源摘要不是互相独立的输入：%s" % ", ".join(keys)))

    registered = {commands[key] for key in commands}
    bound: Dict[str, str] = {}
    for claim in claims:
        identifier = claim.get("id") or "<missing id>"
        status = statuses.get(claim.get("status"))
        if status is None:
            offenders.append(_violation(rule, catalog,
                                        "主张 %r 的证据状态 %r 未在 statuses 里声明"
                                        % (identifier, claim.get("status"))))
        else:
            if not status.get("counts_as_verified"):
                offenders.append(_violation(rule, catalog,
                                            "主张 %r 的证据状态 %r 不计入已验证"
                                            % (identifier, status["id"])))
            for field in status.get("required_fields") or []:
                value = claim.get(field)
                if not isinstance(value, str) or not value.strip():
                    offenders.append(_violation(rule, catalog,
                                                "主张 %r 缺状态 %r 要求的字段 %r"
                                                % (identifier, status["id"], field)))
        method = claim.get("method")
        if method not in commands:
            offenders.append(_violation(rule, catalog,
                                        "主张 %r 的核验方法 %r 不在 verify_commands 登记处"
                                        % (identifier, method)))
        elif claim.get("verify_command") not in registered:
            offenders.append(_violation(rule, catalog,
                                        "主张 %r 的核验命令不是登记处的命令（逐字比对失败）：%r"
                                        % (identifier, claim.get("verify_command"))))
        lean = claim.get("lean_declaration")
        if not isinstance(lean, str) or not lean.strip():
            offenders.append(_violation(rule, catalog, "主张 %r 没有 Lean 声明绑定" % identifier))
        else:
            if not claim_identity.lean_identifier(lean):
                offenders.append(_violation(rule, catalog,
                                            "主张 %r 的 Lean 声明 %r 不是合法 Lean 标识符"
                                            % (identifier, lean)))
            elif lean in bound:
                offenders.append(_violation(rule, catalog,
                                            "Lean 声明 %r 被两条主张同时引用：%r 与 %r"
                                            % (lean, bound[lean], identifier)))
            else:
                bound[lean] = identifier
        axis = axes.get(claim.get("axis"))
        if axis is None:
            offenders.append(_violation(rule, catalog,
                                        "主张 %r 的轴 %r 未在 axes 里声明"
                                        % (identifier, claim.get("axis"))))
        else:
            tier = claim.get("evidence_tier")
            if tier not in tiers:
                offenders.append(_violation(rule, catalog,
                                            "主张 %r 的证据档 %r 未在 evidence_tiers 里声明"
                                            % (identifier, tier)))
            elif tier not in (axis.get("admissible_tiers") or []):
                offenders.append(_violation(rule, catalog,
                                            "主张 %r 的证据档 %r 不在轴 %r 的可采档位 %s 内"
                                            % (identifier, tier, axis["id"],
                                               axis.get("admissible_tiers"))))
            if method in commands and method not in (axis.get("admissible_methods") or []):
                offenders.append(_violation(rule, catalog,
                                            "主张 %r 的核验方法 %r 不在轴 %r 的可采方法 %s 内"
                                            % (identifier, method, axis["id"],
                                               axis.get("admissible_methods"))))
        site = claim.get("implementation") or ""
        path_part, separator, symbol = site.partition("::")
        if not separator or not path_part.strip() or not symbol.strip():
            offenders.append(_violation(rule, catalog,
                                        "主张 %r 的断言位置 %r 不是 path::symbol 形态"
                                        % (identifier, site)))
        else:
            if any(part in rule["site_exclude"] for part in path_part.split("/")):
                offenders.append(_violation(rule, path_part,
                                            "主张 %r 的断言位置落在测试/夹具目录" % identifier))
            target = ROOT.joinpath(path_part)
            if not target.is_file():
                offenders.append(_violation(rule, path_part,
                                            "主张 %r 的断言位置文件不存在" % identifier))
            else:
                text = _text(target)
                absent = [segment for segment in re.split(r"::|\.", symbol)
                          if segment and not re.search(
                              r"(?<![0-9A-Za-z_])" + re.escape(segment) + r"(?![0-9A-Za-z_])",
                              text)]
                if absent:
                    offenders.append(_violation(rule, path_part,
                                                "主张 %r 断言的符号不在生产源里：%s"
                                                % (identifier, ", ".join(absent))))

    counts = document.get("counts") or {}
    if counts.get("total") != len(claims):
        offenders.append(_violation(rule, catalog,
                                    "counts.total %r 与声明条目数 %d 不一致"
                                    % (counts.get("total"), len(claims))))
    counting = [row["id"] for row in statuses.values() if row.get("counts_as_verified")]
    for status_id in sorted(statuses):
        actual = sum(1 for claim in claims if claim.get("status") == status_id)
        if counts.get(status_id) != actual:
            offenders.append(_violation(rule, catalog,
                                        "counts[%r] %r 与声明里该状态的条目数 %d 不一致"
                                        % (status_id, counts.get(status_id), actual)))
    by_axis = document.get("by_axis") or {}
    if set(by_axis) != set(axes):
        offenders.append(_violation(rule, catalog,
                                    "by_axis 的轴集合 %s 与 axes 声明 %s 不一致"
                                    % (sorted(by_axis), sorted(axes))))
    for axis_id in sorted(axes):
        row = by_axis.get(axis_id) or {}
        inside = [claim for claim in claims if claim.get("axis") == axis_id]
        if row.get("total") != len(inside):
            offenders.append(_violation(rule, catalog,
                                        "by_axis[%r].total %r 与声明里该轴的条目数 %d 不一致"
                                        % (axis_id, row.get("total"), len(inside))))
        counted = sum(1 for claim in inside if claim.get("status") in counting)
        if row.get("verified") != counted:
            offenders.append(_violation(rule, catalog,
                                        "by_axis[%r].verified %r 与声明里该轴的已验证条目数 %d 不一致"
                                        % (axis_id, row.get("verified"), counted)))
    identifiers = {claim.get("id") for claim in claims}
    for entry in document.get("global_exclusions") or []:
        if not str(entry.get("case") or "").strip() or not str(entry.get("reason") or "").strip():
            offenders.append(_violation(rule, catalog, "排除项缺 case 或 reason：%r" % entry))
        if entry.get("case") in identifiers:
            offenders.append(_violation(rule, catalog,
                                        "排除项 %r 与一条科学主张同名：主张不得被排除"
                                        % entry.get("case")))
    offenders.extend(formal_gate.catalog_report(rule, document, ROOT, facts))
    return offenders


def checker_for(kind: str) -> Optional[Callable]:
    """按规则里的 kind 动态发现检查器，不维护名单。"""
    fn = globals().get("check_" + kind)
    return fn if callable(fn) else None


def run() -> Dict[str, Any]:
    document = json.loads(_text(RULES_FILE))
    violations: List[Dict[str, str]] = []
    facts: Dict[str, Any] = {}
    for rule in document["rules"]:
        checker = checker_for(rule["kind"])
        if checker is None:
            violations.append(_violation(rule, RULES_FILE.relative_to(ROOT).as_posix(),
                                         "未知规则类型 %r" % rule["kind"]))
            continue
        if "facts" in inspect.signature(checker).parameters:
            violations.extend(checker(rule, facts))
            continue
        violations.extend(checker(rule))
    return {
        "source": document["source"],
        "rules": [rule["id"] for rule in document["rules"]],
        "violations": violations,
        "facts": facts,
        "ok": not violations,
    }
