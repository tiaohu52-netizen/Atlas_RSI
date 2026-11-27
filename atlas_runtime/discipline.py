"""Atlas 纪律反向检查引擎（**库模块，不是第二进程入口**）。

规则写在 `discipline/rules.json`，是结构谓词（"某个判据只能有一处实现"、
"事实源声明的值不能出现在生产代码"、"同一 schema id 只能在一个 crate 定义"、
"每个命令组都要登记生产方"），不是抄一份词表进闸。检查器按规则里的
`kind` 动态发现（函数名 `check_<kind>`）：新增纪律 = 加一条规则 + 一个
同名函数，不需要维护名单，也不需要在任何闸里列入豁免。

`atlas discipline` 由 Rust CLI 调用本模块的 `run()` 并统一消费结果——
Python 生产检查结果，CLI 是唯一出口。
"""
from __future__ import annotations

import json
import re
from collections import Counter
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
    # 按文件比对已有违规基线，只报告超过基线的数量。
    # 存量按批次减少（修一处计数降一处），新增违例（计数升或新文件）必须红，不得洗成存量。
    baseline_path = Path(baseline_ref)
    if not baseline_path.is_absolute():
        baseline_path = ROOT.joinpath(baseline_ref)
    baseline = json.loads(_text(baseline_path)) if baseline_path.is_file() else {}
    counts: Counter = Counter()
    by_file: Dict[str, List[str]] = {}
    for rel, number, text in hits:
        counts[rel] += 1
        by_file.setdefault(rel, []).append("%d: %s" % (number, text))
    offenders = []
    for rel in sorted(counts):
        # 台账里没有这个文件＝没有冻结额度，任何命中都算新增违例（最严方向）。
        allowed = int(baseline[rel]) if rel in baseline else 0
        if counts[rel] > allowed:
            offenders.append(_violation(
                rule, rel,
                "静默兜底 %d 处超出冻结基线 %d 处（新增违例不得洗成存量）：%s"
                % (counts[rel], allowed, "; ".join(by_file[rel]))))
    return offenders


def check_formula_single_source(rule: Dict[str, Any]) -> List[Dict[str, str]]:
    """P0-B §5.1/§5.4：公式执行 operation 的生产路径必须绑定求值器且无影子算式。

    清单（manifest，数据非门 logic）逐迁移批次登记 crate / 生产源 / formula_ids /
    被删影子算式。结构谓词三件：①生产源含求值器绑定标记；②每个 formula_id 在生产源
    被引用（绑定可解析）；③被删的同义手写算式不得复现。差分算式只许在测试 oracle，
    故只扫生产源、不扫 tests。清单为空＝没有任何已迁移登记，如实报红（不空转）。
    """
    manifest_path = ROOT.joinpath(rule["manifest"])
    entries = json.loads(_text(manifest_path)) if manifest_path.is_file() else []
    if not entries:
        return [_violation(rule, rule["manifest"], "公式单一实现清单为空（没有任何已迁移 operation 登记）")]
    offenders: List[Dict[str, str]] = []
    for entry in entries:
        rel = entry["source"]
        path = ROOT.joinpath(rel)
        if not path.is_file():
            offenders.append(_violation(rule, rel, "登记的生产源不存在"))
            continue
        text = _text(path)
        marker = entry.get("binding_marker", "library().eval")
        if marker not in text:
            offenders.append(_violation(
                rule, rel, "生产路径缺公式求值器绑定 %r（operation 必须经 formula_id→evaluator）" % marker))
        for formula_id in entry["formula_ids"]:
            if formula_id not in text:
                offenders.append(_violation(
                    rule, rel, "生产源未引用 formula_id %r（绑定不可解析）" % formula_id))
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
    for item in migration:
        rel = item["source"]
        path = ROOT.joinpath(rel)
        if not path.is_file():
            offenders.append(_violation(rule, rel, "登记的生产源不存在"))
            continue
        text = _text(path)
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


def checker_for(kind: str) -> Optional[Callable]:
    """按规则里的 kind 动态发现检查器，不维护名单。"""
    fn = globals().get("check_" + kind)
    return fn if callable(fn) else None


def run() -> Dict[str, Any]:
    document = json.loads(_text(RULES_FILE))
    violations: List[Dict[str, str]] = []
    for rule in document["rules"]:
        checker = checker_for(rule["kind"])
        if checker is None:
            violations.append(_violation(rule, RULES_FILE.relative_to(ROOT).as_posix(),
                                         "未知规则类型 %r" % rule["kind"]))
            continue
        violations.extend(checker(rule))
    return {
        "source": document["source"],
        "rules": [rule["id"] for rule in document["rules"]],
        "violations": violations,
        "ok": not violations,
    }
