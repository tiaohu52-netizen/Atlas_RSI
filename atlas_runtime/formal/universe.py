"""声明空间的派生：从登记来源枚举每一条科学主张，并算出覆盖事实。

claims_catalog.json 的 universe.sources 逐条声明一个登记来源，kind 决定派生方式：

===============  ==========================================================
kind             派生口径
===============  ==========================================================
catalog          claims 的每一条是一条已判定主张
formula_rows     *.atlas 里每一条 formula NAME 登记行是一条主张
artifact_claims  A 台账 claims 的每一条是一条产物字段主张
rewrite_claims   改写台账 claims 的每一条是一条已登记待入账主张
===============  ==========================================================

U 是上述来源的并集；U_kernel 是 obligation_class 为 kernel 的子集；pending 是
U_kernel 减去 catalog 已登记 id。三条硬约束：

1. pending 条目若在形式化包索引里已有声明，作为「已声明未登记」事实发布（计数+名单），
   不判违例：批量编译先于分批登记是允许的；公式批次由 formula_scope 判原子登记；
2. closed 为真的来源，其 pending 必须为空：批次关闭后不允许再缺条目；
3. registered 只由数据派生，decided 由内核档对账后的判据派生。

同一条主张既被来源枚举又被 catalog 登记时，catalog 是登记而不是第二份来源：id 只
算一条，位置与来源声明名保留；只有两条非 catalog 来源撞同一个 id 才是重复。

判据三态与 formal_gate 同口径：环境不提供形式化包时，声明空间对账记 undetermined，
ATLAS_FORMAL_STRICT=1 由调用方把 undetermined 并入违例。

每条台账站点登记 path:line 与一个在该行逐字出现的 anchor：站点必须真实存在，anchor
必须落在该行上——改写台账不接受无法在检出里定位的条目。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .claim_identity import binding_problems
from .formula_registration import (BATCH_UNIT, FORMULA_ROW, formula_batches,
                                   formula_publication, formula_scope, row_names)

#: 台账站点：path:line。
SITE = re.compile(r"^(?P<path>.+):(?P<line>[1-9][0-9]*)$")
#: JSON Pointer 的转义（~1 是 /，~0 是 ~）。
POINTER_ESCAPE = re.compile(r"~1|~0")

Item = Dict[str, Any]
Problem = Dict[str, str]

#: 发布树里的 catalog 路径与它的来源 id：未声明 universe 段时它是唯一的登记来源。
CATALOG_PATH = "atlas_runtime/formal/claims_catalog.json"
CATALOG_SOURCE = "catalog"

#: 义务类的单实现默认：catalog 可以逐字复述它，但类语义只有这一份。
DEFAULT_CLASSES = (
    {"id": "kernel",
     "requires": ["lean_declaration", "verify_command", "implementation",
                  "evidence_tier", "method"],
     "counts_as_verified": True},
    {"id": "artifact",
     "requires": ["artifact_ref"],
     "ledger": "atlas_runtime/formal/artifact_claims.json",
     "counts_as_verified": False},
)


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _json(path: Path) -> Any:
    return json.loads(_text(path))


def _problem(target: str, detail: str) -> Problem:
    return {"file": target, "detail": detail}


def module_path(root: Path) -> str:
    """本模块在检出里的路径：universe.derivation 必须逐字指向它。"""
    try:
        return Path(__file__).resolve().relative_to(Path(root)).as_posix()
    except ValueError:
        return ""


def declaration_hits(name: str, names: Sequence[str]) -> List[str]:
    """声明名对账：全名逐字相等。

    前缀或词元边界匹配会把 attn 判成 attn_distance_mean 已声明；登记与 pending
    的派生只用这一个全名相等判据，前缀碰撞不会改变任何一条主张的归属。
    """
    return [candidate for candidate in names if candidate == name]


def token_prefix_collisions(names: Sequence[str]) -> List[Tuple[str, str]]:
    """词元边界前缀对的自动派生：b 以 a + "_" 开头。

    名单从名字集合算出，不手抄：任何一批新公式名都重新参与检查。
    """
    ordered = sorted(set(str(name) for name in names))
    return [(short, long) for short in ordered for long in ordered
            if long.startswith(short + "_")]


def _prefix_collision_problems(names: Sequence[str]) -> List[Problem]:
    """前缀碰撞回归判据：全名对账不得把短名命中到长名。

    每一对碰撞都从名字集合自动派生；一旦全名对账被改回前缀匹配，这里会指名报出
    被误命中的碰撞对。
    """
    problems: List[Problem] = []
    for short, long in token_prefix_collisions(names):
        hits = declaration_hits(short, names)
        if long in hits:
            problems.append(_problem(
                short,
                "前缀碰撞 %r / %r 被前缀匹配命中：%r 同时命中 %s"
                % (short, long, short, ", ".join(hits[:4]))))
    return problems


def _pending_declared(derived: Mapping[str, Any], index: Mapping[str, Any]
                      ) -> List[Dict[str, str]]:
    """pending 中已在形式化包声明索引出现的条目：已声明未登记的事实清单。"""
    names = _declared_names(index)
    rows: List[Dict[str, str]] = []
    for item in derived["pending"]:
        for target in item["declaration_prefixes"]:
            hits = declaration_hits(str(target), names)
            if not hits:
                continue
            rows.append({"id": str(item["id"]), "declaration": hits[0],
                         "source": str(item.get("source") or ""),
                         "location": str(item.get("location") or "")})
            break
    return rows


def _catalog_items(root: Path, source: Mapping[str, Any], document: Mapping[str, Any]
                   ) -> Tuple[List[Item], List[Problem]]:
    """catalog 来源：claims 的每一条是一条已判定主张。"""
    items: List[Item] = []
    problems: List[Problem] = []
    for claim in document.get("claims") or []:
        identifier = claim.get("id") or ""
        if not identifier:
            problems.append(_problem(str(source.get("path") or ""), "catalog 条目没有 id"))
            continue
        items.append({
            "id": identifier,
            "source": str(source.get("id") or ""),
            "obligation_class": claim_class(claim),
            "declaration_prefixes": [claim.get("lean_declaration") or identifier],
            "location": claim.get("implementation") or str(source.get("path") or ""),
        })
    return items, problems


def _formula_items(root: Path, source: Mapping[str, Any], document: Mapping[str, Any]
                   ) -> Tuple[List[Item], List[Problem]]:
    """公式行来源：每条 formula NAME 登记行派生一条主张。"""
    relative = str(source.get("path") or "")
    base = Path(root).joinpath(relative)
    if not base.is_dir():
        return [], [_problem(relative, "公式库目录不存在")]
    namespace = str(source.get("namespace") or "")
    items: List[Item] = []
    for path in sorted(base.rglob("*.atlas")):
        site = path.relative_to(root).as_posix()
        text = _text(path)
        for match in FORMULA_ROW.finditer(text):
            name = match.group(1)
            line = text.count("\n", 0, match.start()) + 1
            items.append({
                "id": "formula:" + name,
                "source": str(source.get("id") or ""),
                "obligation_class": "kernel",
                "declaration_prefixes": [namespace + candidate
                                         for candidate in row_names(name)] if namespace else [],
                "location": "%s:%d" % (site, line),
            })
    return items, []


def _ledger_claims(root: Path, relative: str) -> Tuple[List[Mapping[str, Any]], List[Problem]]:
    """台账文件里的 claims 数组；文件或形状不对就是派生问题。"""
    path = Path(root).joinpath(relative)
    if not relative:
        return [], [_problem("universe", "台账来源没有登记 path")]
    if not path.is_file():
        return [], [_problem(relative, "台账文件不存在")]
    document = _json(path)
    if not isinstance(document, Mapping):
        return [], [_problem(relative, "台账不是 JSON 对象")]
    claims = document.get("claims")
    if not isinstance(claims, list):
        return [], [_problem(relative, "台账没有 claims 数组")]
    return claims, []


def _artifact_items(root: Path, source: Mapping[str, Any], document: Mapping[str, Any]
                    ) -> Tuple[List[Item], List[Problem]]:
    """A 台账来源：每条主张指向一个登记产物的字段。"""
    relative = str(source.get("path") or "")
    claims, problems = _ledger_claims(root, relative)
    items: List[Item] = []
    for claim in claims:
        identifier = claim.get("id") or ""
        if not identifier:
            problems.append(_problem(relative, "A 台账条目没有 id"))
            continue
        subject = claim.get("subject") or {}
        items.append({
            "id": identifier,
            "source": str(source.get("id") or ""),
            "obligation_class": "artifact",
            "declaration_prefixes": [],
            "location": str(subject.get("artifact") or relative),
        })
    return items, problems


def _site_problem(root: Path, place: str, anchor: str) -> Optional[str]:
    """站点 path:line 必须存在，anchor 必须逐字落在该行。"""
    match = SITE.match(place or "")
    if not match:
        return "站点不是 path:line 形态：%r" % place
    relative = match.group("path")
    path = Path(root).joinpath(relative)
    if not path.is_file():
        return "站点文件不存在：%s" % relative
    lines = _text(path).splitlines()
    number = int(match.group("line"))
    if number > len(lines):
        return "站点行号 %d 超出 %s 的行数 %d" % (number, relative, len(lines))
    if not anchor:
        return "站点 %s 没有登记 anchor" % place
    if anchor not in lines[number - 1]:
        return "anchor %r 不在 %s 的第 %d 行" % (anchor, relative, number)
    return None


def _rewrite_items(root: Path, source: Mapping[str, Any], document: Mapping[str, Any]
                   ) -> Tuple[List[Item], List[Problem]]:
    """改写台账来源：每条主张登记一个可在检出定位的原站点与 Lean 目标名。"""
    relative = str(source.get("path") or "")
    claims, problems = _ledger_claims(root, relative)
    items: List[Item] = []
    for claim in claims:
        identifier = claim.get("id") or ""
        if not identifier:
            problems.append(_problem(relative, "改写台账条目没有 id"))
            continue
        place = str(claim.get("site") or "")
        defect = _site_problem(root, place, str(claim.get("anchor") or ""))
        if defect:
            problems.append(_problem(relative, "条目 %r 的站点不可定位：%s" % (identifier, defect)))
        targets = claim.get("lean_targets") or []
        items.append({
            "id": identifier,
            "source": str(source.get("id") or ""),
            "obligation_class": claim.get("obligation_class") or "kernel",
            "declaration_prefixes": [str(name) for name in targets],
            "location": place,
        })
    return items, problems


#: kind -> 派生函数；新增来源类型只在这里登记一行。
KINDS = {
    "catalog": _catalog_items,
    "formula_rows": _formula_items,
    "artifact_claims": _artifact_items,
    "rewrite_claims": _rewrite_items,
}


def derive(root: Path, document: Mapping[str, Any]) -> Dict[str, Any]:
    """逐来源派生 U，返回条目、来源描述、派生问题与三个集合。

    未声明 universe 段时，宇宙就是 catalog 自身：claims 的每一条是唯一的登记来源，
    其余来源一条都不存在。声明了段就必须给出 sources 与 derivation，两者逐字对账。
    """
    root = Path(root)
    problems: List[Problem] = []
    block = document.get("universe")
    if block is None:
        sources = [{"id": CATALOG_SOURCE, "kind": "catalog", "path": CATALOG_PATH,
                    "closed": True}]
    else:
        sources = list(block.get("sources") or [])
        if not sources:
            problems.append(_problem("universe", "universe.sources 没有声明任何来源"))
        declared = str(block.get("derivation") or "")
        expected = module_path(root)
        if not declared:
            problems.append(_problem("universe", "universe.derivation 没有声明派生模块"))
        elif expected and declared != expected:
            problems.append(_problem(declared,
                                     "派生模块声明与实现不一致：%r 与 %r"
                                     % (declared, expected)))

    items: List[Item] = []
    described: Dict[str, Dict[str, Any]] = {}
    for source in sources:
        identifier = str(source.get("id") or "")
        kind = str(source.get("kind") or "")
        if not identifier:
            problems.append(_problem("universe", "来源没有 id：%r" % source))
            continue
        handler = KINDS.get(kind)
        if handler is None:
            problems.append(_problem(identifier, "未知的来源类型 %r" % kind))
            continue
        found, trouble = handler(root, source, document)
        items.extend(found)
        problems.extend(trouble)
        if identifier in described:
            problems.append(_problem(identifier, "来源 id 重复：%r" % identifier))
            continue
        described[identifier] = {
            "kind": kind,
            "path": str(source.get("path") or ""),
            "closed": bool(source.get("closed")),
            "namespace": str(source.get("namespace") or ""),
            "count": len(found),
        }

    catalog_source = next((name for name, row in described.items()
                           if row["kind"] == "catalog"), "")
    seen: Dict[str, Item] = {}
    for item in items:
        title = item["id"]
        previous = seen.get(title)
        if previous is None:
            seen[title] = item
            continue
        # catalog 条目是登记而不是第二份来源：同一 id 的枚举条目由它登记，
        # 保留枚举条目的位置与来源声明名；两条非 catalog 来源撞 id 才是重复。
        previous_is_catalog = previous["source"] == catalog_source
        item_is_catalog = item["source"] == catalog_source
        if previous_is_catalog != item_is_catalog:
            seen[title] = item if previous_is_catalog else previous
            continue
        problems.append(_problem(
            str(item.get("location") or "universe"),
            "主张 id 重复：%r（来源 %s 与 %s）"
            % (title, previous["source"], item["source"])))

    kernel = [item for item in seen.values() if item["obligation_class"] == "kernel"]
    artifact = [item for item in seen.values() if item["obligation_class"] == "artifact"]
    # 登记只看 catalog 声明过哪些 id：catalog 条目可能在合并时被枚举条目替换掉，
    # 所以必须从全部 items 取，而不是从合并后的 seen。
    catalog_ids = {item["id"] for item in items if item["source"] == catalog_source}
    registered = [item for item in kernel if item["id"] in catalog_ids]
    registered_ids = {item["id"] for item in registered}
    pending = [item for item in kernel if item["id"] not in registered_ids]
    return {
        "items": items,
        "kernel": kernel,
        "artifact": artifact,
        "registered": registered,
        "pending": pending,
        "unbound": [item for item in pending if not item["declaration_prefixes"]],
        "sources": described,
        "problems": problems,
    }


def coverage(derived: Mapping[str, Any], decided: int) -> Dict[str, int]:
    """coverage 事实：registered 只由数据派生，decided 由内核档派生。"""
    return {
        "registered": len(derived.get("registered") or []),
        "decided": int(decided),
        "pending": len(derived.get("pending") or []),
        "total": len(derived.get("kernel") or []),
        "artifact": len(derived.get("artifact") or []),
        "pending_unbound": len(derived.get("unbound") or []),
    }


def _class_registry(document: Mapping[str, Any]) -> Dict[str, Any]:
    """义务类登记：catalog 声明了就是它的复述，未声明就是单实现默认。"""
    if "obligation_classes" not in document:
        return {row["id"]: row for row in DEFAULT_CLASSES}
    return {str(row.get("id")): row
            for row in document.get("obligation_classes") or []}


def claim_class(claim: Mapping[str, Any]) -> str:
    """主张的义务类：条目的 obligation_class，缺省时由它登记的字段派生。"""
    declared = claim.get("obligation_class")
    if isinstance(declared, str) and declared.strip():
        return declared
    return "artifact" if claim.get("artifact_ref") else "kernel"


def _class_problems(document: Mapping[str, Any], derived: Mapping[str, Any]) -> List[Problem]:
    """每条主张必须属于已声明义务类，且该类 requires 的字段逐个非空。"""
    problems: List[Problem] = []
    classes = _class_registry(document)
    if "obligation_classes" in document and not classes:
        problems.append(_problem("obligation_classes", "obligation_classes 声明为空"))
    sources = set(derived["sources"])
    catalog = next((name for name, row in derived["sources"].items()
                    if row["kind"] == "catalog"), CATALOG_SOURCE)
    for claim in document.get("claims") or []:
        identifier = claim.get("id") or "<missing id>"
        obligation = claim_class(claim)
        if obligation not in classes:
            problems.append(_problem(
                identifier,
                "主张 %r 的义务类 %r 未在 obligation_classes 里声明"
                % (identifier, obligation)))
            continue
        for field in classes[obligation].get("requires") or []:
            value = claim.get(field)
            if not isinstance(value, str) or not value.strip():
                problems.append(_problem(
                    identifier,
                    "主张 %r 属 %r 类但缺该类的必填字段 %r"
                    % (identifier, obligation, field)))
        source = claim.get("source") or catalog
        if source not in sources:
            problems.append(_problem(
                identifier,
                "主张 %r 的派生来源 %r 不在 universe.sources 里" % (identifier, source)))
    return problems


def _resolve_pointer(document: Any, pointer: str) -> Tuple[bool, Any]:
    """JSON Pointer 解析：命中返回 (True, 值)，否则 (False, None)。"""
    if not pointer.startswith("/"):
        return False, None
    current = document
    for token in pointer[1:].split("/"):
        token = POINTER_ESCAPE.sub(lambda match: "/" if match.group(0) == "~1" else "~", token)
        if isinstance(current, Mapping) and token in current:
            current = current[token]
        elif isinstance(current, list) and token.isdigit() and int(token) < len(current):
            current = current[int(token)]
        else:
            return False, None
    return True, current


def _ledger_problems(root: Path, document: Mapping[str, Any]) -> List[Problem]:
    """A 台账：产物存在、pointer 解析到真字段、核验命令已登记、id 与 catalog 不相交。"""
    problems: List[Problem] = []
    artifact = _class_registry(document).get("artifact") or {}
    relative = str(artifact.get("ledger") or "")
    if not relative:
        return problems
    claims, trouble = _ledger_claims(root, relative)
    problems.extend(trouble)
    commands = set((document.get("verify_commands") or {}).values())
    catalog_ids = {claim.get("id") for claim in document.get("claims") or []}
    for claim in claims:
        identifier = claim.get("id") or "<missing id>"
        if identifier in catalog_ids:
            problems.append(_problem(relative, "A 台账条目 %r 与 catalog 主张同名" % identifier))
        subject = claim.get("subject") or {}
        place = str(subject.get("artifact") or "")
        target = Path(root).joinpath(place)
        if not place or not target.is_file():
            problems.append(_problem(relative, "A 台账条目 %r 的产物 %r 不存在" % (identifier, place)))
        else:
            found, _value = _resolve_pointer(_json(target), str(subject.get("pointer") or ""))
            if not found:
                problems.append(_problem(
                    place,
                    "A 台账条目 %r 的 pointer %r 解析不到字段"
                    % (identifier, subject.get("pointer"))))
        check = claim.get("check") or {}
        if check.get("command") not in commands:
            problems.append(_problem(
                relative, "A 台账条目 %r 的核验命令不在 verify_commands 登记处" % identifier))
    ledger_ids = {claim.get("id") for claim in claims}
    for claim in document.get("claims") or []:
        if claim.get("obligation_class") != "artifact":
            continue
        reference = claim.get("artifact_ref")
        if reference not in ledger_ids:
            problems.append(_problem(
                relative,
                "主张 %r 的 artifact_ref %r 不在 A 台账里" % (claim.get("id"), reference)))
    recorded = document.get("coverage")
    if isinstance(recorded, Mapping) and recorded.get("artifact") != len(claims):
        problems.append(_problem(
            relative,
            "coverage.artifact %r 与 A 台账条数 %d 不一致" % (recorded.get("artifact"), len(claims))))
    return problems


def _closed_problems(derived: Mapping[str, Any]) -> List[Problem]:
    """closed 来源的 pending 必须为空：批次关闭后不允许再缺条目。"""
    problems: List[Problem] = []
    for identifier, row in sorted(derived["sources"].items()):
        if not row["closed"]:
            continue
        inside = [item["id"] for item in derived["pending"] if item["source"] == identifier]
        if not inside:
            continue
        shown = ", ".join(inside[:12]) + ("..." if len(inside) > 12 else "")
        problems.append(_problem(
            row["path"] or identifier,
            "来源 %r 已关闭但仍缺 %d 条主张：%s" % (identifier, len(inside), shown)))
    return problems


def _declared_names(index: Mapping[str, Any]) -> List[str]:
    return sorted(str(name) for name in index)


def _namespace_problems(document: Mapping[str, Any], derived: Mapping[str, Any],
                        index: Mapping[str, Any]) -> List[Problem]:
    """生成命名空间与账单单向绑定：账单声明必须真实存在于包里。

    包内多出的声明不判违例：批量编译先于分批登记时它们是「已声明未登记」的事实，
    由 declared_unclaimed 与 formula_scope 发布；账单声明在包里不存在才是断链。
    """
    names = _declared_names(index)
    bound = [str(claim.get("lean_declaration") or "")
             for claim in document.get("claims") or []]
    problems: List[Problem] = []
    for identifier, row in sorted(derived["sources"].items()):
        prefix = row["namespace"]
        if not prefix:
            continue
        if not prefix.endswith("."):
            problems.append(_problem(
                row["path"] or identifier,
                "命名空间声明必须以 '.' 结尾：%r" % prefix))
            continue
        dangling = sorted(name for name in bound
                          if name.startswith(prefix)
                          and not declaration_hits(name, names))
        if dangling:
            problems.append(_problem(
                row["path"] or identifier,
                "命名空间 %r 的账单声明在包内不存在：%s"
                % (prefix, ", ".join(dangling[:8]) or "无")))
    return problems


def universe_sources(document: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    """universe 段声明的来源清单：catalog 与声明文件共用这一处读取。"""
    block = document.get("universe")
    if isinstance(block, Mapping):
        return list(block.get("sources") or [])
    return []


def _formula_registered(document: Mapping[str, Any],
                        sources: Sequence[Mapping[str, Any]]) -> List[str]:
    """catalog 里登记为已判定的公式主张声明名。"""
    ids = {str(source.get("id") or "") for source in sources
           if str(source.get("kind") or "") == "formula_rows"}
    names: List[str] = []
    for claim in document.get("claims") or []:
        if str(claim.get("source") or "") not in ids:
            continue
        lean = claim.get("lean_declaration")
        if isinstance(lean, str) and lean.strip():
            names.append(lean.strip())
    return sorted(set(names))


def _coverage_problems(document: Mapping[str, Any], facts: Mapping[str, int],
                       kernel_final: bool) -> List[Problem]:
    """登记 coverage 与派生 coverage 对账；decided 只在内核档真正判定时可比。"""
    recorded = document.get("coverage")
    problems: List[Problem] = []
    if not isinstance(recorded, Mapping):
        return problems
    for key in ("registered", "pending", "total", "artifact"):
        if recorded.get(key) != facts[key]:
            problems.append(_problem(
                "coverage",
                "coverage[%r] 登记 %r 与派生 %r 不一致"
                % (key, recorded.get(key), facts[key])))
    if kernel_final and recorded.get("decided") != facts["decided"]:
        problems.append(_problem(
            "coverage",
            "coverage.decided 登记 %r 与内核档实测 %r 不一致"
            % (recorded.get("decided"), facts["decided"])))
    return problems


def audit(root: Path, document: Mapping[str, Any], index: Optional[Mapping[str, Any]],
          decided: int, kernel_final: bool) -> Dict[str, Any]:
    """一次派生加全部覆盖判据：返回 problems / undetermined / coverage / 派生摘要。"""
    root = Path(root)
    derived = derive(root, document)
    problems = list(derived["problems"])
    facts = coverage(derived, decided)
    problems.extend(_class_problems(document, derived))
    problems.extend(_ledger_problems(root, document))
    problems.extend(_closed_problems(derived))
    problems.extend(_coverage_problems(document, facts, kernel_final))
    sources = universe_sources(document)
    formula = formula_scope(root, sources, _formula_registered(document, sources), index)
    declared_index = _declared_names(index) if index is not None else None
    problems.extend(binding_problems(document, derived, declared_index))
    undetermined: List[Problem] = []
    scope: Dict[str, Any] = {
        "pending_declared": None,
        "declared_unclaimed": None,
        "prefix_collisions": None,
        "formula_registration": None,
    }
    if index is None:
        prefixes = len([row for row in derived["sources"].values() if row["namespace"]])
        undetermined.append(_problem(
            "universe",
            "声明空间对账未判定：ATLAS_FORMAL_ROOT 未设置（%d 条 pending 与 %d 个命名空间前缀无从比对"
            % (facts["pending"], prefixes)))
    else:
        names = declared_index
        problems.extend(_namespace_problems(document, derived, index))
        pending_rows = _pending_declared(derived, index)
        scope["pending_declared"] = {
            "count": len(pending_rows),
            "names": [row["declaration"] for row in pending_rows],
        }
        claimed = {str(claim.get("lean_declaration") or "").strip()
                   for claim in document.get("claims") or []}
        declared_space: List[str] = []
        for row in derived["sources"].values():
            prefix = str(row.get("namespace") or "")
            if prefix and prefix.endswith("."):
                declared_space.extend(name for name in names
                                      if name.startswith(prefix))
        stems = [str(stem) for stem in formula.get("registered_stems") or []]
        claimed_rows = [name for name in declared_space
                        if any(name.startswith(stem) for stem in stems)]
        declared_unclaimed = sorted(set(declared_space) - claimed - set(claimed_rows))
        scope["declared_unclaimed"] = {
            "count": len(declared_unclaimed),
            "names": declared_unclaimed,
        }
        collision_names = set(names)
        for item in derived["kernel"]:
            collision_names.update(str(name) for name in item["declaration_prefixes"])
        pairs = token_prefix_collisions(sorted(collision_names))
        scope["prefix_collisions"] = {
            "count": len(pairs),
            "pairs": [list(pair) for pair in pairs],
        }
        problems.extend(_prefix_collision_problems(sorted(collision_names)))
    problems.extend(formula["problems"])
    scope["formula_registration"] = formula_publication(formula)
    return {
        "problems": problems,
        "undetermined": undetermined,
        "coverage": facts,
        "scope": scope,
        "derived": {
            "sources": derived["sources"],
            "kernel": len(derived["kernel"]),
            "artifact": len(derived["artifact"]),
            "pending_unbound": len(derived["unbound"]),
            "scope": scope,
        },
    }
