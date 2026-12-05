"""公式登记的批次判据（单一实现）。

一个 .atlas 源文件是一批：批量编译先于分批登记的过渡态因此有明确边界。登记是
单向的：每条已登记主张都必须有已编译且被内核接受的定理；已编译但未登记的行以
计数+名单发布。前缀碰撞不在本模块：它属于声明空间的登记/待办派生。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

#: 公式登记行：一行 formula NAME 是一条主张的单一来源。
FORMULA_ROW = re.compile(r"^formula\s+([A-Za-z_][A-Za-z_0-9]*)", re.M)

#: 公式登记的原子单位：一个 .atlas 源文件是一批。
BATCH_UNIT = "atlas_source_file"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _problem(target: str, detail: str) -> Dict[str, str]:
    return {"file": target, "detail": detail}


def _declared_names(index: Mapping[str, Any]) -> List[str]:
    return sorted(str(name) for name in index)


def formula_batches(root: Path, sources: Sequence[Mapping[str, Any]]
                    ) -> Dict[str, Any]:
    """formula_rows 来源按 .atlas 文件切出的行清单：批次单位的单一实现。"""
    root = Path(root)
    problems: List[Problem] = []
    batches: Dict[str, Dict[str, Any]] = {}
    source_paths: List[str] = []
    namespaces: List[str] = []
    for source in sources:
        if str(source.get("kind") or "") != "formula_rows":
            continue
        relative = str(source.get("path") or "")
        namespace = str(source.get("namespace") or "")
        if relative:
            source_paths.append(relative)
        if namespace and namespace not in namespaces:
            namespaces.append(namespace)
        base = root.joinpath(relative) if relative else root
        if not relative or not base.is_dir():
            problems.append(_problem(relative or "universe", "公式库目录不存在"))
            continue
        if namespace and not namespace.endswith("."):
            problems.append(_problem(relative, "命名空间声明必须以 '.' 结尾：%r" % namespace))
            continue
        declared_unit = str(source.get("batch_unit") or "")
        if declared_unit and declared_unit != BATCH_UNIT:
            problems.append(_problem(relative, "批次单位声明与判据不一致：%r" % declared_unit))
            continue
        for path in sorted(base.rglob("*.atlas")):
            site = path.relative_to(root).as_posix()
            rows = [match.group(1) for match in FORMULA_ROW.finditer(_text(path))]
            if not rows:
                continue
            batch = batches.setdefault(
                site, {"path": site, "namespace": namespace, "rows": []})
            batch["rows"].extend(rows)
    return {
        "sources": source_paths,
        "namespace": namespaces[0] if len(namespaces) == 1 else "",
        "batches": batches,
        "problems": problems,
    }


def formula_scope(root: Path, sources: Sequence[Mapping[str, Any]],
                  registered: Sequence[str],
                  index: Optional[Mapping[str, Any]] = None,
                  accepted: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """公式登记批次：按 .atlas 文件切批，登记必须整批已被内核判定。

    registered 是 catalog 登记为已判定的 Lean 声明全名；index 是形式包声明索引；
    accepted 是本次 Lean 内核 #check 接受的全名集合。判据：

    1. 登记名必须逐字等于某一条 formula 行的命名空间全名；
    2. 一个批次只要有登记，该批全部 formula 行都必须已被内核接受；
    3. 已编译但未登记的行以计数+名单发布，不折叠成 0，也不算错误。
    """
    scanned = formula_batches(root, sources)
    problems: List[Problem] = list(scanned["problems"])
    names = sorted(set(str(name) for name in registered))
    declared_names = set(_declared_names(index)) if index is not None else None
    accepted_names = set(str(name) for name in accepted) if accepted is not None else None
    rows_site: Dict[str, List[str]] = {}
    batches: List[Dict[str, Any]] = []
    for site, batch in sorted(scanned["batches"].items()):
        prefix = str(batch["namespace"])
        rows = [prefix + row for row in batch["rows"]]
        for name in rows:
            rows_site.setdefault(name, []).append(site)
        declared = None if declared_names is None else [n for n in rows if n in declared_names]
        compiled = None if accepted_names is None else [n for n in rows if n in accepted_names]
        in_batch = [name for name in names if name in rows]
        reference = compiled if compiled is not None else declared
        missing = [] if reference is None else [n for n in rows if n not in reference]
        if in_batch and reference is not None and missing:
            reason = "未被 Lean 内核接受" if compiled is not None else "在形式包声明索引里不存在"
            problems.append(_problem(
                site,
                "批次 %s 登记了 %d 条，但该批 %d/%d 条定理%s：%s"
                % (site, len(in_batch), len(missing), len(rows), reason,
                   ", ".join(missing[:6]) + ("..." if len(missing) > 6 else ""))))
        batches.append({
            "path": site,
            "rows": len(rows),
            "declared": None if declared is None else len(declared),
            "compiled": None if compiled is None else len(compiled),
            "registered": len(in_batch),
            "missing": sorted(missing),
        })
    duplicated = sorted(name for name, sites in rows_site.items() if len(sites) > 1)
    if duplicated:
        problems.append(_problem(
            rows_site[duplicated[0]][0],
            "公式名在多个批次里重复：%s" % ", ".join(duplicated[:8])))
    unattached = sorted(name for name in names if name not in rows_site)
    if unattached:
        problems.append(_problem(
            "formula",
            "登记不在任何公式批次里：%s" % ", ".join(unattached[:8])))
    declared_full = sorted(name for name in rows_site
                           if declared_names is not None and name in declared_names)
    compiled_full = sorted(name for name in rows_site
                           if accepted_names is not None and name in accepted_names)
    result: Dict[str, Any] = {
        "batch_unit": BATCH_UNIT,
        "sources": scanned["sources"],
        "namespace": scanned["namespace"],
        "decided": accepted_names is not None,
        "checked": True,
        "batches": batches,
        "registered": {"count": len(names), "names": names},
        "problems": problems,
    }
    if declared_names is not None:
        declared_unregistered = [name for name in declared_full if name not in names]
        result["declared"] = {"count": len(declared_full), "names": declared_full}
        result["declared_unregistered"] = {"count": len(declared_unregistered),
                                           "names": declared_unregistered}
    if accepted_names is not None:
        compiled_unregistered = [name for name in compiled_full if name not in names]
        result["compiled"] = {"count": len(compiled_full), "names": compiled_full}
        result["compiled_unregistered"] = {"count": len(compiled_unregistered),
                                           "names": compiled_unregistered}
    return result


def formula_publication(scope: Mapping[str, Any]) -> Dict[str, Any]:
    """catalog 发布的公式登记事实：结构档只发布 declared（索引存在），不冒充内核判定。"""
    return {
        "batch_unit": scope.get("batch_unit", ""),
        "sources": scope.get("sources", []),
        "namespace": scope.get("namespace", ""),
        "decided": bool(scope.get("decided")),
        "checked": bool(scope.get("checked")),
        "batches": scope.get("batches", []),
        "registered": scope.get("registered", {"count": 0, "names": []}),
        "declared": scope.get("declared"),
        "declared_unregistered": scope.get("declared_unregistered"),
        "problems": scope.get("problems", []),
    }


