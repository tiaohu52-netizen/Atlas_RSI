"""主张身份与 Lean 声明名的映射（**单一实现**）。

``id`` 与 ``lean_declaration`` 是两种语义不同的身份，要求两者逐字相等会把两个
语义绑死：``id`` 是 Python 侧的稳定身份，可追溯到来源（``formula:<name>``、
``curated:<path>:<line>`` 含冒号，永远不是合法 Lean 标识符）；``lean_declaration``
是 Lean 侧的声明名，必须是合法标识符。

映射因此不手写，由**登记来源的数据**派生：

====================  ====================================================
来源 kind             规范声明名
====================  ====================================================
formula_rows          来源声明的 ``namespace`` 加公式行名与证书支柱
rewrite_claims        台账登记的 ``lean_targets``（恰好一条）
catalog               没有外部来源时身份即声明名：``lean_declaration == id``
====================  ====================================================

公式行的证书按支柱命名（``行.typeCert``、``行.typeCertT``、``行.devalCert0``、
``行.devalCertT0``）：生成器对一行只发射其中一支，候选按优先级排列，**规范名是
声明索引里存在的最高优先一支**。没有声明索引时候选全体都是合法成员，逐字判据
退化为成员判据；有索引时（``declared`` 实参）解析出唯一规范名，逐字判据恢复。

两条判据：

1. **函数性**：每条 catalog 主张的 ``lean_declaration`` 等于派生给同一 ``id``
   的规范名（无索引时为候选之一）。来源不再枚举这个 ``id``（公式改名、台账条目
   被删）时规范名退回 ``id`` 自身，悬空登记立刻红。
2. **单射**：kernel 宇宙里不同 ``id`` 不得落到同一个声明名。``formula:Foo``
   与手工登记的同名证书声明是同一份声明，不是两条主张——显式映射不能掩盖
   这种真实冲突。

满射（形式化包里的声明与账单声明按命名空间逐项相等）由
``universe._namespace_problems`` 对账；两条合起来就是 id 与 lean_declaration
的双射。``LEAN_NAME_PATTERN`` 同时被 ``formal_gate`` 的声明索引拼用：索引语法
与合法性判据只有一处。
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

#: Lean 声明名的标识符语法：声明索引与合法性判据共用这一段。
LEAN_NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_.']*"
LEAN_NAME = re.compile("^" + LEAN_NAME_PATTERN + "$")


def lean_identifier(name: Any) -> bool:
    """非空且符合 Lean 标识符语法。"""
    return (isinstance(name, str) and bool(name.strip())
            and bool(LEAN_NAME.match(name)))


def _problem(target: str, detail: str) -> Dict[str, str]:
    return {"file": target, "detail": detail}


def derived_names(derived: Mapping[str, Any]) -> Dict[str, List[str]]:
    """非 catalog 来源枚举出的 id 及其规范声明名候选（空列表 = 没有 Lean 目标）。"""
    catalog = next((name for name, row in (derived.get("sources") or {}).items()
                    if row.get("kind") == "catalog"), "")
    names: Dict[str, List[str]] = {}
    for item in derived.get("kernel") or []:
        if item.get("source") == catalog:
            continue
        names[str(item["id"])] = [str(name)
                                  for name in item.get("declaration_prefixes") or []]
    return names


def _occupy(image: Dict[str, str], problems: List[Dict[str, str]],
             identifier: str, name: str) -> None:
    """登记一条 id -> 声明名；同一名字被第二个 id 占用即单射失败。"""
    previous = image.get(name)
    if previous is not None:
        problems.append(_problem(
            identifier,
            "主张 %r 与 %r 映射到同一个 Lean 声明 %r（id 到声明名必须单射）"
            % (identifier, previous, name)))
        return
    image[name] = identifier


def _resolve(targets: Sequence[str], declared: Optional[Sequence[str]]) -> List[str]:
    """多候选解析：候选按优先级排列，规范名是声明索引里存在的最高优先一支。

    无索引时原样返回候选（成员判据）；有索引时过滤到索引里存在的候选并取第一支，
    无一存在时返回空（由调用方按「候选无一声明」报错）。
    """
    targets = [str(name) for name in targets]
    if declared is None or len(targets) <= 1:
        return list(targets)
    space = set(str(name) for name in declared)
    present = [name for name in targets if name in space]
    return present[:1]


def binding_problems(document: Mapping[str, Any], derived: Mapping[str, Any],
                     declared: Optional[Sequence[str]] = None
                     ) -> List[Dict[str, str]]:
    """映射判据的全部违例：规范名一致 + 全宇宙单射。

    lean_declaration 为空、或来源没有 Lean 目标时，本条不重复报错：空声明由
    rule #16 的「没有 Lean 声明绑定」判，未绑定条目由 coverage.pending_unbound
    事实承载。
    """
    names = derived_names(derived)
    claims = list(document.get("claims") or [])
    claim_ids = {str(claim.get("id") or "") for claim in claims}
    problems: List[Dict[str, str]] = []
    image: Dict[str, str] = {}
    resolved: Dict[str, List[str]] = {}
    for identifier, targets in names.items():
        resolved[identifier] = _resolve(targets, declared)
    for claim in claims:
        identifier = str(claim.get("id") or "")
        lean = claim.get("lean_declaration")
        lean = lean.strip() if isinstance(lean, str) else ""
        original = names.get(identifier)
        expected = resolved.get(identifier, [identifier])
        if original is not None and not original:
            detail = ("主张 %r 的来源没有登记 Lean 目标名：登记为已判定主张必须先有 Lean 目标名"
                      % identifier)
            problems.append(_problem(identifier, detail))
            continue
        if original is not None and len(original) > 1 and not expected:
            detail = ("主张 %r 的来源候选 %s 无一出现在声明索引里：证书流水线必须为该行动射一支"
                      % (identifier, ", ".join(original[:4])))
            problems.append(_problem(identifier, detail))
            continue
        if len(expected) == 1:
            if lean != expected[0]:
                detail = ("主张 %r 的 Lean 声明 %r 与来源派生的规范名 %r 不一致"
                          % (identifier, lean, expected[0]))
                problems.append(_problem(identifier, detail))
        elif lean not in expected:
            detail = ("主张 %r 的 Lean 声明 %r 不在来源派生的候选里：%s"
                      % (identifier, lean, ", ".join(expected[:4])))
            problems.append(_problem(identifier, detail))
        if lean:
            _occupy(image, problems, identifier, lean)
    for identifier, targets in resolved.items():
        if identifier in claim_ids:
            continue
        if not targets:
            continue
        for name in targets:
            if name:
                _occupy(image, problems, identifier, name)
    return problems
