"""科学性主张的核验内核：``scientific_claim_binding`` 的执行判定。

catalog（``atlas_runtime/formal/claims_catalog.json``）逐条登记一条主张。本模块把登记项
落成四组可执行判据：

1. Lean 声明：``lean_declaration`` 必须以命名空间全名真实声明在形式化包
   （``ATLAS_FORMAL_ROOT``）的 ``.lean`` 源里，且该模块的 ``.olean`` 编译产物存在；
   完整档（``ATLAS_FORMAL_KERNEL=1``）另用一次 Lean 进程 ``#check`` 全部声明。
2. provenance：``sources`` 的 sha256 对形式化包里的工件逐字节复算；键到工件的映射与
   ``scripts/formal_claims.py`` 的 ``INPUTS`` 同口径。
3. 核验命令：``verify_commands`` 每条命令通过 POSIX ``sh -n`` 语法检查、变量可展开、
   首个 token 是可执行文件、命令里出现的脚本路径在检出里存在。
4. 断言位置：``implementation`` 的 ``path::symbol`` 符号出现在剥掉注释后的代码里
   （Rust 走 ``formula_binding._code`` 并抹掉 ``#[cfg(test)]`` 项，Python 抹 ``#`` 注释）。
5. 声明空间覆盖：``universe`` 从登记来源派生主张集合；``pending`` 不得已有声明，
   ``closed`` 来源不得缺条目；``facts.coverage`` 报 registered / decided / pending。

判定三态：``violation``（可证伪） / ``ok`` / ``undetermined``（环境不提供判定条件）。
``ATLAS_FORMAL_STRICT=1`` 把 undetermined 并入 violations：缺形式化包、缺 Lean 二进制、
变量未设置都属于未判定，不算通过。
"""
from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .formal.claim_identity import LEAN_NAME_PATTERN

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG = "atlas_runtime/formal/claims_catalog.json"

#: catalog ``sources`` 键 -> 形式化包里的工件文件（与 scripts/formal_claims.py:44-49 同口径）。
ARTIFACTS = {
    "map_sha256": "atlas_map.json",
    "ledger_sha256": "conformance_ledger.json",
    "claim_evidence_sha256": "claim_evidence.json",
    "axis_definitions_sha256": "axis_definitions.json",
    "universe_declaration_sha256": "universe_declaration.json",
}

#: Lean 编译产物根（相对形式化包）。
OLEAN_DIR = ".lake/build/lib/lean"

_NAMESPACE = re.compile(r"^\s*namespace\s+(" + LEAN_NAME_PATTERN + r")\s*$")
_SECTION = re.compile(r"^\s*(?:noncomputable\s+)?section(?:\s+" + LEAN_NAME_PATTERN + r")?\s*$")
_END = re.compile(r"^\s*end(?:\s+" + LEAN_NAME_PATTERN + r")?\s*$")
_DECLARATION = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*"
    r"(?:private\s+|protected\s+|noncomputable\s+|partial\s+|unsafe\s+|scoped\s+)*"
    r"(?:theorem|lemma)\s+(" + LEAN_NAME_PATTERN + r")"
)
_SYMBOL_SPLIT = re.compile(r"::|\.")
_EXPAND = re.compile(r"\$(?:{([A-Za-z_][A-Za-z0-9_]*)}|([A-Za-z_][A-Za-z0-9_]*))")
_SCRIPT_SUFFIXES = (".py", ".sh")

#: 探测自检用的核心声明：它不被接受就说明 Lean 探测本身没跑起来。
CONTROL_DECLARATION = "Nat.add"

#: ``#check @name`` 的输出形态随声明有无隐式参数而变：有隐式参数时打印
#: ``@name :``，没有时打印 ``name :``；两种都算被接受。
_CHECKED = re.compile(r"^@?(" + LEAN_NAME_PATTERN + r")\s*:")


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _violation(rule: Dict[str, Any], target: str, detail: str) -> Dict[str, str]:
    return {"rule": rule["id"], "file": target, "detail": detail}


def formal_package() -> Optional[Path]:
    """``ATLAS_FORMAL_ROOT`` 给出的形式化包根；未设置返回 None。"""
    raw = os.environ.get("ATLAS_FORMAL_ROOT", "").strip()
    return Path(raw) if raw else None


def _flag(name: str) -> bool:
    value = os.environ.get(name, "").strip().lower()
    return value not in ("", "0", "false", "no")


def strict() -> bool:
    return _flag("ATLAS_FORMAL_STRICT")


def kernel_enabled() -> bool:
    return _flag("ATLAS_FORMAL_KERNEL")


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


def _module_of(relative: str) -> str:
    return relative[:-5].replace("/", ".")


def lean_declarations(package: Path) -> Dict[str, List[Dict[str, Any]]]:
    """形式化包 ``Atlas/**/*.lean`` 的声明索引：命名空间全名 -> [{file, line, module}]。

    命名空间按 ``namespace`` / ``section`` / ``end`` 的配对维护栈；声明名加当前命名空间前缀
    就是 Lean 里的引用名，``private`` 声明也入索引。
    """
    index: Dict[str, List[Dict[str, Any]]] = {}
    base = package / "Atlas"
    if not base.is_dir():
        return index
    for path in sorted(base.rglob("*.lean")):
        if ".lake" in path.parts:
            continue
        relative = path.relative_to(package).as_posix()
        module = _module_of(relative)
        scope: List[str] = []
        for number, line in enumerate(_text(path).splitlines(), 1):
            namespace = _NAMESPACE.match(line)
            if namespace:
                scope.append(namespace.group(1))
                continue
            if _SECTION.match(line):
                scope.append("")
                continue
            if _END.match(line):
                if scope:
                    scope.pop()
                continue
            declaration = _DECLARATION.match(line)
            if not declaration:
                continue
            prefix = ".".join(part for part in scope if part)
            short = declaration.group(1)
            name = prefix + "." + short if prefix else short
            index.setdefault(name, []).append(
                {"file": relative, "line": number, "module": module})
    return index


def _olean(package: Path, module: str) -> Path:
    return package / OLEAN_DIR / (module.replace(".", "/") + ".olean")


def verified_claims(document: Dict[str, Any]) -> List[Dict[str, Any]]:
    """``counts_as_verified`` 为真的主张：这些主张的 Lean 判定必须执行。"""
    statuses = {row.get("id"): row for row in document.get("statuses") or []}
    selected = []
    for claim in document.get("claims") or []:
        status = statuses.get(claim.get("status")) or {}
        if claim.get("counts_as_verified") or status.get("counts_as_verified"):
            selected.append(claim)
    return selected


def declarations_verdict(rule: Dict[str, Any], document: Dict[str, Any],
                         package: Optional[Path],
                         index: Dict[str, List[Dict[str, Any]]]
                         ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], Dict[str, Any]]:
    """逐条判 Lean 声明的存在性与编译产物。"""
    target = rule.get("catalog") or DEFAULT_CATALOG
    verified = verified_claims(document)
    violations: List[Dict[str, str]] = []
    undetermined: List[Dict[str, str]] = []
    facts: Dict[str, Any] = {"checked": len(verified), "found": 0, "missing": []}
    if package is None:
        undetermined.append(_violation(
            rule, target,
            "Lean 声明未判定：ATLAS_FORMAL_ROOT 未设置（%d 条 counts_as_verified 主张）"
            % len(verified)))
        return violations, undetermined, facts
    for claim in verified:
        name = claim.get("lean_declaration")
        if not isinstance(name, str) or not name.strip():
            continue
        hits = index.get(name) or []
        if not hits:
            facts["missing"].append(name)
            violations.append(_violation(
                rule, target,
                "主张 %r 的 Lean 声明 %r 在形式化包里没有声明（%d 个 .lean 文件已索引）"
                % (claim.get("id"), name, len(index))))
            continue
        facts["found"] += 1
        first = hits[0]
        artifact = _olean(package, first["module"])
        if not artifact.is_file():
            violations.append(_violation(
                rule, first["file"],
                "主张 %r 的声明 %r 没有编译产物 %s（Lean 内核无法加载）"
                % (claim.get("id"), name,
                   artifact.relative_to(package).as_posix())))
    return violations, undetermined, facts


def provenance_verdict(rule: Dict[str, Any], document: Dict[str, Any],
                       package: Optional[Path]
                       ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], Dict[str, Any]]:
    """``sources`` 的 sha256 对形式化包工件逐字节复算。"""
    target = rule.get("catalog") or DEFAULT_CATALOG
    sources = document.get("sources") or {}
    violations: List[Dict[str, str]] = []
    undetermined: List[Dict[str, str]] = []
    facts: Dict[str, Any] = {"status": "undetermined", "artifacts": {}}
    if package is None:
        undetermined.append(_violation(
            rule, target,
            "provenance 未判定：ATLAS_FORMAL_ROOT 未设置，sources 的摘要无从复算"))
        return violations, undetermined, facts
    if not package.is_dir():
        violations.append(_violation(
            rule, target, "ATLAS_FORMAL_ROOT 指向的形式化包不存在：%r" % str(package)))
        facts["status"] = "violation"
        return violations, undetermined, facts
    complete = True
    for key, name in ARTIFACTS.items():
        recorded = sources.get(key)
        artifact = package / name
        if not artifact.is_file():
            violations.append(_violation(
                rule, name, "形式化包里缺工件 %r：provenance %r 无从复算" % (name, key)))
            facts["artifacts"][key] = "missing"
            complete = False
            continue
        actual = digest(artifact)
        facts["artifacts"][key] = actual
        if isinstance(recorded, str) and actual != recorded:
            violations.append(_violation(
                rule, name,
                "provenance %r 与 %s 字节复算不一致：登记 %r，实算 %r"
                % (key, name, recorded, actual)))
            complete = False
    facts["status"] = "ok" if complete else "violation"
    return violations, undetermined, facts


def _expand(command: str, environ: Dict[str, str]) -> Tuple[str, List[str]]:
    missing: List[str] = []

    def replace(match: "re.Match[str]") -> str:
        name = match.group(1) or match.group(2)
        value = environ.get(name)
        if value is None and name == "ATLAS_PYTHON":
            value = sys.executable
        if value is None:
            missing.append(name)
            return match.group(0)
        return value

    return _EXPAND.sub(replace, command), missing


def _shell_syntax(command: str) -> Optional[str]:
    """POSIX 语法检查：返回 None 表示通过，字符串是失败原因。"""
    shell = shutil.which("sh")
    if shell is None:
        return "PATH 上找不到 sh（POSIX 语法无从检查）"
    try:
        process = subprocess.run([shell, "-n", "-c", command],
                                 capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as error:
        return "sh -n 检查未能完成：%s" % error
    if process.returncode != 0:
        return (process.stderr or "sh -n 退出码 %d" % process.returncode).strip()
    return None


def _executable_verdict(token: str, root: Path) -> Optional[str]:
    """首个 token 是否是 PATH 上或检出里的可执行文件；返回失败原因。"""
    if "/" in token or "\\" in token:
        candidate = Path(token)
        if not candidate.is_absolute():
            candidate = root / token
        if not candidate.is_file():
            return "可执行文件不存在：%r" % token
        if not os.access(str(candidate), os.X_OK):
            return "可执行文件没有执行位：%r" % token
        return None
    if shutil.which(token) is None:
        return "命令 %r 不在 PATH 上" % token
    return None


def command_verdict(rule: Dict[str, Any], document: Dict[str, Any], root: Path
                    ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], Dict[str, Any]]:
    """``verify_commands`` 登记处每条命令的静态可执行性。"""
    target = rule.get("catalog") or DEFAULT_CATALOG
    registry = document.get("verify_commands") or {}
    violations: List[Dict[str, str]] = []
    undetermined: List[Dict[str, str]] = []
    facts: Dict[str, Any] = {}
    for key in sorted(registry):
        command = registry[key] or ""
        expanded, missing = _expand(command, dict(os.environ))
        facts[key] = {"command": command}
        if missing:
            facts[key]["status"] = "undetermined"
            undetermined.append(_violation(
                rule, target,
                "核验命令 %r 的可执行性未判定：变量未设置 %s"
                % (key, ", ".join(sorted(set(missing))))))
            continue
        syntax = _shell_syntax(expanded)
        if syntax:
            facts[key]["status"] = "violation"
            violations.append(_violation(
                rule, target,
                "核验命令 %r 不是合法 POSIX 命令串：%s" % (key, syntax)))
            continue
        tokens = shlex.split(expanded)
        if not tokens:
            facts[key]["status"] = "violation"
            violations.append(_violation(
                rule, target, "核验命令 %r 展开后为空" % key))
            continue
        reason = _executable_verdict(tokens[0], root)
        if reason:
            facts[key]["status"] = "violation"
            violations.append(_violation(
                rule, target, "核验命令 %r 不可执行：%s" % (key, reason)))
            continue
        script_failures = []
        for token in tokens[1:]:
            if not token.endswith(_SCRIPT_SUFFIXES):
                continue
            candidate = Path(token)
            if not candidate.is_absolute():
                candidate = root / token
            if not candidate.is_file():
                script_failures.append(token)
        if script_failures:
            facts[key]["status"] = "violation"
            violations.append(_violation(
                rule, target,
                "核验命令 %r 引用的脚本不存在：%s"
                % (key, ", ".join(script_failures))))
            continue
        facts[key]["status"] = "ok"
    return violations, undetermined, facts


def _mentions(text: str, needle: str) -> bool:
    return re.search(r"(?<![0-9A-Za-z_])" + re.escape(needle) + r"(?![0-9A-Za-z_])", text) is not None


def python_code(text: str) -> str:
    """把 Python 源码里的 ``#`` 注释替换成空格，字符串字面量与偏移保持原样。"""
    out = list(text)
    index = 0
    length = len(text)
    state = ""
    while index < length:
        char = text[index]
        if state == "#":
            if char == "\n":
                state = ""
            else:
                out[index] = " "
            index += 1
            continue
        if state in ("'''", '\"\"\"'):
            if text.startswith(state, index):
                index += 3
                state = ""
                continue
            if char == "\\":
                index += 2
                continue
            index += 1
            continue
        if state in ("'", '\"'):
            if char == "\\":
                index += 2
                continue
            if char == state:
                state = ""
            index += 1
            continue
        if char == "#":
            state = "#"
            out[index] = " "
        elif char in "'\"":
            if text.startswith(char * 3, index):
                state = char * 3
                index += 3
                continue
            state = char
        index += 1
    return "".join(out)


def code_of(path: Path, text: str) -> str:
    """生产源码的代码面：Rust 剥注释并抹掉 ``#[cfg(test)]`` 项，Python 剥 ``#`` 注释。"""
    if path.suffix == ".rs":
        from . import formula_binding

        return formula_binding._blank_test_items(formula_binding._code(text))
    if path.suffix == ".py":
        return python_code(text)
    return text


def symbol_verdict(rule: Dict[str, Any], document: Dict[str, Any], root: Path
                   ) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """``implementation`` 的符号必须出现在代码里：只在注释/测试项里出现即红。"""
    violations: List[Dict[str, str]] = []
    facts: Dict[str, Any] = {"checked": 0, "comment_only": 0}
    exclude = rule.get("site_exclude") or []
    for claim in document.get("claims") or []:
        site = claim.get("implementation") or ""
        path_part, separator, symbol = site.partition("::")
        if not separator or not path_part.strip() or not symbol.strip():
            continue
        if any(part in exclude for part in path_part.split("/")):
            continue
        target = root.joinpath(path_part)
        if not target.is_file():
            continue
        facts["checked"] += 1
        text = _text(target)
        code = code_of(target, text)
        if not code.strip():
            continue
        comment_only = [segment for segment in _SYMBOL_SPLIT.split(symbol)
                        if segment and _mentions(text, segment)
                        and not _mentions(code, segment)]
        if comment_only:
            facts["comment_only"] += 1
            violations.append(_violation(
                rule, path_part,
                "主张 %r 的断言符号 %s 只出现在注释或测试项里"
                % (claim.get("id"), ", ".join(comment_only))))
    return violations, facts


def kernel_probe(package: Path, names: Sequence[str], lean: str,
                 timeout: float) -> Dict[str, Any]:
    """一次 Lean 进程 ``#check`` 全部声明；返回逐条缺失与实测耗时。"""
    if not names:
        return {"status": "ok", "elapsed": 0.0, "exit": 0, "missing": []}
    body = ["import Atlas", "#check @" + CONTROL_DECLARATION]
    body.extend("#check @" + name for name in names)
    libraries = [package / OLEAN_DIR]
    libraries.extend(sorted(package.glob(".lake/packages/*/.lake/build/lib/lean")))
    environment = dict(os.environ)
    environment["LEAN_PATH"] = os.pathsep.join(str(path) for path in libraries)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="atlas-formal-gate-") as folder:
        probe = Path(folder) / "gate_check.lean"
        probe.write_text("\n".join(body) + "\n", encoding="utf-8")
        try:
            process = subprocess.run([lean, "--root", str(package), str(probe)],
                                     capture_output=True, text=True,
                                     timeout=timeout, env=environment)
        except (OSError, subprocess.TimeoutExpired) as error:
            return {"status": "undetermined", "elapsed": time.monotonic() - started,
                    "missing": list(names), "reason": str(error)}
    elapsed = time.monotonic() - started
    wanted = set(names) | {CONTROL_DECLARATION}
    accepted = set()
    for line in (process.stdout or "").splitlines():
        match = _CHECKED.match(line)
        if match and match.group(1) in wanted:
            accepted.add(match.group(1))
    if CONTROL_DECLARATION not in accepted:
        return {"status": "undetermined", "elapsed": elapsed,
                "exit": process.returncode, "missing": list(names),
                "reason": "Lean 探测自身未通过（#check @%s 未被接受）：%s"
                          % (CONTROL_DECLARATION, (process.stderr or "").strip()[:300])}
    missing = [name for name in names if name not in accepted]
    return {
        "status": "ok" if process.returncode == 0 and not missing else "violation",
        "elapsed": elapsed,
        "exit": process.returncode,
        "missing": missing,
        "stderr": (process.stderr or "").strip()[:500],
    }


def _lean_binary() -> Tuple[Optional[str], Optional[str]]:
    explicit = os.environ.get("ATLAS_LEAN", "").strip()
    candidate = explicit or (shutil.which("lean") or "")
    if not candidate:
        return None, "PATH 上找不到 lean（完整内核档无从执行）"
    if not os.access(candidate, os.X_OK):
        return None, "Lean 二进制没有执行位：%r" % candidate
    try:
        started = subprocess.run([candidate, "--version"], capture_output=True,
                                text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, "Lean 二进制无法启动：%s" % error
    if started.returncode != 0:
        return None, "Lean 二进制启动失败（rc=%d）：%s" % (
            started.returncode, (started.stderr or "").strip()[:200])
    return candidate, None


def decided_claims(document: Dict[str, Any], package: Optional[Path],
                   index: Dict[str, List[Dict[str, Any]]],
                   kernel_facts: Dict[str, Any]) -> int:
    """已判定的主张数：声明命中 + 编译产物存在 + 内核档开启时 #check 接受。

    decided 是 coverage 里唯一依赖环境的数：没有形式化包或内核档未开启时它为 0，完整内核档把全部
    counts_as_verified 主张判成 ok 后它等于 registered。registered 只由数据派生，两者
    因此可以互相独立地对账。
    """
    verified = verified_claims(document)
    if package is None or not kernel_enabled():
        return 0
    status = kernel_facts.get("status")
    missing = set(kernel_facts.get("missing") or [])
    if status not in ("ok", "violation"):
        return 0
    decided = 0
    for claim in verified:
        name = claim.get("lean_declaration")
        if not isinstance(name, str) or not name.strip():
            continue
        hits = index.get(name) or []
        if not hits:
            continue
        artifact = _olean(package, hits[0]["module"])
        if not artifact.is_file():
            continue
        if name in missing:
            continue
        decided += 1
    return decided


def verify_catalog(rule: Dict[str, Any], document: Dict[str, Any],
                   root: Optional[Path] = None) -> Dict[str, Any]:
    """四组判据的完整报告：violations / undetermined / facts。"""
    root = ROOT if root is None else root
    package = formal_package()
    index = lean_declarations(package) if package is not None else {}
    violations: List[Dict[str, str]] = []
    undetermined: List[Dict[str, str]] = []

    found, unresolved, declaration_facts = declarations_verdict(
        rule, document, package, index)
    violations.extend(found)
    undetermined.extend(unresolved)

    recorded, unresolved, provenance_facts = provenance_verdict(rule, document, package)
    violations.extend(recorded)
    undetermined.extend(unresolved)

    rejected, unresolved, command_facts = command_verdict(rule, document, root)
    violations.extend(rejected)
    undetermined.extend(unresolved)

    rejected, symbol_facts = symbol_verdict(rule, document, root)
    violations.extend(rejected)

    stale: List[Dict[str, str]] = []
    if package is not None:
        for claim in verified_claims(document):
            name = claim.get("lean_declaration")
            hits = index.get(name) or [] if isinstance(name, str) else []
            if not hits:
                continue
            source = package / hits[0]["file"]
            artifact = _olean(package, hits[0]["module"])
            if artifact.is_file() and artifact.stat().st_mtime < source.stat().st_mtime:
                stale.append({"claim": claim.get("id"), "source": hits[0]["file"]})
    stale_names = {row["claim"] for row in stale}

    kernel_facts: Dict[str, Any] = {"status": "off", "elapsed": 0.0}
    if kernel_enabled():
        lean, reason = _lean_binary()
        names = [claim.get("lean_declaration") for claim in verified_claims(document)
                 if claim.get("lean_declaration")]
        if package is None or lean is None:
            kernel_facts = {"status": "undetermined", "elapsed": 0.0,
                            "reason": reason or "ATLAS_FORMAL_ROOT 未设置"}
            undetermined.append(_violation(
                rule, rule.get("catalog") or DEFAULT_CATALOG,
                "Lean 内核判定未执行：%s" % (reason or "ATLAS_FORMAL_ROOT 未设置")))
        else:
            timeout = float(os.environ.get("ATLAS_FORMAL_KERNEL_TIMEOUT", "300") or 300)
            kernel_facts = kernel_probe(package, names, lean, timeout)
            if kernel_facts["status"] == "violation":
                missing = list(kernel_facts.get("missing") or [])
                unverifiable = [name for name in missing if name in stale_names]
                if unverifiable and len(unverifiable) == len(missing):
                    kernel_facts = dict(kernel_facts, status="undetermined",
                                        reason="形式化包 .olean 早于源文件")
                    undetermined.append(_violation(
                        rule, rule.get("catalog") or DEFAULT_CATALOG,
                        "Lean 内核判定未执行：形式化包 .olean 早于源文件，%d 条声明无从判定：%s"
                        % (len(unverifiable), ", ".join(unverifiable)[:400])))
                else:
                    violations.append(_violation(
                        rule, rule.get("catalog") or DEFAULT_CATALOG,
                        "Lean 内核不接受声明：%s（exit %r）"
                        % (", ".join(missing) or "#check 失败",
                           kernel_facts.get("exit"))))
    from .formal import universe

    decided = decided_claims(document, package, index, kernel_facts)
    overreach = universe.audit(root,
                               document,
                               index if package is not None else None,
                               decided,
                               kernel_facts.get("status") == "ok")
    violations.extend(_violation(rule, row["file"], row["detail"])
                      for row in overreach["problems"])
    undetermined.extend(_violation(rule, row["file"], row["detail"])
                        for row in overreach["undetermined"])

    facts: Dict[str, Any] = {
        "strict": strict(),
        "formal_package": str(package) if package else None,
        "declarations": dict(declaration_facts, olean_older_than_source=stale),
        "provenance": provenance_facts,
        "commands": command_facts,
        "symbols": symbol_facts,
        "kernel": kernel_facts,
        "coverage": overreach["coverage"],
        "universe": overreach["derived"],
    }
    return {"violations": violations, "undetermined": undetermined, "facts": facts}


def catalog_report(rule: Dict[str, Any], document: Dict[str, Any],
                   root: Optional[Path] = None,
                   facts: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
    """discipline 消费的入口：返回 violation 列表（strict 档把 undetermined 并入）。

    facts 不是 None 时，本次报告的 facts 段并入它：调用方在不起第二次内核探测的前提下
    拿到 coverage 与声明空间派生摘要。
    """
    report = verify_catalog(rule, document, root)
    failures = list(report["violations"])
    if report["facts"].get("strict"):
        failures.extend(report["undetermined"])
    if facts is not None:
        facts.update(report["facts"])
    return failures


def catalog_violations(rule: Dict[str, Any], document: Dict[str, Any],
                       root: Optional[Path] = None) -> List[Dict[str, str]]:
    """catalog_report 的无 facts 形态。"""
    return catalog_report(rule, document, root)
