"""atlas_runtime.doctor -- 结构化自检报告（JSON）。

**这个模块只报告，不裁决**：它把「现在到底有什么、缺什么」写成一份可复核的 JSON，
让调用方（CLI / MCP / 人）自己决定下一步。它不替任何一方做判断，也不把缺失折成
默认值。

报告的六件事：

1. **Worker 解释器**：按与 Rust 侧 ``resolve_python`` 同样的顺序解析（显式 →
   ``ATLAS_PYTHON`` → 发行包 ``python-home`` / 源码工作区 ``.venv`` → PATH），并写清
   **为什么**选它；选不到也说选不到。
2. **已注册适配器**：每个适配器的 ``kinds``、``claims_artifact``、**它自己声明的设备**
   （``declared_devices()``）、以及它有没有声明执行能力。设备能力只读适配器自己的
   声明，不按名字推断。
3. **可前向模型盘点**：**只**扫描调用方给的根目录或 ``ATLAS_MODELS_DIR``；每个候选
   工件给出容器类型（读容器自己说的）与「能否进执行路径」的判定。
4. **设备匹配**：请求设备 vs 适配器声明，换路有理由。
5. **当前缺口**：现场枚举 ``needs_backend`` / ``not_ready`` / ``no_adapter`` /
   ``unavailable`` 的触发点，**按适配器 / 后端维度归并**（不是逐条平铺），并与验收
   债务台账的 ``debt_id`` 交叉引用。
6. **工具链**：PATH 上的工具、工作区解释器、树内已构建 CLI 与 worker 入口的实际状态。

**缺失不折叠**：未声明的设备是 ``null``（未知），不是空集合也不是 ``cpu``；没扫到模型
根目录就说「调用方没给」，不替它猜一个；探不到解释器就说探不到。
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


#: 缺口状态词（**现场枚举**用的四个词；不在这里扩）。
GAP_TOKENS = ("needs_backend", "not_ready", "no_adapter", "unavailable")

#: 源码扫描范围：生产代码（测试与夹具里的同名字样不是运行时触发点）。
SCAN_TREES = ("atlas_runtime", "python")
SCAN_SKIP = ("tests", "fixtures", "data", "generated", "target", "__pycache__")

#: 每个维度最多列出多少个触发点（其余只计数）。
SITE_LIMIT = 5

#: 台账相对仓库根的位置（仓库内相对路径，不写本机绝对路径）。
LEDGER_REL = "discipline/acceptance_debt_active.json"

#: 未闭合条目的 resolution 的写法（缺什么能力 / 补上能走到哪）。
EDGE_PREFIX = "missing edge:"


def _repo_root(root: Optional[Path] = None) -> Path:
    """工作区根：调用方给的，或由路径契约解析；解析不到就用本模块所在的工作区。"""
    if root is not None:
        return Path(root).expanduser().resolve()
    try:
        from . import paths

        return Path(paths.project_root())
    except Exception:
        return Path(__file__).resolve().parents[1]


def _rel(root: Path, path: Path) -> str:
    """仓库内相对路径（POSIX 风格）；仓库外的路径照原样给。"""
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve())).replace(os.sep, "/")
    except (ValueError, OSError):
        return str(path).replace(os.sep, "/")


def _stem(name: str) -> str:
    return name[:-3] if name.endswith(".py") else name


def _dimension(rel: str) -> str:
    """一个仓库相对路径 ⇒ 它所属的适配器 / 后端维度。"""
    parts = [part for part in rel.replace(os.sep, "/").split("/") if part]
    if not parts:
        return ""
    if parts[0] == "atlas_runtime":
        if len(parts) >= 3 and parts[1] == "adapters":
            return "adapter:" + _stem(parts[2])
        if len(parts) >= 3:
            return "runtime:" + "/".join(parts[1:-1]) + "/" + _stem(parts[-1])
        return "runtime:" + _stem(parts[1])
    if parts[0] == "python":
        if len(parts) >= 3:
            return "worker:" + "/".join(parts[1:-1]) + "/" + _stem(parts[-1])
        return "worker:" + _stem(parts[1])
    return "tree:" + parts[0]


# ------------------------------------------------------------------ 解释器
def _workspace_interpreter_names(packaged: bool) -> Tuple[str, ...]:
    """工作区 / 发行包里的解释器候选名（与 Rust 侧同名规则一致）。"""
    if os.name == "nt":
        return ("python.exe",) if packaged else ("Scripts/python.exe",)
    return ("bin/python", "bin/python3")


def _probe_interpreter(command: str) -> Dict[str, Any]:
    """跑一次最小探针：解释器版本与 torch 可用性。探不到就说探不到。"""
    script = ("import sys\n"
              "print('python', sys.version.split()[0])\n"
              "try:\n"
              "    import torch\n"
              "    print('torch', torch.__version__)\n"
              "except Exception as exc:\n"
              "    print('torch-missing', type(exc).__name__, str(exc)[:160])\n")
    try:
        proc = subprocess.run([command, "-c", script], capture_output=True, text=True, timeout=90)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"status": "unreachable", "reason": "%s: %s" % (type(exc).__name__, exc)}
    out: Dict[str, Any] = {"status": "ok" if proc.returncode == 0 else "failed",
                           "returncode": proc.returncode,
                           "python": None, "torch": None, "torch_missing": None,
                           "stderr": proc.stderr.strip()[:400] or None}
    for line in proc.stdout.splitlines():
        parts = line.strip().split(" ", 2)
        if parts[0] == "python" and len(parts) > 1:
            out["python"] = parts[1]
        elif parts[0] == "torch" and len(parts) > 1:
            out["torch"] = parts[1]
        elif parts[0] == "torch-missing":
            out["torch_missing"] = " ".join(parts[1:]) or None
    return out


def resolve_worker_python(*, explicit: Optional[str] = None, root: Optional[Path] = None,
                           environ: Optional[Dict[str, str]] = None,
                           probe: bool = True) -> Dict[str, Any]:
    """解析 Worker 用的解释器，并写清**为什么**是它。

    顺序与 Rust 侧 ``crates/atlas-cli/src/worker/mod.rs`` 的 ``resolve_python`` 一致：
    显式 → ``ATLAS_PYTHON`` → 发行包 ``python-home`` / 源码工作区 ``.venv`` → PATH。
    ``ATLAS_PYTHON`` 指到一个不存在的文件时**照实说**：它仍然是被选中的那个，
    只是文件不存在（不替它换一个解释器）。
    """
    env = dict(os.environ if environ is None else environ)
    base = _repo_root(root)
    packaged = (base / "runtime" / "atlas_runtime" / "__init__.py").is_file()
    home = base / ("python-home" if packaged else ".venv")
    candidates: List[Dict[str, Any]] = []
    if explicit:
        candidates.append({"command": str(explicit), "source": "explicit",
                           "exists": Path(str(explicit)).is_file(),
                           "reason": "调用方显式指定的解释器（最高优先级）"})
    env_python = env.get("ATLAS_PYTHON")
    if env_python:
        candidates.append({"command": str(env_python), "source": "environment",
                           "exists": Path(str(env_python)).is_file(),
                           "reason": "ATLAS_PYTHON 环境变量优先于工作区解释器"})
    workspace_candidates: List[Dict[str, Any]] = []
    for name in _workspace_interpreter_names(packaged):
        candidate = home / name
        workspace_candidates.append({"command": str(candidate),
                                     "source": "packaged" if packaged else "workspace",
                                     "exists": candidate.is_file(),
                                     "reason": ("发行包 python-home 里的解释器" if packaged
                                               else "源码工作区 .venv 里的解释器") + "；优先于 PATH"})
    candidates.extend(workspace_candidates)
    fallback = "python" if os.name == "nt" else "python3"
    found = shutil.which(fallback, path=env.get("PATH"))
    candidates.append({"command": found or fallback, "source": "path", "exists": bool(found),
                       "reason": ("PATH 里有 %s" % fallback) if found
                       else ("PATH 里没有 %s；Worker 需要显式给 ATLAS_PYTHON" % fallback)})
    if explicit or env_python:
        selected = candidates[0]
    else:
        selected = candidates[-1]
        for row in workspace_candidates:
            if row["exists"]:
                selected = row
                break
    out: Dict[str, Any] = {
        "requested": explicit,
        "environment": {"ATLAS_PYTHON": env_python},
        "selected": {"command": selected["command"], "source": selected["source"],
                     "exists": selected["exists"], "reason": selected["reason"]},
        "candidates": candidates,
    }
    if probe:
        out["probe"] = _probe_interpreter(selected["command"])
    return out


# -------------------------------------------------------------------- 适配器
def _declared_devices(adapter: Any) -> Dict[str, Any]:
    """设备能力只读适配器自己的声明；读不到就是 null（未知），不猜。"""
    if adapter is None:
        return {"devices": None, "source": "adapter-not-loadable"}
    from .device import declared_devices

    value = declared_devices(adapter)
    if value is None:
        return {"devices": None, "source": "adapter-declared-none"}
    return {"devices": list(value), "source": "adapter-declared"}


def _module_file(adapter: Any) -> Optional[Path]:
    """适配器实现所在的源文件（用于静态读它自己的 manifest 声明）。"""
    try:
        import importlib.util

        spec = importlib.util.find_spec(type(adapter).__module__)
    except (ImportError, AttributeError, TypeError, ValueError):
        return None
    origin = getattr(spec, "origin", None) if spec is not None else None
    if not origin:
        return None
    return Path(origin)


def _manifest_execution_declared(module_file: Optional[Path]) -> Dict[str, Any]:
    """静态读适配器自己的源码：它有没有声明 manifest 的 execution / capabilities 块。"""
    out: Dict[str, Any] = {"execution": False, "capabilities": False, "source": "static-scan"}
    if module_file is None:
        out["source"] = "module-not-found"
        out["reason"] = "定位不到适配器模块的源文件"
        return out
    try:
        tree = ast.parse(module_file.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError) as exc:
        out["source"] = "unreadable"
        out["reason"] = "%s: %s" % (type(exc).__name__, exc)
        return out
    keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    keys.add(key.value)
    out["execution"] = "execution" in keys
    out["capabilities"] = "capabilities" in keys
    return out


def adapter_report(*, root: Optional[Path] = None) -> Dict[str, Any]:
    """已注册适配器清单：认领条件、设备自述、执行能力声明。"""
    from .adapters import registry

    base = _repo_root(root)
    rows: List[Dict[str, Any]] = []
    for record in registry.available():
        name = str(record.get("name") or "")
        adapter = registry.get(name) if name else None
        detail = (record.get("extensions") or {}).get("adapter") or {}
        declared = _declared_devices(adapter)
        module_file = _module_file(adapter)
        rows.append({"adapter": name,
                     "status": "ready",
                     "kinds": list(detail.get("kinds") or []),
                     "claims_artifact": bool(detail.get("artifact_claim")),
                     "capabilities": list(detail.get("capabilities") or []),
                     "declared_devices": declared["devices"],
                     "declared_devices_source": declared["source"],
                     "manifest_execution_declared": _manifest_execution_declared(module_file),
                     "module": _rel(base, module_file) if module_file else None})
    for record in registry.unavailable():
        rows.append({"adapter": record.adapter,
                     "status": "unavailable",
                     "kinds": list(record.kinds),
                     "claims_artifact": bool(record.artifact_claim),
                     "capabilities": list(record.capabilities),
                     "declared_devices": None,
                     "declared_devices_source": "adapter-not-loadable",
                     "manifest_execution_declared": {"execution": False, "capabilities": False,
                                                    "source": "adapter-not-loadable"},
                     "module": record.module,
                     "error_type": record.error_type,
                     "error": record.error,
                     "reason": record.hint()})
    ready = len([row for row in rows if row["status"] == "ready"])
    return {"adapters": rows, "ready": ready, "unavailable": len(rows) - ready}


# ------------------------------------------------------------------ 模型盘点
def _candidate_artifacts(root: Path, max_depth: int) -> List[Path]:
    """一个根目录下的候选工件（只看容器自己说的，不看文件名）。"""
    from . import weights

    out: List[Path] = []
    for base, dirs, files in os.walk(str(root)):
        depth = len(Path(base).relative_to(root).parts)
        if depth >= max_depth:
            dirs[:] = []
        for name in sorted(files):
            path = Path(base) / name
            try:
                kind = weights.container_kind(str(path))
            except (OSError, ValueError):
                kind = ""
            if kind:
                out.append(path)
    return out


def model_inventory(*, roots: Optional[Sequence[Path]] = None, root: Optional[Path] = None,
                    environ: Optional[Dict[str, str]] = None, probe: bool = False,
                    max_depth: int = 2) -> Dict[str, Any]:
    """可前向模型盘点：**只**扫调用方给的根目录或 ``ATLAS_MODELS_DIR``。"""
    from .adapters import registry

    env = dict(os.environ if environ is None else environ)
    base = _repo_root(root)
    if roots is None:
        raw = env.get("ATLAS_MODELS_DIR")
        roots = [part for part in raw.split(os.pathsep) if part] if raw else []
    roots = [Path(item) for item in roots]
    if not roots:
        return {"status": "no_models_root_declared", "roots": [], "artifacts": [],
                "reason": "调用方没给模型根目录（ATLAS_MODELS_DIR 也没设）⇒ 不替它猜一个"}
    artifacts: List[Dict[str, Any]] = []
    for scan_root in roots:
        if not scan_root.is_dir():
            artifacts.append({"path": str(scan_root), "container": "",
                              "resolution": "", "claimed_by": None,
                              "can_enter_execution_path": False,
                              "reason": "根目录 %s 在本机不存在" % scan_root})
            continue
        for path in _candidate_artifacts(scan_root, max_depth):
            artifacts.append(_describe_artifact(path, scan_root, base, probe))
    return {"status": "scanned",
            "roots": [str(item) for item in roots],
            "artifacts": artifacts,
            "reason": "扫描 %d 个根目录；候选工件 %d 个" % (len(roots), len(artifacts))}


def _describe_artifact(path: Path, scan_root: Path, base: Path, probe: bool) -> Dict[str, Any]:
    """一个候选工件：容器类型 + 能否进执行路径（由适配器自己的声明与注册表判定）。"""
    from . import weights
    from .adapters import registry

    try:
        container = weights.container_kind(str(path))
    except (OSError, ValueError) as exc:
        container = ""
        reason = "读容器头失败：%s: %s" % (type(exc).__name__, exc)
        return {"path": str(path), "relative": _rel(scan_root, path), "container": container,
                "resolution": "", "claimed_by": None, "can_enter_execution_path": False,
                "reason": reason}
    resolution = registry.adapter_for(str(path))
    row: Dict[str, Any] = {"path": str(path), "relative": _rel(scan_root, path),
                            "container": container,
                            "resolution": resolution.status,
                            "claimed_by": resolution.adapter.name if resolution.resolved else None,
                            "declared_capabilities": [],
                            "can_enter_execution_path": False,
                            "reason": resolution.reason}
    if resolution.resolved:
        detail = resolution.adapter.describe()
        capabilities = list(detail.get("capabilities") or [])
        row["declared_capabilities"] = capabilities
        row["declared_forward"] = "forward" in capabilities
        if row["declared_forward"]:
            row["can_enter_execution_path"] = True
            row["execution_readiness"] = "declared_forward"
            row["reason"] = "适配器 %s 自述能力含 forward" % resolution.adapter.name
        else:
            row["execution_readiness"] = "not_declared"
            row["reason"] = ("适配器 %s 自述的能力是 %s；其中没有 forward，"
                             "前向读数能不能拿到要看它装载后的 manifest"
                             % (resolution.adapter.name, capabilities or "（空）"))
        if probe:
            probe_row = _probe_artifact(resolution.adapter, path)
            row["probe"] = probe_row
            if probe_row.get("status") != "loaded":
                row["can_enter_execution_path"] = False
                row["execution_readiness"] = "refused"
                row["reason"] = ("适配器 %s 自述能力含 forward，但实探装载被拒：%s"
                                 % (resolution.adapter.name, probe_row.get("error")))
    elif resolution.unavailable:
        row["execution_readiness"] = "unavailable"
    else:
        row["execution_readiness"] = "unclaimed"
    return row


def _probe_artifact(adapter: Any, path: Path) -> Dict[str, Any]:
    """装载一次候选工件，读它 manifest 里自己声明的执行状态。装不上就照实说。"""
    declared = _declared_devices(adapter)
    devices = declared["devices"]
    device = devices[0] if devices else "cpu"
    try:
        loaded = adapter.load(str(path), device=device)
    except Exception as exc:
        return {"status": "failed", "error_type": type(exc).__name__,
                "error": str(exc)[:300], "device": device}
    manifest = getattr(loaded, "manifest", None) or {}
    return {"status": "loaded", "device": device,
            "manifest_execution": manifest.get("execution"),
            "manifest_capabilities": manifest.get("capabilities")}


# -------------------------------------------------------------------- 设备
def device_report(*, requested: Optional[str] = None, root: Optional[Path] = None,
                  environ: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """请求设备 vs 适配器声明（换路有理由，不静默）。"""
    from .adapters import registry
    from .device import negotiate_device

    env = dict(os.environ if environ is None else environ)
    want = requested if requested is not None else env.get("ATLAS_DEVICE")
    rows: List[Dict[str, Any]] = []
    for record in registry.available():
        name = str(record.get("name") or "")
        adapter = registry.get(name) if name else None
        if adapter is None:
            continue
        if want:
            _result, note = negotiate_device(adapter, want)
            rows.append({"adapter": name, "requested": want,
                         "declared": note.get("declared"),
                         "selected": note.get("selected"),
                         "status": note.get("status"),
                         "reason": note.get("reason"),
                         "attempts": note.get("attempts") or []})
        else:
            declared = _declared_devices(adapter)
            rows.append({"adapter": name, "requested": None,
                         "declared": declared["devices"],
                         "selected": None, "status": "not_requested",
                         "reason": "调用方没给设备（ATLAS_DEVICE 也没设）⇒ 不替它选",
                         "attempts": []})
    return {"requested": want, "adapters": rows,
            "reason": ("按请求设备 %s 与适配器自述比对" % want) if want
            else "没有请求设备：只列适配器自己声明的设备"}


# ---------------------------------------------------------------------- 缺口
def _scan_gap_sources(base: Path) -> Dict[str, Any]:
    """现场枚举缺口状态词的触发点，并按维度归并；读不出的文件记成具名缺口。"""
    totals = {token: 0 for token in GAP_TOKENS}
    dimensions: Dict[str, Dict[str, Any]] = {}
    unreadable: List[Dict[str, str]] = []
    scanned = 0
    sites: List[Dict[str, Any]] = []
    for tree in SCAN_TREES:
        tree_dir = base / tree
        if not tree_dir.is_dir():
            continue
        for path in sorted(tree_dir.rglob("*.py")):
            rel = _rel(base, path)
            if any(part in SCAN_SKIP for part in Path(rel).parts):
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                unreadable.append({"file": rel,
                                   "error": "%s: %s" % (type(exc).__name__, exc)})
                continue
            scanned += 1
            hits: Dict[str, List[Tuple[int, str]]] = {}
            for number, line in enumerate(text.splitlines(), 1):
                for token in GAP_TOKENS:
                    if token in line:
                        hits.setdefault(token, []).append((number, line.strip()[:160]))
                        totals[token] += 1
            if not hits:
                continue
            name = _dimension(rel)
            row = dimensions.setdefault(name, {"dimension": name, "tokens": {}, "files": [],
                                              "sites": []})
            for token, found in hits.items():
                row["tokens"][token] = row["tokens"].get(token, 0) + len(found)
                for number, snippet in found[:SITE_LIMIT]:
                    site = {"file": rel, "line": number, "token": token, "text": snippet}
                    row["sites"].append(site)
                    sites.append(site)
            if rel not in row["files"]:
                row["files"].append(rel)
    ordered = [dimensions[key] for key in sorted(dimensions)]
    return {"totals": totals, "dimensions": ordered, "sites": sites,
            "files_scanned": scanned, "unreadable": unreadable,
            "files_unreadable": len(unreadable)}


def _runtime_gaps(artifacts: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """运行时真的观测到的缺口（依赖坏掉、没人认领、manifest 自报未就绪）。"""
    from .adapters import registry

    rows: List[Dict[str, Any]] = []
    for record in registry.unavailable():
        rows.append({"dimension": "adapter:" + record.adapter, "status": "unavailable",
                     "reason": record.hint(), "source": "registry"})
    for artifact in artifacts:
        status = artifact.get("resolution")
        if status in ("no_adapter", "unavailable"):
            rows.append({"dimension": "artifact:" + str(artifact.get("relative") or artifact.get("path")),
                         "status": status, "reason": artifact.get("reason"), "source": "registry"})
        probe = artifact.get("probe") or {}
        execution = (probe.get("manifest_execution") or {})
        if execution.get("status") == "not_ready":
            rows.append({"dimension": "artifact:" + str(artifact.get("relative") or artifact.get("path")),
                         "status": "not_ready", "reason": execution.get("reason"), "source": "manifest"})
    return rows


def _evidence_files(reference: str) -> List[str]:
    """台账里的证据引用 ⇒ 仓库相对路径列表（分号分隔，可带 :行号 或 ::符号）。"""
    out: List[str] = []
    for raw in str(reference).split(";"):
        candidate = raw.strip().split("::", 1)[0]
        candidate = re.sub(r":\d+(?:-\d+)?$", "", candidate)
        if candidate:
            out.append(candidate)
    return out


def ledger_report(*, root: Optional[Path] = None) -> Dict[str, Any]:
    """验收债务台账的现场读数：条目、未闭合项、每条是否写明了缺口边。"""
    base = _repo_root(root)
    path = base / LEDGER_REL
    if not path.is_file():
        return {"available": False, "path": LEDGER_REL, "entries": [], "unresolved": [],
                "reason": "台账文件不在工作区里"}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"available": False, "path": LEDGER_REL, "entries": [], "unresolved": [],
                "reason": "读台账失败：%s: %s" % (type(exc).__name__, exc)}
    entries: List[Dict[str, Any]] = []
    for entry in doc.get("entries", []):
        resolution = str(entry.get("resolution") or "")
        entries.append({"debt_id": entry.get("debt_id"),
                        "status": entry.get("status"),
                        "owner": entry.get("owner"),
                        "evidence_files": _evidence_files(entry.get("evidence") or ""),
                        "missing_edge": resolution.startswith(EDGE_PREFIX),
                        "reaches": "reaches" in resolution})
    unresolved = [row["debt_id"] for row in entries if row["status"] != "resolved"]
    return {"available": True, "path": LEDGER_REL, "schema": doc.get("schema"),
            "lifecycle": doc.get("lifecycle"), "entry_count": len(entries),
            "unresolved": unresolved, "entries": entries}


def _cross_reference(dimensions: Sequence[Dict[str, Any]],
                     ledger: Dict[str, Any]) -> List[Dict[str, Any]]:
    """缺口维度 ⇒ 台账 debt_id（证据路径命中优先，其次是名字里的家族词命中）。"""
    links: List[Dict[str, Any]] = []
    for dimension in dimensions:
        name = str(dimension.get("dimension") or "")
        family = name.split(":", 1)[1] if ":" in name else name
        refs: List[Dict[str, Any]] = []
        for entry in ledger.get("entries", []):
            match = ""
            for candidate in entry.get("evidence_files") or []:
                if _dimension(candidate) == name:
                    match = "evidence_path"
                    break
            if not match:
                tokens = [part for part in re.split(r"[._]+", str(entry.get("debt_id")))
                          if len(part) >= 4]
                if family in tokens:
                    match = "name_token"
            if match:
                refs.append({"debt_id": entry.get("debt_id"), "status": entry.get("status"),
                             "owner": entry.get("owner"), "match": match})
        if refs:
            links.append({"dimension": name, "debt_ids": refs})
    return links


def gap_report(*, root: Optional[Path] = None,
               artifacts: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """当前缺口清单：现场枚举 + 按维度归并 + 与台账交叉引用。"""
    base = _repo_root(root)
    scan = _scan_gap_sources(base)
    ledger = ledger_report(root=base)
    runtime = _runtime_gaps(artifacts or [])
    return {"scope": {"trees": list(SCAN_TREES), "excluded": list(SCAN_SKIP),
                      "files_scanned": scan["files_scanned"],
                      "files_unreadable": scan["files_unreadable"]},
            "totals": scan["totals"],
            "unreadable": scan["unreadable"],
            "site_total": len(scan["sites"]),
            "dimensions": scan["dimensions"],
            "sites": scan["sites"],
            "runtime": runtime,
            "cross_reference": _cross_reference(scan["dimensions"], ledger),
            "ledger": ledger}


# -------------------------------------------------------------------- 工具链
def toolchain_report(*, root: Optional[Path] = None,
                     environ: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """PATH 上的工具、工作区解释器、树内已构建 CLI 与 worker 入口。"""
    base = _repo_root(root)
    env = dict(os.environ if environ is None else environ)
    search_path = env.get("PATH")
    tools: List[Dict[str, Any]] = []
    for name in ("atlas", "cargo", "python3" if os.name != "nt" else "python"):
        found = shutil.which(name, path=search_path)
        tools.append({"tool": name, "in_path": bool(found), "path": found,
                      "reason": "PATH 里有 %s" % name if found else "PATH 里没有 %s" % name})
    packaged = (base / "runtime" / "atlas_runtime" / "__init__.py").is_file()
    home = base / ("python-home" if packaged else ".venv")
    workspace: List[Dict[str, Any]] = []
    for name in _workspace_interpreter_names(packaged):
        candidate = home / name
        workspace.append({"path": _rel(base, candidate), "exists": candidate.is_file()})
    alternates: List[Dict[str, Any]] = []
    for name in _workspace_interpreter_names(packaged):
        candidate = base / "atlas_runtime" / ".venv" / name
        alternates.append({"path": _rel(base, candidate), "exists": candidate.is_file(),
                           "role": "不在 Rust 侧解析顺序里：只作为环境事实列出"})
    cli = base / ".atlas-bin" / ("atlas.exe" if os.name == "nt" else "atlas")
    worker = base / "python" / "atlas_worker.py"
    notes: List[str] = []
    if not shutil.which("atlas", path=search_path):
        notes.append("atlas 不在 PATH：可用树内 .atlas-bin/atlas 或 source env.sh")
    if not shutil.which("cargo", path=search_path):
        notes.append("cargo 不在 PATH：树内改动无法本地编译验证")
    if not any(row["exists"] for row in workspace):
        notes.append("工作区里没有可用解释器：Worker 需要 ATLAS_PYTHON 指向一个带依赖的环境")
    return {"path_tools": tools,
            "workspace_interpreters": workspace,
            "alternate_interpreters": alternates,
            "built_cli": {"path": _rel(base, cli), "exists": cli.is_file()},
            "worker_entry": {"path": _rel(base, worker), "exists": worker.is_file()},
            "notes": notes}


# ------------------------------------------------------------------ 总报告
def diagnose(*, root: Optional[Path] = None, environ: Optional[Dict[str, str]] = None,
             models_root: Optional[Sequence[Path]] = None,
             requested_device: Optional[str] = None, probe: bool = False) -> Dict[str, Any]:
    """跑一遍自检，返回一份 JSON 报告。

    ``models_root`` 给 None 时按环境变量 ``ATLAS_MODELS_DIR`` 找；给空列表表示
    「这次不扫模型」。``probe=True`` 会真的装载候选工件读它的 manifest（可能重）。
    """
    base = _repo_root(root)
    env = dict(os.environ if environ is None else environ)
    inventory = model_inventory(roots=models_root, root=base, environ=env, probe=probe)
    return {"worker_python": resolve_worker_python(root=base, environ=env),
            "adapters": adapter_report(root=base),
            "models": inventory,
            "devices": device_report(requested=requested_device, root=base, environ=env),
            "gaps": gap_report(root=base, artifacts=inventory.get("artifacts") or []),
            "toolchain": toolchain_report(root=base, environ=env),
            "ledger": ledger_report(root=base)}
