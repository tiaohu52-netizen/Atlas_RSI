"""atlas_runtime.adapters.registry -- 适配器注册表（**换模型 = 注册一个适配器**）

**spec 的解读只发生在这里**：`adapter_for(spec)` 是运行时唯一回答「这条 spec 归谁、
它指向哪里」的公开函数。命令入口只调它拿 `adapter` / `location`，自己不再拆前缀
（ATLAS.md §1.4「`hf:` 之类前缀散落在各命令入口当格式闸门」是明令禁止的形态）。

**判定只有三种**（`SpecResolution.status`，没有第四种，也没有"认不出来就当默认"）：

  ``resolved``    有适配器认领且依赖可用；
  ``no_adapter``  **没有任何适配器声明**这种 spec；
  ``unavailable`` 有适配器**声明了**这条 spec，但那个适配器的依赖导入失败
                  （环境故障：缺共享库、包没装、版本不对……）。

第三种状态存在的理由：本机 torch 缺 `libgalaxyhip.so.5` 时，`synth:` / `gguf:` /
`bonsai2:` 等前缀曾经整批从注册表消失，于是「环境坏了」被报成「没有适配器认领
这条 spec」——**把故障伪装成语义结论**，正是 Atlas 禁止的静默降级形态。现在导入
失败会留下结构化记录（模块名 / 异常类型 / 原始信息 / 它声明的认领条件），
`adapter_for` 直接判 `unavailable` 并说清该修什么；修好之前不换路、不猜位置。
"""
from __future__ import annotations
from .. import data_tables

import ast
import importlib.util
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type

from .base import Loaded, ModelAdapter, RowSource
from .spec import claim
from ..contract.generated import schema_id
from ..extensions import installed

_REG: Dict[str, ModelAdapter] = {}
#: 导入失败的可选适配器（模块名 ⇒ 记录）。**不删除**：它们是环境故障的证据。
_UNAVAILABLE: Dict[str, "UnavailableAdapter"] = {}
_ENSURED = False

#: `SpecResolution.status` 的三种取值
RESOLVED = "resolved"
NO_ADAPTER = "no_adapter"
UNAVAILABLE = "unavailable"

#: 可选适配器发现表是**数据**（`atlas_runtime/data/adapter_detection.json`）：
#: 模块名 / 类名不留在代码里。认领条件仍由适配器类自己声明；
#: 依赖导入失败 ⇒ 记 `UnavailableAdapter`，而不是从注册表消失。
_ADAPTER_TABLE = "adapter_detection"


class NoAdapterClaims(ValueError):
    """没有任何适配器认领这条 spec。带着**查过的全部适配器**，不猜、不兜底。"""

    def __init__(self, resolution: "SpecResolution"):
        self.resolution = resolution
        super().__init__(resolution.reason)
        self.hint = ("逐个适配器的拒绝理由在 message 里：换一个能读该工件的写法（前缀），"
                     "或补上该适配器要的工件；Atlas 不会换个适配器凑合。")


class AdapterUnavailable(NoAdapterClaims):
    """有适配器声明了这条 spec，但它的依赖导入失败（**环境故障，不是没人认领**）。

    继承 `NoAdapterClaims`：命令入口原来按「没人认领 ⇒ 显式失败」写的
    ``except NoAdapterClaims`` 继续成立，只是失败信息里带着该修什么。
    """



class UnknownAdapter(ValueError):
    """按**名字**取适配器，但注册表里没有这个名字。

    这以前是 KeyError：业务状态用异常类型表达，调用方只能靠 except KeyError 猜。
    改成 Atlas 自己的类型（ValueError 家族），消息仍说清现有适配器与同名适配器
    的依赖故障。
    """

    def __init__(self, name: str, available: List[str], note: str = ""):
        self.name = str(name)
        self.available = list(available)
        self.note = str(note)
        super().__init__("没有适配器 %r（现有: %s）%s"
                         % (self.name, ", ".join(sorted(self.available)), self.note))


def _refusal_table(spec: str) -> List[Dict[str, Any]]:
    """查过的每个适配器 + 它**为什么没认领**这条 spec（逐条理由，不是前缀清单）。

    claimed 说的是「这个适配器认没认」（布尔事实）；refusal 是没认时**它自己
    说的**理由。依赖坏了的适配器**不能**据此判「没人认领」——它的 claimed 只
    按前缀静态推导，裸工件它没查过。
    """
    rows: List[Dict[str, Any]] = []
    for row in _claim_table():
        entry = dict(row)
        name = str(entry.get("adapter"))
        adapter = _REG.get(name)
        if adapter is not None:
            claimed = adapter.claims(spec) is not None
            entry["claimed"] = claimed
            if not claimed:
                entry["refusal"] = adapter.refusal_reason(spec)
        else:
            claimed = None
            for record in unavailable():
                if record.adapter == name:
                    claimed = record.claims(spec) is not None
                    break
            entry["claimed"] = claimed
            if not claimed:
                entry["refusal"] = ("依赖导入失败，没能查这条 spec"
                                    "（不能据此判定「没人认领」）")
        rows.append(entry)
    rows.sort(key=lambda c: str(c.get("adapter")))
    return rows


def _refusal_label(row: Dict[str, Any]) -> str:
    """一条适配器拒绝理由的人话（可用/不可用分开说；没认领的带它自己的理由）。"""
    label = _claim_label(row)
    reason = str(row.get("refusal") or "")
    if not reason:
        return label
    return label + " ⇒ " + reason


@dataclass(frozen=True)
class UnavailableAdapter:
    """一个**本该注册**、却因依赖导入失败而缺席的适配器。

    它不从注册表消失：`available()` 不列它（它现在确实不能用），但
    `self_index()` / `_claim_table()` / `unavailable` 的 reason 里都带着它，
    连它**自己声明的认领条件**一起——使用者因此知道「该装什么 / 该修什么」。
    """

    adapter: str
    module: str
    class_name: str
    kinds: Tuple[str, ...] = ()
    summary: str = ""
    artifact_claim: bool = False
    has_incremental_checkpoint: bool = False
    synthetic: bool = False
    capabilities: Tuple[str, ...] = ()
    error_type: str = ""
    error: str = ""
    declaration_source: str = "static-source"

    def claims(self, spec: str) -> Optional[Tuple[str, str]]:
        """这条 spec 是否**本该**由本适配器认领？是 ⇒ ``(scheme, location)``。

        判据与 `ModelAdapter.claims` **同源**（`adapters/spec.py`）；这里只走
        声明过的前两条路，**不读裸工件**——那要导入依赖，而依赖正好是坏的
        那个，读了就是猜。
        """
        return claim(str(spec), self.kinds, self.adapter)

    def describe(self) -> Dict[str, Any]:
        """自述（与 `ModelAdapter.describe` 同形；字段来自静态源码读取）。"""
        out: Dict[str, Any] = {"name": self.adapter, "kinds": list(self.kinds),
                               "summary": self.summary,
                               "has_incremental_checkpoint": self.has_incremental_checkpoint,
                               "synthetic": self.synthetic,
                               "capabilities": list(self.capabilities)}
        if self.artifact_claim:
            out["artifact_claim"] = True
        return out

    def hint(self) -> str:
        """该修什么（给人看的一句话）。"""
        return ("适配器 %s（模块 %s，类 %s）的运行时依赖导入失败："
                "%s: %s。修好依赖后重进进程（或 registry.reset()）即可认领；修好之前，"
                "%s 的 spec 一律判为 unavailable——不换适配器、不猜位置、不当没人认领。"
                % (self.adapter, self.module, self.class_name, self.error_type, self.error,
                   " / ".join(self.kinds) or (self.adapter + ":")))

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe 记录（`SpecResolution.unavailable_adapters` / 自索引 extensions 用）。"""
        return {"adapter": self.adapter, "name": self.adapter, "module": self.module,
                "class_name": self.class_name, "kinds": list(self.kinds),
                "summary": self.summary, "artifact_claim": self.artifact_claim,
                "has_incremental_checkpoint": self.has_incremental_checkpoint,
                "synthetic": self.synthetic, "capabilities": list(self.capabilities),
                "error_type": self.error_type, "error": self.error,
                "declaration_source": self.declaration_source, "hint": self.hint()}


@dataclass(frozen=True)
class SpecResolution:
    """注册表对一条 spec 的结构化判定结果（`adapter_for` 的返回值）。

    * ``status == "resolved"`` —— 有适配器认领：``adapter`` / ``scheme`` / ``location``
      有效。``scheme`` 是命中的写法前缀（裸工件位置时为空串），``location`` 是剥掉
      前缀后**适配器要去看的那个位置**。
    * ``status == "no_adapter"`` —— **没有任何适配器声明**这种 spec：``adapter`` 为
      None、``location`` 为空，``claims`` 列出查过的每个适配器及其认领条件，
      ``reason`` 说要什么。
    * ``status == "unavailable"`` —— 有适配器声明了它，但依赖导入失败：``adapter``
      仍为 None（它没装上，不能拿去装载），``scheme`` / ``location`` 是**按该适配器
      自己的声明静态推导**的（未经适配器确认），``unavailable_adapters`` 带模块名、
      异常类型与原始信息，``reason`` 说该修什么。
      **这是环境故障，不是「没人认领」**——调用方照 `require()` 显式失败。

    三种状态都是**返回值，不是异常**：调用方要失败就用 `require()`，要记录就记
    ``status`` + ``reason``。

    这里不判断「能不能算某量」——那只由模型自身的声明与实测定（§1.4）。
    """
    status: str
    spec: str
    adapter: Optional[ModelAdapter] = None
    scheme: str = ""
    location: str = ""
    claims: Tuple[Dict[str, Any], ...] = ()
    reason: str = ""
    unavailable_adapters: Tuple[Dict[str, Any], ...] = ()

    @property
    def resolved(self) -> bool:
        return self.status == RESOLVED and self.adapter is not None

    @property
    def unavailable(self) -> bool:
        """True ⇒ 有适配器认领但依赖坏了（**不是** `no_adapter`）。"""
        return self.status == UNAVAILABLE

    def require(self) -> "SpecResolution":
        """命令入口用：没人认领 ⇒ `NoAdapterClaims`；依赖坏了 ⇒ `AdapterUnavailable`。

        两种情况都**显式失败，绝不静默换路**；`AdapterUnavailable` 是
        `NoAdapterClaims` 的子类，旧调用方的捕获逻辑不变。
        """
        if not self.resolved:
            if self.unavailable:
                raise AdapterUnavailable(self)
            raise NoAdapterClaims(self)
        return self

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"status": self.status, "spec": self.spec,
                               "adapter": (self.adapter.name if self.adapter else None),
                               "scheme": self.scheme, "location": self.location,
                               "claims": [dict(c) for c in self.claims], "reason": self.reason}
        if self.unavailable_adapters:
            out["unavailable_adapters"] = [dict(c) for c in self.unavailable_adapters]
        return out


def _short(exc: BaseException, limit: int = 400) -> str:
    """异常信息的短描述（保留原话，只截断超长的，不改写、不补默认值）。"""
    text = str(exc).strip() or "(无信息)"
    return text if len(text) <= limit else text[:limit] + "…(已截断)"


def _static_declaration(module_name: str, class_name: str, *, external=False) -> Dict[str, Any]:
    """**不导入模块**，只静态读它声明的认领条件（``name`` / ``kinds`` / ``summary`` …）。

    适配器的认领条件是它自己的声明。导入失败时我们仍然要能说出「这条 spec 本该
    归谁、该装什么」，所以这里用 `ast` 读源码里的类属性字面量：不 import、不执行
    模块里的任何代码。读不到就照实说（``source="unreadable"`` + 原因），**不猜**。
    """
    out: Dict[str, Any] = {"name": class_name, "kinds": [], "summary": "",
                           "artifact_claim": False, "has_incremental_checkpoint": False,
                           "synthetic": False, "capabilities": [], "source": "static-source"}
    try:
        spec = importlib.util.find_spec(module_name if external else "atlas_runtime.adapters." + module_name)
    except Exception as exc:                       # 父包缺失等：定位不到就说定位不到
        out["source"] = "unreadable"
        out["reason"] = "定位不到模块源文件：%s: %s" % (type(exc).__name__, _short(exc))
        return out
    origin = getattr(spec, "origin", None) if spec is not None else None
    if not origin or not os.path.exists(origin):
        out["source"] = "unreadable"
        out["reason"] = "模块源文件不在本机（origin=%r）" % (origin,)
        return out
    try:
        with open(origin, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
    except (OSError, SyntaxError, ValueError) as exc:
        out["source"] = "unreadable"
        out["reason"] = "读不了模块源码：%s: %s" % (type(exc).__name__, _short(exc))
        return out
    for node in tree.body:
        if not (isinstance(node, ast.ClassDef) and node.name == class_name):
            continue
        for stmt in node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                    and isinstance(stmt.targets[0], ast.Name):
                key = stmt.targets[0].id
                if key not in ("name", "summary", "kinds", "has_incremental_checkpoint",
                               "synthetic", "capabilities"):
                    continue
                try:
                    value = ast.literal_eval(stmt.value)
                except (ValueError, TypeError, SyntaxError):
                    continue                 # 动态算出来的属性：不猜，留空
                if key in ("kinds", "capabilities"):
                    if isinstance(value, (list, tuple)):
                        out[key] = [str(k) for k in value]
                else:
                    out[key] = value
            elif isinstance(stmt, ast.FunctionDef) and stmt.name == "claims_artifact":
                out["artifact_claim"] = True    # 与 ModelAdapter.describe 同判据
        break
    return out


def _record_unavailable(module_name: str, class_name: str,
                        exc: BaseException, *, entry_name=None) -> UnavailableAdapter:
    """把一次导入失败记成结构化不可用记录（**不消失、不静默**）。"""
    decl = _static_declaration(module_name, class_name, external=entry_name is not None)
    record = UnavailableAdapter(
        adapter=str(decl.get("name") or entry_name or class_name),
        module=module_name,
        class_name=class_name,
        kinds=tuple(decl.get("kinds") or ()),
        summary=str(decl.get("summary") or ""),
        artifact_claim=bool(decl.get("artifact_claim")),
        has_incremental_checkpoint=bool(decl.get("has_incremental_checkpoint")),
        synthetic=bool(decl.get("synthetic")),
        capabilities=tuple(decl.get("capabilities") or ()),
        error_type=type(exc).__name__,
        error=_short(exc),
        declaration_source=str(decl.get("source") or "static-source"),
    )
    _UNAVAILABLE[entry_name or module_name] = record
    return record


def _declared_adapters() -> List[Dict[str, Any]]:
    """发现表里的适配器行（测试注入失败路径时替换这个函数）。"""
    return list(data_tables.entries(_ADAPTER_TABLE, "adapters"))


def _import_adapter_class(module_name: str, class_name: str) -> Type[ModelAdapter]:
    """导入一个可选适配器模块并取出适配器类。

    这是**唯一允许因依赖损坏而失败的接缝**（测试用注入制造失败也走这里）。
    `_ensure()` 只捕它抛出的 `ImportError` / `AttributeError`；别的异常照旧往上抛
    ——那是我方 bug，不是环境故障，不能被记成「不可用」。
    """
    module = __import__("atlas_runtime.adapters." + module_name, fromlist=[class_name])
    return getattr(module, class_name)


def _ensure() -> None:
    """首次使用时自动注册内置适配器（避免 import 环）。

    零依赖的开放家族照常注册；可选框架家族导入失败时**不消失**——留下
    `UnavailableAdapter`（模块 / 异常 / 它声明的认领条件），`adapter_for` 因此
    能区分「没人认领」与「该认领的人依赖坏了」。开放家族路径不受影响。

    ``_ENSURED`` 只在**全部跑完**后置位：中途抛出非 `ImportError` 的异常
    （那是我方 bug，不是环境故障）时，下一次访问照旧重跑、照旧抛出——
    不会留下一个"已就绪"的半成品注册表让人以为只剩这些适配器。
    """
    global _ENSURED
    if _ENSURED:
        return
    for row in _declared_adapters():
        module_name = str(row["module"])
        class_name = str(row["class"])
        if row.get("required"):
            # 零依赖的内置适配器：导入失败是我方 bug，照旧抛出，不记成环境故障。
            module = importlib.import_module("atlas_runtime.adapters." + module_name)
            register(getattr(module, class_name)())
            continue
        try:
            register(_import_adapter_class(module_name, class_name)())
        except (ImportError, AttributeError) as exc:
            _record_unavailable(module_name, class_name, exc)
    additional = {}
    for entry in installed("atlas.model_adapters").values():
        try:
            adapter = entry.load()()
        except (ImportError, AttributeError) as exc:
            _record_unavailable(entry.module, entry.attr or entry.name, exc, entry_name=entry.name)
            continue
        if not isinstance(adapter, ModelAdapter) or adapter.name in _REG or adapter.name in additional:
            raise ValueError(f"invalid or duplicate model adapter {entry.value}")
        additional[adapter.name] = adapter
    _REG.update(additional)
    _ENSURED = True


def reset() -> None:
    """清空注册表与不可用记录；下一次访问重新 `_ensure()`。

    只有测试与「依赖修好后重试」的入口该用它。它不改任何适配器的声明，也不会把
    不可用变成可用——重新导入仍然失败，就还是 `unavailable`。
    """
    global _ENSURED
    _REG.clear()
    _UNAVAILABLE.clear()
    _ENSURED = False


def register(adapter: ModelAdapter) -> ModelAdapter:
    """注册一个适配器实例（同名覆盖）。"""
    _REG[adapter.name] = adapter
    return adapter


def get(name: str) -> ModelAdapter:
    _ensure()
    if name not in _REG:
        blocked = [r for r in unavailable() if r.adapter == name]
        note = ""
        if blocked:
            note = ("（注意：同名适配器在本机**依赖导入失败**，不是没有：%s）"
                    % "; ".join("%s: %s" % (r.module, r.error) for r in blocked))
        raise UnknownAdapter(name, list(_REG), note)
    return _REG[name]


def _component_index(adapter: ModelAdapter) -> Dict[str, Any]:
    """Return the stable, JSON-safe self-index record for one adapter.

    The adapter-specific description remains under ``extensions.adapter`` so
    consumers can use one ComponentIndex shape across Python components.
    ``origin`` describes where the record came from; it is not an execution
    result (and therefore must not be confused with ``status``).
    """
    detail = adapter.describe()
    name = str(detail.get("name") or adapter.name)
    synthetic = bool(detail.get("synthetic"))
    capabilities = {str(cap): True for cap in detail.get("capabilities") or ()}
    return {
        "schema": schema_id("component_index"),
        # ComponentRecord 必填 version（Rust 的 `component check-index` 会按它比对漂移）。
        "version": "1",
        "id": "adapter.%s" % name,
        "kind": "adapter",
        "name": name,
        "origin": "declared",
        "status": "ready",
        "synthetic": synthetic,
        "capabilities": capabilities,
        "extensions": {"adapter": detail},
    }


def _unavailable_index(record: UnavailableAdapter) -> Dict[str, Any]:
    """不可用适配器的 ComponentIndex 记录：``status="unavailable"``，**不谎报 ready**。

    ``extensions.unavailable`` 带模块名、异常类型、原始信息、它声明的认领条件与
    修复提示；``extensions.adapter`` 与可用适配器同形（字段来自静态源码读取）。
    """
    name = record.adapter
    synthetic = record.synthetic
    capabilities = {str(cap): True for cap in record.capabilities}
    return {
        "schema": schema_id("component_index"),
        # ComponentRecord 必填 version（Rust 的 `component check-index` 会按它比对漂移）。
        "version": "1",
        "id": "adapter.%s" % name,
        "kind": "adapter",
        "name": name,
        "origin": "declared",
        "status": UNAVAILABLE,
        "synthetic": synthetic,
        # 没装载就不声明能力：能力只由模型自身声明与实测定，这里写 False 只是
        # "现在不可用"，不是"这个家族没有 readout"（真值见 extensions.unavailable）
        "capabilities": {"readout": False, "reset": False},
        "not_ready": True,
        "extensions": {"adapter": record.describe(), "unavailable": record.to_dict()},
    }


def available() -> List[Dict[str, Any]]:
    """**现在能用**的适配器（每条 ``status="ready"``）。

    依赖导入失败的可选适配器**不在这里**（它们确实不能装载），但也不消失：
    见 `unavailable()` 与 `self_index()`。
    """
    _ensure()
    return [_component_index(_REG[k]) for k in sorted(_REG)]


def unavailable() -> List[UnavailableAdapter]:
    """本机**依赖导入失败**的可选适配器（环境故障），按适配器名排序。"""
    _ensure()
    return [_UNAVAILABLE[k] for k in sorted(_UNAVAILABLE,
                                            key=lambda m: _UNAVAILABLE[m].adapter)]


def self_index() -> List[Dict[str, Any]]:
    """机器可读适配器自索引：可用（``ready``）+ **不可用（``unavailable``）**。

    不可用记录必须出现在这里：自索引是「本机到底有哪些适配器」的单一答案，
    少一个就是把环境故障藏起来。它们的 ``status`` 是 ``unavailable`` 并带
    ``extensions.unavailable``，绝不会被写成 ``ready``。
    """
    return available() + [_unavailable_index(r) for r in unavailable()]


def _claim_table() -> List[Dict[str, Any]]:
    """查过的全部适配器及其认领条件——**含导入失败的那些**（用户据此知道该修什么）。"""
    rows: List[Dict[str, Any]] = [
        {"adapter": d["name"], "kinds": list(d["extensions"]["adapter"].get("kinds") or []),
         "artifact_claim": bool(d["extensions"]["adapter"].get("artifact_claim")),
         "has_incremental_checkpoint": bool(d["extensions"]["adapter"].get("has_incremental_checkpoint")),
         "available": True}
        for d in available()]
    for record in unavailable():
        rows.append({"adapter": record.adapter, "kinds": list(record.kinds),
                     "artifact_claim": record.artifact_claim,
                     "has_incremental_checkpoint": record.has_incremental_checkpoint,
                     "available": False, "module": record.module,
                     "error_type": record.error_type, "error": record.error})
    rows.sort(key=lambda c: c["adapter"])
    return rows


def _claim_label(claim: Dict[str, Any]) -> str:
    """一条认领条件的人话描述（可用/不可用分开说，不可用的带模块与异常类型）。"""
    kinds = ", ".join(claim["kinds"]) or "-"
    tail = ", 并读裸工件" if claim["artifact_claim"] else ""
    if claim.get("available", True):
        return "%s(前缀 %s%s)" % (claim["adapter"], kinds, tail)
    return "%s(模块 %s, 前缀 %s%s；依赖导入失败 %s: %s)" % (
        claim["adapter"], claim.get("module") or "?", kinds, tail,
        claim.get("error_type") or "?", claim.get("error") or "")


def _unreadable_artifact_note(table: List[Dict[str, Any]]) -> str:
    """有哪些适配器因依赖坏了而**没能查裸工件**（不猜它会不会认领，只说明没查）。"""
    blocked = [c for c in table if not c.get("available", True) and c["artifact_claim"]]
    if not blocked:
        return ""
    return ("另有 %d 个适配器（%s）因依赖导入失败没能查裸工件，裸位置可能其实有人认领——"
            "修好依赖后重试，不要据此判定「没人认领」。"
            % (len(blocked), ", ".join(c["adapter"] for c in blocked)))


def adapter_for(spec: str) -> SpecResolution:
    """**唯一的 spec 解读入口**：返回认领它的适配器 + 该适配器要看的位置。

    判定顺序（全部由适配器自己声明的条件构成，本函数不含任何前缀字面量）：
      1. 命中某适配器声明的 ``kinds`` 前缀；
      2. 冒号前的头等于某适配器名；
      3. 裸位置：某适配器的 `claims_artifact` 读该工件后认领它。

    三种结局，都是**结构化结果**（不抛异常、不回退默认适配器、不猜位置）：
      * 有人认领 ⇒ ``status="resolved"``；
      * 有适配器**声明了**这条 spec 但依赖导入失败 ⇒ ``status="unavailable"``
        （带模块名 / 异常类型 / 原始信息 / 该修什么）——这是环境故障；
      * 谁都没声明 ⇒ ``status="no_adapter"``（列出查过的适配器与认领条件）。
    """
    _ensure()
    s = str(spec)
    for name in sorted(_REG):
        claim = _REG[name].claims(s)
        if claim is not None:
            scheme, location = claim
            return SpecResolution(RESOLVED, s, _REG[name], scheme, location,
                                  tuple(_claim_table()))
    # 已注册的适配器都没认领 ⇒ 先看是不是某个**本该在**的适配器认领（它的依赖坏了）。
    # 顺序不可换：先报「该修环境」，再报「没人认领」。
    for record in unavailable():
        claim = record.claims(s)
        if claim is None:
            continue
        scheme, location = claim
        return SpecResolution(
            UNAVAILABLE, s, None, scheme, location, tuple(_claim_table()),
            "spec %r 本该由适配器 %s 认领（%s ⇒ 位置 %r），但该适配器的依赖导入失败："
            "模块 %s 抛 %s: %s。这是**环境故障**，不是"
            "「没有适配器认领」；修好依赖前不要换路、不要猜位置。%s"
            % (s, record.adapter, scheme or "(裸位置)", location, record.module,
               record.error_type, record.error, record.hint()),
            unavailable_adapters=(record.to_dict(),))
    table = _refusal_table(s)
    return SpecResolution(
        NO_ADAPTER, s, None, "", "", tuple(table),
        "没有适配器认领 spec %r；逐个适配器的拒绝理由：%s。裸位置必须是某个适配器"
        "能读取的工件。%s"
        % (s, "; ".join(_refusal_label(c) for c in table),
           _unreadable_artifact_note(table)))


def resolve(spec: str) -> ModelAdapter:
    """按 spec 找出适配器（`adapter_for` 的取适配器简写；无人认领 ⇒ KeyError）。

    依赖导入失败（``unavailable``）同样显式失败（AdapterUnavailable，它是 NoAdapterClaims 的子类）——reason 里说的是该修什么，
    **不会**偷偷落到另一个适配器上。
    """
    res = adapter_for(spec)
    if not res.resolved:
        res.require()      # 没人认领 ⇒ NoAdapterClaims；依赖坏了 ⇒ AdapterUnavailable
    return res.adapter


def location(spec: str) -> str:
    """spec 的装载位置；解析规则全部在 `adapter_for`（唯一的 spec 解读处）。"""
    return adapter_for(spec).require().location


def compose(adapter: str, location: str) -> str:
    """构造 spec 的**唯一入口**：该适配器自己声明的写法 + 位置。

    与拆解侧 ``spec.split_scheme()`` 对称：拆解只认适配器**声明过**的写法
    （``claim()``），构造也只许用适配器**自己声明**的写法（``kinds[0]``）——
    任何模块都不许再抄一份前缀字面量（判据见
    ``integration/tests/test_spec_parsing_single_source.py``）。

    适配器依赖导入失败（``unavailable``）时仍按它**自己声明**的 kinds 构造
    （声明来自静态源码读取，与运行时同一个来源），**不换成别的写法**；
    没有这个名字的适配器 ⇒ ``UnknownAdapter``（不静默兜底成别的 scheme）。
    """
    _ensure()
    name = str(adapter)
    registered = _REG.get(name)
    if registered is not None:
        kinds = tuple(getattr(registered, "kinds", ()) or ())
    else:
        blocked = [r for r in unavailable() if r.adapter == name]
        if not blocked:
            raise UnknownAdapter(name, list(_REG))
        kinds = tuple(blocked[0].kinds or ())
    if not kinds:
        raise ValueError("适配器 %r 没有声明任何写法（kinds 为空），不能构造 spec" % name)
    return str(kinds[0]) + str(location)


def declared_location(adapter: str, spec: str) -> str:
    """拆解侧的唯一入口：按该适配器**自己声明的主写法**剥前缀。

    与构造侧 `compose()` 对称：构造只许用适配器声明的主写法（`kinds[0]`），
    拆解也只剥那一个前缀——**不剥该适配器声明的全部 kinds**。`hf` 声明
    `("hf:", "hfcfg:")`，但主写法只有 `"hf:"`：`spec.removeprefix(kinds[0])`
    对 `hfcfg:/x` 不剥前缀，这里与它**逐位等价**，不改变行为。

    裸位置原样返回；不探测工件、不猜位置。

    scheme 来源是适配器**自己声明**的 kinds[0]：已注册读 `adapter.kinds`，
    依赖缺失读 `unavailable()` 里静态解析出的 kinds（**不 import** 依赖）。
    主写法由构造侧唯一入口 `compose(adapter, "")` 给出——拆解与构造共用同一份
    kinds 来源，不会各抄一份前缀字面量。

    没有这个名字的适配器 ⇒ `UnknownAdapter`；kinds 为空 ⇒ `ValueError`
    （不折成空串：空前缀会静默吞掉一切）。
    """
    primary = compose(str(adapter), "")
    return str(spec).removeprefix(primary)


def load(spec: str, device: str = "cpu", **kw) -> Loaded:
    return resolve(spec).load(spec, device=device, **kw)


def load_observed(spec: str, device: str = "cpu", *, specs=(), **kw) -> Loaded:
    """Load through the selected adapter and attach declared Atlas nodes."""
    return resolve(spec).load_with_observer(spec, device=device, specs=specs, **kw)


# --------------------------------------------------------------------- 运行身份
#: `name` 的取值顺序（**全部是「模型自己说的」**，没有一层来自调用方输入的名字）
_NAME_SOURCES = data_tables.ref("protocol_tables", "registry._name_sources", kind="list")


def artifact_declaration(location: str) -> Dict[str, Any]:
    """读一个**工件位置**自己的声明。返回 ``{"declared": {...}}`` 或 ``{"missing": ...}``。

    位置是目录 ⇒ 读它的模型声明文件（HF 的 config 内容）；位置是文件 ⇒ 按**容器头**
    判定并只解析索引（GGUF 魔数由 `weights.read_gguf_index` 自己说）。判据来自容器
    内容，不来自文件名或后缀，更不来自模型名字。读不到就是 ``missing``，
    带上查过的位置与原因——**不猜、不填默认值**。
    """
    loc = str(location)
    if not loc:
        return {"missing": {"field": "artifact-declaration",
                            "reason": "解析出的位置是空串（注册表没有给出 location）"}}
    if os.path.isdir(loc):
        cfg = os.path.join(loc, "config.json")
        if os.path.exists(cfg):
            import json
            with open(cfg, encoding="utf-8") as fh:
                doc = json.load(fh)
            model_type = doc.get("model_type")
            if not model_type:
                return {"missing": {"field": "artifact-declaration",
                                    "reason": "%s 里没有 model_type 字段" % cfg}}
            return {"declared": {"model_type": model_type, "config": cfg}}
        return {"missing": {"field": "artifact-declaration",
                            "reason": "%s 里没有 config.json（不是可读取的模型声明目录）" % loc}}
    if os.path.exists(loc):
        try:
            from ..weights import read_gguf_index      # 已有资产：只解析 GGUF 容器
            meta, _tensors, _start = read_gguf_index(loc)
        except ValueError as e:                        # 容器头说的原话（不是 GGUF）
            return {"missing": {"field": "artifact-declaration", "reason": str(e)[:200]}}
        return {"declared": {"name": meta.get("general.name"),
                             "architecture": meta.get("general.architecture"),
                             "quantization": meta.get("tokenizer.ggml.quantization_type")
                            or meta.get("general.file_type")}}
    return {"missing": {"field": "artifact-declaration",
                        "reason": "位置 %s 在本机不存在（既不是目录也不是文件）" % loc}}


def model_identity(spec: str, *, meta: Optional[Dict[str, Any]] = None,
                   declaration: Optional[Dict[str, Any]] = None,
                   label: str = "", strict: bool = False) -> Dict[str, Any]:
    """这次运行的**模型身份**——每个字段都有出处，**没有任何字段来自模型名字**。

    出处只有四处：
      1. 注册表对 spec 的解析（`adapter_for`）⇒ ``adapter`` / ``scheme`` / ``uri``；
      2. 工件自己的声明（`artifact_declaration`）⇒ ``artifact_declared``；
      3. 模型自声明（`declaration.declare` 的 manifest）⇒ ``digest`` / ``n_params`` / name；
      4. 适配器装载后给出的 ``meta``（`Loaded.meta`）。

    ``label`` 是**运行标签**（比如 ``--arm base``）：它说明这一次是哪一臂，
    不参与“它是哪个模型”的判断。调用方**不能**从这里塞入任何模型名 —— 本函数
    没有 name 参数，就是这个意思（ATLAS.md §1.4：把某个具体模型的 id 写进
    provenance 是禁止形态）。

    读不到的字段进 ``missing`` 列表并附原因；**不填默认值、不写 "unknown" 顶上**。

    ``strict=True`` 给「这条运行必须有身份」的入口用：没人认领 spec ⇒ 抛
    `NoAdapterClaims`；有适配器认领但依赖导入失败 ⇒ 抛 `AdapterUnavailable`
    （`NoAdapterClaims` 的子类）；三处出处都读不到名字 ⇒ 抛 ``ValueError`` 并带上
    ``missing`` 的原因。三种情况都**不编名字**。默认 ``False`` 返回结构化结果
    （含 ``status`` 与 missing），由调用方记录。
    """
    res = adapter_for(spec)
    meta = dict(meta or {})
    decl = dict(declaration or {})
    out: Dict[str, Any] = {"spec": res.spec, "missing": []}
    if not res.resolved:
        out["status"] = res.status            # no_adapter / unavailable（照实说）
        out["claims"] = [dict(c) for c in res.claims]
        out["reason"] = res.reason
        if res.unavailable:
            out["unavailable_adapters"] = [dict(c) for c in res.unavailable_adapters]
        out["missing"].append({
            "field": "model-identity",
            "reason": ("有适配器认领这条 spec 但依赖导入失败，身份无法解析：%s" % res.reason)
                      if res.unavailable else
                      ("没有适配器认领这条 spec，身份无法解析：%s" % res.reason)})
        if strict:
            res.require()
        return out
    out["status"] = RESOLVED
    out["adapter"] = res.adapter.name
    out["scheme"] = res.scheme
    out["spec_location"] = res.location
    # 适配器可以说它**实际**读的是哪个工件（如 GGUF 底座）；没有说就用解析出的位置。
    uri = str(meta.get("uri") or res.location)
    out["uri"] = uri
    art = artifact_declaration(uri)
    if "declared" in art:
        out["artifact_declared"] = art["declared"]
    else:
        out["missing"].append(art["missing"])
    art_name = (art.get("declared") or {}).get("name")
    decl_name = decl.get("name")
    for source, value in (("artifact-declared", art_name),
                          ("declaration-declared", decl_name),
                          ("adapter-declared", meta.get("name"))):
        if value:
            out["name"] = str(value)
            out["name_source"] = source
            break
    else:
        out["missing"].append({
            "field": "name",
            "reason": "工件、模型自声明、适配器 meta 三处都没有可读的名字（工件原因：%s）"
                      % art.get("missing", {}).get("reason"),
            "sources_tried": list(_NAME_SOURCES)})
    if label:
        out["label"] = str(label)
    digest = decl.get("weight_hash") or meta.get("weight_hash") or meta.get("digest")
    if digest:
        out["digest"] = digest
    else:
        out["missing"].append({"field": "digest",
                               "reason": "声明与适配器 meta 里都没有 weight_hash/digest"
                                         "⇒ 需要实测定，不猜"})
    n_params = decl.get("n_params")
    if n_params is None:
        n_params = meta.get("n_params")
    if n_params is not None:
        out["n_params"] = int(n_params)
    else:
        out["missing"].append({"field": "n_params",
                               "reason": "声明与适配器 meta 里都没有 n_params ⇒ 需要实测定"})
    device = decl.get("device") or meta.get("device")
    if device:
        out["device"] = str(device)
    if strict:
        res.require()                       # 没人认领 / 依赖坏了都显式失败
        if "name" not in out:
            raise ValueError("读不到模型身份（spec %r）：%s"
                             % (res.spec, out["missing"]))
    return out
