"""Language-neutral component protocol primitives —— **Rust 声明形状的镜像**，不是第二套协议。

本轮改掉的包袱：这个模块曾自带一套并行词汇 ——
`atlas.capability/1` / `atlas.evidence/1` / `atlas.error_status/1` 三个 Python 自造 id，
外加 Rust 里根本不存在的字段名（`status` 十三态、`errors` 复数、`value_schema`）。
kind id 虽然取自生成表（PY-7 只核对这一层），**字段形状却是另一份定义**：拿 Rust 自己的
`atlas check --kind component_envelope` 验 Python 造的信封，会报缺
`message` / `version` / `authority` / `producer` / `value` —— 即「同一个 kind 两个不兼容的生产者」，
比 id 漂移更隐蔽：id 对得上，内容对不上。

现在这里做两件事，都不允许「再抄一份」：
1. **字段名从生成的契约里读**（`SCHEMA_SHAPE[kind]["properties"] / ["required"]`）：
   Python 不再手写键名清单，连 `authority` 这种判决性字段也不由 Python 提名
   （PY-2(b) 禁的就是 Python 写 `authority` 键；镜像一份 Rust 声明的字段不是判决，
   但把名字抄在这里就是第二份来源）。
2. **kind id 一律查生成表**（`SCHEMA_IDS` / `ROOT_SCHEMA_IDS`），Python 不自定版本号。

`Port` 与 `TypedValue` 是契约里的**内联定义**（不是注册 kind，没有独立 schema 可查），
所以它们仍按 Rust 类型逐字段写出：`crates/atlas-assembly-contract/src/contract.rs`。
`derivation` / `receipt` / `execution` 是 `atlas_compute` 的类型：Python 不重定义它们，
只把调用方已成形的产物原样搬运（形状对不对由 Rust 契约层判，不在这里猜）。

`atlas_runtime/tests/test_component_protocol.py` 把这件事变成可执行断言：
Python 造的信封必须过 `atlas check`，旧的并行词汇（`status` / `errors` / `value_schema`）必须被拒。
"""
from __future__ import annotations
from .. import data_tables

import json
from dataclasses import dataclass, field, fields
from typing import Any, Callable, ClassVar, Dict, List, Mapping, Optional, Type, TypeVar

from ..contract.generated import SCHEMA_IDS, SCHEMA_SHAPE
from ..schema import ROOT_SCHEMA_IDS, validate_root

#: Rust 声明的可用性四态（`ValueState`，snake_case）。「没有值」不写成「成功的 null」。
#: 名单来自契约的 enum 声明（`atlas schema --kind value_envelope`），不是 Python 的判断。
VALUE_STATES = data_tables.ref("worker_protocol", "value_states", kind="tuple")

SCHEMA_COMPONENT_ENVELOPE = SCHEMA_IDS["component_envelope"]
SCHEMA_CHANNEL_MESSAGE = SCHEMA_IDS["channel_message"]
SCHEMA_VALUE_ENVELOPE = SCHEMA_IDS["value_envelope"]
SCHEMA_EVIDENCE_RECEIPT = SCHEMA_IDS["evidence_receipt"]
#: `capability_claim` 与 `component_error` 是**内联记录**：Rust 类型里没有 `schema` 字段，
#: 所以这两个 kind 名只用于 `atlas check --kind …`，不写进产物。
CAPABILITY_CLAIM_KIND = "capability_claim"
COMPONENT_ERROR_KIND = "component_error"
SCHEMA_BACKEND_REQUEST = SCHEMA_IDS["backend_request"]
SCHEMA_BACKEND_RESULT = SCHEMA_IDS["backend_result"]

_ID_TABLES = (SCHEMA_IDS, ROOT_SCHEMA_IDS)


def _schema_id(kind: str) -> str:
    for table in _ID_TABLES:
        if kind in table:
            return table[kind]
    raise KeyError("契约 %r 不在生成表里（先注册，再在这里镜像）" % kind)


def _properties(kind: str) -> List[str]:
    """这个 kind 在 Rust 契约里声明的字段名（顺序稳定，由生成表给出）。"""
    return list(SCHEMA_SHAPE[kind]["properties"])


def _required(kind: str) -> set:
    return set(SCHEMA_SHAPE[kind]["required"])


def _object(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be an object")
    return value


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _encode(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _encode(item) for key, item in value.items()}
    return value


@dataclass
class ProtocolRecord:
    """按契约声明投影/回填的记录基类。

    必填项缺失就抛错，不补默认值；可选值为 `None` 或空容器时不写进产物
    （与 Rust 的 `skip_serializing_if` 同一条规则）。契约里声明了、本类却没有的字段
    ⇒ 报错：Python 不许悄悄丢字段，也不许悄悄加字段。
    """
    KIND: ClassVar[str] = ""

    def _is_class_schema(self) -> bool:
        return "schema" not in {f.name for f in fields(self)}

    def to_dict(self) -> Dict[str, Any]:
        required = _required(self.KIND)
        out: Dict[str, Any] = {}
        for name in _properties(self.KIND):
            if name == "schema" and self._is_class_schema():
                out["schema"] = _schema_id(self.KIND)
                continue
            value = getattr(self, name, None)
            if value is None or (isinstance(value, (list, tuple, dict)) and not value):
                if name in required:
                    raise ValueError("%s.%s 是契约必填项，不能为空" % (self.KIND, name))
                continue
            out[name] = _encode(value)
        return out

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Any:
        raw = _object(value, cls.KIND)
        declared = _properties(cls.KIND)
        own = {f.name for f in fields(cls)}
        unknown_declared = [name for name in declared if name not in own and name != "schema"]
        if unknown_declared:
            raise ValueError("%s 没有镜像到契约声明的这些字段：%s（契约改了，Python 侧要么跟上要么删掉这一族）"
                             % (cls.KIND, unknown_declared))
        if "schema" in declared and "schema" not in own:
            if raw.get("schema", _schema_id(cls.KIND)) != _schema_id(cls.KIND):
                raise ValueError("%s schema mismatch" % cls.KIND)
        kwargs: Dict[str, Any] = {}
        for name in declared:
            if name not in raw or (name == "schema" and "schema" not in own):
                continue
            decoder = cls._DECODERS().get(name)
            kwargs[name] = decoder(raw[name]) if decoder else raw[name]
        missing = (_required(cls.KIND) - {"schema"} - set(kwargs))
        if missing:
            raise ValueError("%s 缺契约必填字段：%s" % (cls.KIND, sorted(missing)))
        result = cls(**kwargs)
        errors = result.validate()
        if errors:
            raise ValueError("invalid %s: %s" % (cls.KIND, ", ".join(errors)))
        return result

    def validate(self) -> List[str]:
        """跨字段的**语义**约束（契约 schema 表达不了的那部分）；子类给出具体内容。"""
        return []

    @classmethod
    def _DECODERS(cls) -> Dict[str, Callable[[Any], Any]]:
        return {}

    def check(self) -> List[str]:
        """按 Rust 的契约快照自检这一条记录（kind 由注册表决定，不由这里声明版本）。"""
        return [str(item) for item in validate_root(self.KIND, self.to_dict())]


@dataclass
class TypedValue:
    """一个带版本化 schema id 的值（Rust `TypedValue`：`schema` + `value` 都必填）。"""
    schema: str
    value: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": self.schema, "value": self.value}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TypedValue":
        raw = _object(value, "typed_value")
        if "schema" not in raw or not str(raw["schema"]).strip():
            raise ValueError("typed_value.schema is required")
        return cls(str(raw["schema"]), raw.get("value"))


@dataclass
class Port:
    """一个操作端口（Rust `Port`：name / schema / description / required 全必填）。"""
    name: str
    schema: str
    description: str = ""
    required: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "schema": self.schema,
                "description": self.description, "required": bool(self.required)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Port":
        raw = _object(value, "port")
        for name in ("name", "schema", "description", "required"):
            if name not in raw:
                raise ValueError("port.%s is required" % name)
        return cls(str(raw["name"]), str(raw["schema"]), str(raw["description"]), bool(raw["required"]))


def _ports(raw: Any) -> List[Port]:
    return [Port.from_dict(item) for item in (raw or [])]


@dataclass
class ValueEnvelope(ProtocolRecord):
    """值的可用性：`state` 说有没有，`value` 只在 ready 时出现，`reason` 说不 ready 怎么解锁。"""
    KIND: ClassVar[str] = "value_envelope"
    state: str = "ready"
    value: Optional[TypedValue] = None
    derivation: Optional[Dict[str, Any]] = None
    receipt: Optional[Dict[str, Any]] = None
    reason: Optional[str] = None

    def validate(self) -> List[str]:
        errors: List[str] = []
        if self.state not in VALUE_STATES:
            errors.append("invalid_state")
        if self.state == "ready" and self.value is None:
            errors.append("value_required_for_ready_state")
        if self.state != "ready" and self.value is not None:
            errors.append("value_for_non_ready_state")
        return errors

    @classmethod
    def _DECODERS(cls) -> Dict[str, Callable[[Any], Any]]:
        return {"value": TypedValue.from_dict}


@dataclass
class CapabilityClaim(ProtocolRecord):
    """组件对某次操作的能力声明与权威边界（Rust `CapabilityClaim`，**没有** schema 字段）。"""
    KIND: ClassVar[str] = CAPABILITY_CLAIM_KIND
    id: str = ""
    component: str = ""
    authority: str = ""
    operation: Optional[str] = None
    inputs: List[Port] = field(default_factory=list)
    output: Optional[Port] = None
    evidence: List[str] = field(default_factory=list)

    @classmethod
    def _DECODERS(cls) -> Dict[str, Callable[[Any], Any]]:
        return {"inputs": _ports, "output": Port.from_dict}


@dataclass
class EvidenceReceipt(ProtocolRecord):
    """把交出的值与推导 / 执行见证绑在一起（Rust `EvidenceReceipt`）。"""
    KIND: ClassVar[str] = "evidence_receipt"
    id: str = ""
    producer: str = ""
    value: Optional[ValueEnvelope] = None
    derivation: Optional[Dict[str, Any]] = None
    execution: Optional[Dict[str, Any]] = None

    @classmethod
    def _DECODERS(cls) -> Dict[str, Callable[[Any], Any]]:
        return {"value": ValueEnvelope.from_dict}


@dataclass
class ComponentError(ProtocolRecord):
    """一次失败交互的类型化错误（Rust `ComponentError`：code / message / retryable 必填）。"""
    KIND: ClassVar[str] = COMPONENT_ERROR_KIND
    code: str = ""
    message: str = ""
    retryable: bool = False
    path: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChannelMessage(ProtocolRecord):
    """一条通道消息：`channel` + `id` + `operation` 定位，输入输出都是值信封。"""
    KIND: ClassVar[str] = "channel_message"
    channel: str = ""
    id: str = ""
    operation: str = ""
    inputs: Dict[str, ValueEnvelope] = field(default_factory=dict)
    outputs: Dict[str, ValueEnvelope] = field(default_factory=dict)
    extensions: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> List[str]:
        errors: List[str] = []
        if not self.channel.strip():
            errors.append("channel_missing")
        if not self.id.strip():
            errors.append("id_missing")
        if not self.operation.strip():
            errors.append("operation_missing")
        return errors

    @classmethod
    def _DECODERS(cls) -> Dict[str, Callable[[Any], Any]]:
        def _bag(raw: Any) -> Dict[str, ValueEnvelope]:
            return {name: ValueEnvelope.from_dict(item) for name, item in (raw or {}).items()}
        return {"inputs": _bag, "outputs": _bag}


@dataclass
class ComponentEnvelope(ProtocolRecord):
    """组件请求 / 响应的公共信封（Rust `ComponentEnvelope`）：`message` 是必填的通道消息。"""
    KIND: ClassVar[str] = "component_envelope"
    component: str = ""
    version: str = ""
    message: Optional[ChannelMessage] = None
    capabilities: List[CapabilityClaim] = field(default_factory=list)
    evidence: List[EvidenceReceipt] = field(default_factory=list)
    error: Optional[ComponentError] = None
    extensions: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> List[str]:
        errors: List[str] = []
        if not self.component.strip():
            errors.append("component_missing")
        if not self.version.strip():
            errors.append("version_missing")
        if self.message is None:
            errors.append("message_required")
        else:
            errors.extend("message." + item for item in self.message.validate())
        return errors

    @classmethod
    def _DECODERS(cls) -> Dict[str, Callable[[Any], Any]]:
        return {"message": ChannelMessage.from_dict,
                "error": ComponentError.from_dict,
                "capabilities": lambda raw: [CapabilityClaim.from_dict(x) for x in (raw or [])],
                "evidence": lambda raw: [EvidenceReceipt.from_dict(x) for x in (raw or [])]}


T = TypeVar("T")


def dumps(value: Any) -> str:
    return _json(value.to_dict() if hasattr(value, "to_dict") else value)


def loads(text: str, cls: Type[T]) -> T:
    raw = json.loads(text)
    if not hasattr(cls, "from_dict"):
        raise TypeError("cls must provide from_dict")
    return cls.from_dict(raw)  # type: ignore[no-any-return]


def validate_root_protocol(kind: str, value: Mapping[str, Any]) -> List[str]:
    """Validate a Rust-owned root protocol artifact against its snapshot."""
    return validate_root(kind, value)


_RECORD_BY_KIND: Dict[str, Any] = {}


def _records() -> Dict[str, Any]:
    """kind → 记录类（映射由类的 KIND 自己声明，Python 不再抄一份名单）。"""
    global _RECORD_BY_KIND
    if not _RECORD_BY_KIND:
        _RECORD_BY_KIND = {cls.KIND: cls for cls in (ComponentEnvelope, ChannelMessage,
                                                    ValueEnvelope, EvidenceReceipt)}
    return _RECORD_BY_KIND


def validate(value: Any) -> List[str]:
    """结构自检：对象自带 `validate()` 就用它，否则按 schema id 找回类型再解一遍。

    认不出的 schema 一律 `unknown_schema` —— 不猜它属于哪一族。
    """
    if hasattr(value, "validate"):
        return value.validate()
    if not isinstance(value, Mapping):
        return ["value_not_object"]
    wanted = value.get("schema")
    for kind, cls in _records().items():
        if wanted == _schema_id(kind):
            try:
                cls.from_dict(value)
            except (TypeError, ValueError, KeyError) as exc:
                return [str(exc)]
            return []
    return ["unknown_schema"]


def backend_request_profile(request: Mapping[str, Any], *, attempt: Optional[str] = None) -> Dict[str, Any]:
    """Upgrade an atlas.backend_request/1 wire object additively."""
    out = dict(request)
    protocol = dict(out.get("protocol") or {})
    protocol.setdefault("channel", "backend")
    protocol.setdefault("operation", "backend.request")
    protocol.setdefault("input_schema", SCHEMA_BACKEND_REQUEST)
    protocol.setdefault("output_schema", SCHEMA_BACKEND_RESULT)
    protocol.setdefault("request_digest", "sha256:" + __import__("hashlib").sha256(_json(request).encode()).hexdigest())
    if attempt is not None:
        protocol["attempt"] = attempt
    out["protocol"] = protocol
    return out


def backend_result_profile(result: Mapping[str, Any], request: Optional[Mapping[str, Any]] = None,
                           *, attempt: Optional[str] = None,
                           resource_metadata: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Add receipt and digest metadata while preserving legacy result fields."""
    out = dict(result)
    protocol = dict(out.get("protocol") or {})
    protocol.setdefault("channel", "backend")
    protocol.setdefault("operation", "backend.result")
    protocol.setdefault("input_schema", SCHEMA_BACKEND_REQUEST)
    protocol.setdefault("output_schema", SCHEMA_BACKEND_RESULT)
    if request is not None:
        request_profile = request.get("protocol") or {}
        protocol.setdefault("request_digest", request_profile.get("request_digest"))
    if attempt is not None:
        protocol["attempt"] = attempt
    if resource_metadata:
        protocol["resource_metadata"] = dict(resource_metadata)
    protocol.setdefault("result_digest", "sha256:" + __import__("hashlib").sha256(_json(result).encode()).hexdigest())
    protocol.setdefault("evidence_receipt", {"request_digest": protocol.get("request_digest"),
                                              "result_digest": protocol["result_digest"],
                                              "attempt": protocol.get("attempt")})
    out["protocol"] = protocol
    return out
