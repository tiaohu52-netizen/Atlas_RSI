"""``worker_op_command`` 的类型点名层：字段类型不对时点名到字段。

**为什么单列一层**：缺字段 / 多字段 / 未知命令已经逐条点名；「类型」这一路以前没有
对称处理 —— JSON 数组进 ``str`` 形参会经 ``%`` / ``str()`` 静默变成 ``'[1, 2]'``，
布尔进路径形参则把 ``TypeError: expected str, bytes or os.PathLike object`` 连同
Python 内部帧（``File "<frozen posixpath>", line 418, in abspath``）一起吐给用户。
这里在**调用前**按形参注解判一次 JSON 类型，消息与 MCP 面同一措辞
（``crates/atlas-cli/src/agent/serve/tools/dispatch/thin.rs`` 的 ``precheck_tagged`` /
``inspect``，``envelope.rs`` 的 ``rejection``）：

    字段 `artifact` 的类型不对：收到布尔值 true，需要字符串

**只判白名单里的简单注解**（str / bool / int / float / Path / list / dict /
Optional / Union）：``Any``、自定义类、``Sequence`` / ``Tuple`` / ``Literal`` 等一律
不判 —— 与 MCP 面 ``precheck_tagged`` 的保守设计同一条原则：**宁可漏判，不误伤**。
注解解析不了（模块缺 import 让 ``get_type_hints`` 抛 ``NameError``）同样退回「不判」，
命令照旧可调。

**消息不进 Python 栈**：这类问题的 message 已经点名到字段与修法，不需要再附 traceback
最后一帧。抛出的 ``CommandProblem`` 因此带 ``no_frame = True``，
``worker_protocol.error_line`` 见到它就不再拼 ``| File "..."``（既有那些需要帧定位的
错误不受影响：没有这个属性的异常照旧附帧）。
"""
from __future__ import annotations

import dataclasses
import inspect
import typing
from typing import Any, Dict, FrozenSet, Optional, Tuple

STRING = "string"
INTEGER = "integer"
NUMBER = "number"
BOOLEAN = "boolean"
ARRAY = "array"
OBJECT = "object"
NULL = "null"

#: 类型词表与 MCP 面（thin.rs 的 kind_word）逐字一致。
_WORDS = {STRING: "字符串", INTEGER: "整数", NUMBER: "数字",
          BOOLEAN: "布尔值", ARRAY: "数组", OBJECT: "对象", NULL: "null"}
#: 联合类型的书写顺序：与 kinds_text 的枚举顺序一致，不随请求变化。
_ORDER = (STRING, INTEGER, NUMBER, BOOLEAN, ARRAY, OBJECT, NULL)

STRING_KINDS: Tuple[FrozenSet[str], Tuple[str, ...]] = (
    frozenset({STRING}), (_WORDS[STRING],))


def json_kind(value: Any) -> str:
    """一个已解析成 Python 值的 JSON 取值 → 它属于哪一类 JSON 类型。"""
    if value is None:
        return NULL
    if isinstance(value, bool):          # 先判 bool：Python 里它是 int 的子类
        return BOOLEAN
    if isinstance(value, int):
        return INTEGER
    if isinstance(value, float):
        return NUMBER
    if isinstance(value, str):
        return STRING
    if isinstance(value, (list, tuple)):
        return ARRAY
    if isinstance(value, dict):
        return OBJECT
    return type(value).__name__


def expected_of(annotation: Any) -> Optional[Tuple[FrozenSet[str], Tuple[str, ...]]]:
    """形参注解 → (可接受的 JSON 类型集合, 中文类型词)；判不了返回 ``None``。"""
    if annotation is inspect.Parameter.empty or annotation is None:
        return None
    if isinstance(annotation, str):
        # PEP 563 的字符串注解没有解析成功：不判（宁可漏判）。
        return None
    if annotation in (typing.Any, object):
        return None
    if annotation is type(None):
        return frozenset({NULL}), (_WORDS[NULL],)
    if annotation is bool:
        return frozenset({BOOLEAN}), (_WORDS[BOOLEAN],)
    if annotation is int:
        return frozenset({INTEGER}), (_WORDS[INTEGER],)
    if annotation is float:
        # int 是合法的 float 取值：报「需要数字」，不写「整数 或 数字」。
        return frozenset({INTEGER, NUMBER}), (_WORDS[NUMBER],)
    if annotation is str:
        return STRING_KINDS
    if getattr(annotation, "__module__", "") == "pathlib" and getattr(
            annotation, "__name__", "") in ("Path", "PosixPath", "WindowsPath", "PurePath"):
        return STRING_KINDS
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is typing.Union:
        kinds = set()
        for branch in args:
            sub = expected_of(branch)
            if sub is None:
                return None
            kinds |= set(sub[0])
        return frozenset(kinds), tuple(_WORDS[kind] for kind in _ORDER if kind in kinds)
    if origin is list:
        return frozenset({ARRAY}), (_WORDS[ARRAY],)
    if origin is dict:
        return frozenset({OBJECT}), (_WORDS[OBJECT],)
    return None


def _brief(text: str) -> str:
    """超长字符串只留前 80 个字符：消息要点名，不搬运整段载荷。"""
    if len(text) <= 80:
        return text
    return text[:80] + "…"


def arrived_of(value: Any) -> str:
    """收到的值按中文读法说：类型加字面量（与 MCP 面 received 同一词表）。"""
    kind = json_kind(value)
    if kind == NULL:
        return "null"
    if kind == BOOLEAN:
        return "布尔值 %s" % ("true" if value else "false")
    if kind == INTEGER:
        return "整数 %d" % value
    if kind == NUMBER:
        return "浮点数 %r" % value
    if kind == STRING:
        return '字符串 "%s"' % _brief(value)
    if kind == ARRAY:
        return "数组"
    if kind == OBJECT:
        return "对象"
    return "%s %r" % (kind, value)


def mismatch(field: str, value: Any,
             expected: Tuple[FrozenSet[str], Tuple[str, ...]]) -> Optional[str]:
    """一个字段的类型判定：合法 ``None``，不合法是中文拒绝理由。"""
    kinds, words = expected
    if json_kind(value) in kinds:
        return None
    return "字段 `%s` 的类型不对：收到%s，需要%s" % (
        field, arrived_of(value), " 或 ".join(words))


def _refuse(problem_class: Any, detail: str) -> None:
    """点名并拒绝。``no_frame`` 让 error_line 不再拼 Python 内部帧（message 已自述）。"""
    problem = problem_class(detail)
    problem.no_frame = True
    raise problem


def _dataclass_expected(spec: Any) -> Dict[str, Any]:
    """字段名 → 注解；注解整体解析不了就退回字段自身的 ``type``（可能是字符串）。"""
    try:
        hints = typing.get_type_hints(spec)
    except Exception:                       # noqa: BLE001 - 注解解析失败不是命令的错
        hints = {}
    return {field.name: hints.get(field.name, field.type) for field in dataclasses.fields(spec)}


def _signature_expected(fn: Any) -> Dict[str, Any]:
    """形参名 → 注解；``get_type_hints`` 失败时退回原始注解（可能是字符串）。"""
    try:
        hints = typing.get_type_hints(fn)
    except Exception:                       # noqa: BLE001
        hints = {}
    return {name: hints.get(name, parameter.annotation)
            for name, parameter in inspect.signature(fn).parameters.items()}


def check_dataclass(spec: Any, given: Dict[str, Any], problem_class: Any) -> None:
    """命令（``main(<XxxArgs>)`` 的 dataclass 入参）的字段类型点名。"""
    expected = _dataclass_expected(spec)
    for name in sorted(given):
        sub = expected_of(expected.get(name))
        if sub is None:
            continue
        detail = mismatch(name, given[name], sub)
        if detail is not None:
            _refuse(problem_class, detail)


def check_api(fn: Any, given: Dict[str, Any], transport_out: Any, problem_class: Any) -> None:
    """api 函数的关键字入参类型点名；传输层 ``out``（文件路径）也只认字符串。"""
    expected = _signature_expected(fn)
    if transport_out is not None and not isinstance(transport_out, str):
        _refuse(problem_class, "字段 `out` 的类型不对：收到%s，需要字符串"
                % arrived_of(transport_out))
    for name in sorted(given):
        if name == "out":
            # 传输层的 out 是**文件路径**（op_command 自己消费）：只认字符串。
            sub = STRING_KINDS
        elif name == "out_dir":
            # 库层的 out（目录语义）在命令面叫 out_dir：按 out 的注解判。
            sub = expected_of(expected.get("out"))
        else:
            sub = expected_of(expected.get(name))
        if sub is None:
            continue
        detail = mismatch(name, given[name], sub)
        if detail is not None:
            _refuse(problem_class, detail)


def build_dataclass(spec: Any, given: Dict[str, Any], problem_class: Any) -> Any:
    """类型点名 + 构造 dataclass 入参（缺字段 / 多字段由调用方先判）。"""
    check_dataclass(spec, given, problem_class)
    return spec(**{name: given[name] for name in given})


def build_api_kwargs(fn: Any, given: Dict[str, Any], kwargs: Dict[str, Any],
                     transport_out: Any, problem_class: Any) -> Tuple[Dict[str, Any], str]:
    """类型点名 + 交回 (库层 kwargs, 传输层落盘路径)。"""
    check_api(fn, given, transport_out, problem_class)
    return kwargs, str(transport_out or "")
