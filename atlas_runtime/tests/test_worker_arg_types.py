"""tests/test_worker_arg_types.py -- CLI api 面的类型点名闸。

守一句话：**字段类型不对时点名到字段，不静默字符串化，不吐 Python 内部栈。**

措辞与 MCP 面（`thin.rs` 的 `precheck_tagged` / `inspect`、`envelope.rs` 的 `rejection`）
对齐：`字段 `x` 的类型不对：收到布尔值 true，需要字符串`。

同时钉住两件「不许误伤」：
  - 已经点名很好的三条（缺字段 / 多字段 / 未知命令）仍按原样点名（措辞由 op_command 拥有，
    这里只断言「哪一类、点了哪个键」，不把别人的契约文本抄进本测试）；
  - 注解判不了（Any / Sequence / 自定义类 / 解析失败的字符串注解）就**不判**，命令照旧可调。
"""
from __future__ import annotations

import dataclasses
import os
import sys
from typing import Any, Optional, Sequence

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
PYTHON_DIR = os.path.join(PKG_PARENT, "python")
for _p in (RUNTIME, PKG_PARENT, PYTHON_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import worker_arg_types as arg_types  # noqa: E402
import worker_op_command as command_surface  # noqa: E402
from worker_protocol import error_line  # noqa: E402

#: api 命令的传输层落盘路径占位：校验层要求它（必填与否由 op_command 决定），
#: 这里只负责让请求走到类型判断，不测「out 是否必填」。
_API_OUT = "unused.json"


class _Session:
    """worker 会话替身：op_command 只需要一个能挂退出码的对象。"""

    def __init__(self) -> None:
        self.exit_code = 0


def _payload(args):
    payload = dict(args)
    payload.setdefault("out", _API_OUT)
    return payload


def _problem(name, args):
    """走 op_command 判一次：被拒时返回那条 CommandProblem。"""
    with pytest.raises(command_surface.CommandProblem) as info:
        command_surface.op_command(_Session(), {"op": "command", "command": name,
                                                "args": _payload(args)})
    return info.value


def _error_message(name, args):
    """复现 worker 的发射路径：**在 except 块里**调 error_line（此时 exc_info 才非空）。"""
    try:
        command_surface.op_command(_Session(), {"op": "command", "command": name,
                                               "args": _payload(args)})
    except command_surface.CommandProblem as problem:
        return error_line(problem)["error"]["message"]
    raise AssertionError("本该被拒的请求通过了")


# --------------------------------------------------------------------------- 类型点名
def test_string_field_receives_boolean_names_the_field():
    problem = _problem("check", {"artifact": True})
    assert str(problem) == "字段 `artifact` 的类型不对：收到布尔值 true，需要字符串"
    assert getattr(problem, "no_frame", False) is True


def test_string_field_receives_array_is_not_stringified():
    """`[1, 2]` 不许变成 `"[1, 2]"` 再往下走：在调用前就点名。"""
    problem = _problem("declare", {"spec": [1, 2]})
    assert str(problem) == "字段 `spec` 的类型不对：收到数组，需要字符串"


def test_boolean_field_receives_string_names_the_field():
    problem = _problem("adapters", {"include_unavailable": "yes"})
    assert str(problem) == '字段 `include_unavailable` 的类型不对：收到字符串 "yes"，需要布尔值'


def test_string_field_receives_boolean_in_a_dataclass_command():
    problem = _problem("run_plan", {"model": True, "n": 1, "cut": 8, "device": "cpu"})
    assert str(problem) == "字段 `model` 的类型不对：收到布尔值 true，需要字符串"


def test_integer_field_receives_string_names_the_field():
    problem = _problem("run_plan", {"model": "synth:dense", "n": "7", "cut": 8, "device": "cpu"})
    assert str(problem) == '字段 `n` 的类型不对：收到字符串 "7"，需要整数'


def test_optional_list_names_both_acceptable_kinds():
    problem = _problem("run_plan", {"model": "synth:dense", "n": 1, "cut": 8, "device": "cpu",
                                   "input_ids": "x"})
    assert str(problem) == '字段 `input_ids` 的类型不对：收到字符串 "x"，需要数组 或 null'


def test_transport_out_must_be_a_file_path_string():
    """传输层 out 是文件路径：以前 `str(123)` 会静默写出一个叫 123 的文件。"""
    problem = _problem("adapters", {"include_unavailable": True, "out": 123})
    assert str(problem) == "字段 `out` 的类型不对：收到整数 123，需要字符串"


def test_library_out_directory_is_named_by_the_key_the_caller_wrote():
    problem = _problem("declare", {"spec": "synth:dense", "out_dir": 123})
    assert str(problem) == "字段 `out_dir` 的类型不对：收到整数 123，需要字符串"


def test_weighted_union_is_worded_once_per_kind():
    assert arg_types.expected_of(Optional[str]) == (frozenset({"string", "null"}),
                                                   ("字符串", "null"))
    assert arg_types.expected_of(float) == (frozenset({"integer", "number"}), ("数字",))


# --------------------------------------------------------------------------- 不进 Python 栈
def test_type_problem_message_carries_no_python_frame():
    message = _error_message("check", {"artifact": True})
    assert "File " not in message, message
    assert "<frozen" not in message, message


def test_ordinary_problems_still_carry_the_frame():
    """既有错误需要帧定位：不许把这条通路一起关掉。"""
    message = _error_message("declare", {})
    assert "File " in message, message


# --------------------------------------------------------------------------- 已点名的三条仍按原样点名
def test_missing_field_is_still_named():
    problem = _problem("declare", {})
    text = str(problem)
    assert "缺必填入参" in text, text
    assert "spec" in text, text
    assert "类型不对" not in text, text
    assert not getattr(problem, "no_frame", False)


def test_extra_field_is_still_named():
    problem = _problem("declare", {"spec": "synth:dense", "bogus_field": 1})
    text = str(problem)
    assert "不认这些入参键" in text, text
    assert "bogus_field" in text, text
    assert "类型不对" not in text, text


def test_unknown_command_is_still_named():
    problem = _problem("nonexistent_cmd", {})
    text = str(problem)
    assert "里没有命令模块" in text, text
    assert "nonexistent_cmd" in text, text


# --------------------------------------------------------------------------- 保守口径（宁可漏判）
@dataclasses.dataclass
class _Unjudgeable:
    """注解不在白名单：判不了就不判，别误伤合法调用。"""

    anything: Any = None
    sequence: Optional[Sequence[str]] = None
    custom: "Optional[_Custom]" = None


class _Custom:
    """自定义类：请求里到不了这个类型，不判。"""


def test_unjudgeable_annotations_are_never_rejected():
    built = arg_types.build_dataclass(_Unjudgeable, {"anything": [1, 2],
                                                     "sequence": 7, "custom": "x"},
                                       problem_class=command_surface.CommandProblem)
    assert built.anything == [1, 2]
    assert built.sequence == 7


def test_unresolvable_string_annotation_falls_back_to_no_judgement():
    """PEP 563 的字符串注解解析不了时退回「不判」（不是把命令判成不可用）。"""
    assert arg_types.expected_of("Path") is None
    assert arg_types.expected_of("Optional[str]") is None


def test_any_field_in_a_real_command_is_not_judged():
    """`capture` 的 declaration 是 Any（dict 或文件路径）：类型不对不在这里判。"""
    fn = command_surface._api_function("capture")
    kwargs, out = command_surface._api_kwargs(fn, {"spec": "synth:dense",
                                                  "declaration": 1, "input_ids": [1, 2],
                                                  "out": _API_OUT}, "capture")
    assert kwargs["declaration"] == 1

