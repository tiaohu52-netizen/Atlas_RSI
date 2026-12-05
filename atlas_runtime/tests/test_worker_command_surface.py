"""tests/test_worker_command_surface.py -- `atlas model` 命令面（op=command）的可调用性闸

这个闸守的是一句话：**`atlas model --list` 列出来的命令，就能真的调。**

覆盖：
  S1 枚举不变量：清单里每条 api 命令要么接得了（这里有真实调用），要么以
     「暂时接不了：<原因>」出现 —— advertised-and-dead 必须为 0。
  S2 逐条可调用：必须修好的 12 条命令各有一条真实调用（走 op_command）。
  S3 零参命令：unavailable_adapters / schema_family 接得了，报错不再说假话。
  S4 传输层 out 是**文件**；库层 out 的**目录**语义不变（另有测试钉住）。
  S5 profile / attach 以 blocked + 原因出现；调用时得到点名原因的错误。
  S6 端到端：geometry → `atlas worker resolve`；scene → `atlas space check`。

**数值验收一律 CPU**：这里只用合成适配器（synth:dense），不占 GPU、不装真模型。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
PYTHON_DIR = os.path.join(PKG_PARENT, "python")
for _p in (RUNTIME, PKG_PARENT, PYTHON_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import worker_op_command as command_surface  # noqa: E402
from atlas_runtime import api  # noqa: E402

#: 合成适配器：不需要真模型，CPU 上毫秒级完成。
SPEC = "synth:dense"
#: 本地构建的 Rust 二进制（端到端用；没有就跳过，不假装跑过）。
ATLAS_BIN = os.path.join(PKG_PARENT, "target", "debug", "atlas")

#: 本批必须修好的 12 条（契约第 2 节）：每条都有一条真实调用测试。
MUST_WORK = [
    "adapters", "ask", "capture", "check", "declare", "describe_attachment",
    "geometry", "judge", "report", "scene", "schema_family", "unavailable_adapters",
]
#: 本批不修、只诚实标 blocked 的两条（各自有原因，不许假装可用）。
MUST_BE_BLOCKED = ["attach", "profile"]


class _Session:
    """worker 会话替身：op_command 只需要一个能挂退出码的对象。"""

    def __init__(self) -> None:
        self.exit_code = 0


def _tap_declaration() -> dict:
    """一份采集抽头声明（显式切片，真实前向）。"""
    return {"schema": "atlas.capture.taps/1", "taps": [{
        "id": "o0", "tensor": "activation:model.layers.0.self_attn.o_proj",
        "selectors": [{"axis": "dim", "index": {"range": {"start": 0, "end": 7}}}],
        "when": {"event": "forward", "phase": "before"},
        "payload": {"mode": "summary", "max_bytes": 0},
        "summary": ["mean", "norm", "numel"], "meta": {}}]}


def _write_plan(path) -> str:
    path.write_text(json.dumps({"nodes": [
        {"id": "n1", "target": "attention-like", "target_kind": "role"}]}),
        encoding="utf-8")
    return str(path)


def _run(name, args, out_path):
    """真的调一次命令面（走 op_command）：返回响应行。"""
    payload = dict(args)
    payload["out"] = str(out_path)
    session = _Session()
    rows = command_surface.op_command(
        session, {"op": "command", "command": name, "args": payload})
    assert session.exit_code == 0
    assert rows and rows[-1].get("done")
    return rows


@pytest.fixture(scope="module")
def snapshot_dir(tmp_path_factory):
    """一份能进场景/判据/报告的快照目录（声明 + 一个 bundle）。"""
    from atlas_runtime.contract import Bundle, Caliber, Provenance, Snapshot
    folder = tmp_path_factory.mktemp("snapshot")
    api.declare(SPEC, device="cpu", out=str(folder))
    snap = Snapshot(str(folder), "unit", {"name": "unit"})
    snap.put(Bundle(key="readout.hit", value=0.5, kind="scalar", unit="probability",
                    caliber=Caliber(estimator="unit", rowset="unit", n=1,
                                    aggregation="mean_over_positions", scope="n/a"),
                    provenance=Provenance(script="unit"), meta={}))
    snap.save()
    return folder


def _calls(tmp_path, snapshot_dir):
    """每条命令的真实调用（清单里的每条都得在这儿有落点）。"""
    plan = _write_plan(tmp_path / "plan.json")
    tap = _tap_declaration()
    folder = str(snapshot_dir)
    return {
        "adapters": lambda out: _run("adapters", {"include_unavailable": True}, out),
        "ask": lambda out: _run("ask", {"snapshot_dir": folder, "question": "命中率"}, out),
        "capture": lambda out: _run("capture", {"spec": SPEC, "declaration": tap,
                                                "input_ids": [1, 2, 3]}, out),
        "check": lambda out: _run("check", {"artifact": folder}, out),
        "declare": lambda out: _run("declare", {"spec": SPEC, "device": "cpu"}, out),
        "describe_attachment": lambda out: _run("describe_attachment",
                                                 {"spec": SPEC, "plan": plan}, out),
        "geometry": lambda out: _run("geometry", {"spec": SPEC, "device": "cpu"}, out),
        "judge": lambda out: _run("judge", {"snapshot_dir": folder}, out),
        "report": lambda out: _run("report", {"snapshot_dir": folder}, out),
        "scene": lambda out: _run("scene", {"snapshot_dir": folder}, out),
        "schema_family": lambda out: _run("schema_family", {}, out),
        "unavailable_adapters": lambda out: _run("unavailable_adapters", {}, out),
    }


# --------------------------------------------------------------------------- S1
def test_api_inventory_lists_every_command_with_its_status():
    items = command_surface._api_inventory()
    assert items, "api 清单空了：命令面一条都列不出来"
    for item in items:
        assert set(item) >= {"command", "required", "optional", "blocked"}
        assert item["command"]


def test_inventory_splits_into_callable_and_blocked_exactly(tmp_path, snapshot_dir):
    """接得了的**正好**是必须修好的 12 条；接不了的是那 2 条（各有原因）。"""
    listed = {item["command"]: item for item in command_surface._api_inventory()}
    callable_now = sorted(name for name, item in listed.items() if not item["blocked"])
    blocked_now = sorted(name for name, item in listed.items() if item["blocked"])
    assert callable_now == sorted(MUST_WORK)
    assert blocked_now == sorted(MUST_BE_BLOCKED)


def test_no_api_command_is_advertised_without_a_real_call(tmp_path, snapshot_dir):
    """闸门：清单里接得了的命令必须在这里有真实调用（advertised-and-dead = 0）。"""
    listed = {item["command"]: item for item in command_surface._api_inventory()}
    calls = _calls(tmp_path, snapshot_dir)
    for name, item in listed.items():
        if item["blocked"]:
            assert item["blocked"].strip(), "%s 接不了却没写原因" % name
            assert name not in calls, "%s 说接不了，却又有真实调用" % name
        else:
            assert name in calls, "%s 列出来了却没有真实调用测试" % name
    for name in calls:
        assert name in listed, "%s 有真实调用却不在清单里" % name


# --------------------------------------------------------------------------- S2
@pytest.mark.parametrize("name", MUST_WORK)
def test_each_listed_command_really_runs(name, tmp_path, snapshot_dir):
    out = tmp_path / ("%s.json" % name)
    _calls(tmp_path, snapshot_dir)[name](out)
    assert out.is_file(), "%s 没有落盘" % name
    if name != "report":
        json.loads(out.read_text(encoding="utf-8"))


def test_report_returns_text_not_a_json_document(tmp_path, snapshot_dir):
    out = tmp_path / "report.txt"
    _run("report", {"snapshot_dir": str(snapshot_dir)}, out)
    text = out.read_text(encoding="utf-8")
    assert "模型：" in text


# --------------------------------------------------------------------------- S3
def test_zero_parameter_commands_are_callable_and_listed(tmp_path):
    listed = {item["command"]: item for item in command_surface._api_inventory()}
    for name in ("unavailable_adapters", "schema_family"):
        assert name in listed, "%s 是零参命令，不该被藏起来" % name
        assert not listed[name]["blocked"], "%s 不该被标成接不了" % name
        out = tmp_path / ("%s.json" % name)
        _run(name, {}, out)
        assert out.is_file()
        json.loads(out.read_text(encoding="utf-8"))


def test_zero_parameter_error_does_not_claim_var_kwargs():
    with pytest.raises(command_surface.CommandProblem) as excinfo:
        command_surface.op_command(_Session(), {"op": "command", "command": "schema_family",
                                                "args": {"nope": 1}})
    message = str(excinfo.value)
    assert "**kwargs" not in message, "零参命令报错说形参里有 **kwargs —— 假话"
    assert "nope" in message


# --------------------------------------------------------------------------- S4
def test_transport_out_is_a_file_not_a_directory(tmp_path, snapshot_dir):
    for name, args in (("declare", {"spec": SPEC, "device": "cpu"}),
                        ("geometry", {"spec": SPEC, "device": "cpu"}),
                        ("capture", {"spec": SPEC, "declaration": _tap_declaration(),
                                     "input_ids": [1, 2, 3]}),
                        ("scene", {"snapshot_dir": str(snapshot_dir)})):
        out = tmp_path / ("%s.out.json" % name)
        _run(name, args, out)
        assert out.is_file(), "%s 的传输层 out 必须是文件" % name
        json.loads(out.read_text(encoding="utf-8"))


def test_transport_out_is_not_given_to_the_library(tmp_path):
    """传输层的 out 绝不进库层：否则 declare 会把文件路径当目录建出来。"""
    out = tmp_path / "decl.json"
    _run("declare", {"spec": SPEC, "device": "cpu"}, out)
    assert out.is_file()
    assert not (tmp_path / "declaration.json").exists()


def test_library_out_keeps_its_directory_semantics(tmp_path):
    """库层的 out 是**目录**（declare / geometry）：命令面改了传输层，库层没改。"""
    folder = tmp_path / "lib"
    api.declare(SPEC, device="cpu", out=str(folder))
    assert (folder / "declaration.json").is_file()
    geometry_folder = tmp_path / "geom"
    api.geometry(SPEC, device="cpu", out=str(geometry_folder))
    assert (geometry_folder / "intervention_geometry.json").is_file()


def test_library_directory_output_is_requested_with_out_dir(tmp_path):
    folder = tmp_path / "snap"
    out = tmp_path / "decl.json"
    _run("declare", {"spec": SPEC, "device": "cpu", "out_dir": str(folder)}, out)
    assert (folder / "declaration.json").is_file()
    assert out.is_file()


def test_out_dir_without_a_library_out_parameter_is_named(tmp_path):
    with pytest.raises(command_surface.CommandProblem) as excinfo:
        command_surface.op_command(_Session(), {
            "op": "command", "command": "scene",
            "args": {"snapshot_dir": str(tmp_path), "out_dir": str(tmp_path / "x"),
                     "out": str(tmp_path / "y.json")}})
    assert "out_dir" in str(excinfo.value)


def test_missing_transport_out_is_named():
    with pytest.raises(command_surface.CommandProblem) as excinfo:
        command_surface.op_command(_Session(), {"op": "command", "command": "adapters",
                                                "args": {}})
    assert "落盘" in str(excinfo.value)


# --------------------------------------------------------------------------- S5
@pytest.mark.parametrize("name", MUST_BE_BLOCKED)
def test_blocked_commands_report_their_reason(name, tmp_path):
    listed = {item["command"]: item for item in command_surface._api_inventory()}
    assert listed[name]["blocked"].strip(), "%s 接不了却没写原因" % name
    with pytest.raises(command_surface.CommandProblem) as excinfo:
        command_surface.op_command(_Session(), {
            "op": "command", "command": name,
            "args": {"spec": SPEC, "out": str(tmp_path / "x.json")}})
    message = str(excinfo.value)
    assert "暂时接不了" in message
    assert "IsADirectoryError" not in message
    assert "not JSON serializable" not in message


def test_list_output_never_claims_a_blocked_command_can_write_out(capsys):
    command_surface._print_inventory()
    text = capsys.readouterr().err
    for item in command_surface._api_inventory():
        assert item["command"] in text, "%s 没出现在清单里" % item["command"]
    for line in text.splitlines():
        if "暂时接不了" in line:
            assert "返回值落盘到 args.out" not in line, line
    assert "返回值落盘到 args.out" in text


# --------------------------------------------------------------------------- S6
@pytest.mark.skipif(not os.path.exists(ATLAS_BIN), reason="需要本地构建的 atlas 二进制")
def test_geometry_output_feeds_worker_resolve(tmp_path):
    out = tmp_path / "geometry.json"
    _run("geometry", {"spec": SPEC, "device": "cpu"}, out)
    result = subprocess.run(
        [ATLAS_BIN, "worker", "resolve", "--geometry", str(out),
         "--primitive", json.dumps({"primitive": "ablate", "target": "layer.L0"})],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    plan = json.loads(result.stdout)
    assert plan.get("schema")
    assert plan.get("primitives")


@pytest.mark.skipif(not os.path.exists(ATLAS_BIN), reason="需要本地构建的 atlas 二进制")
def test_scene_output_feeds_space_check(tmp_path, snapshot_dir):
    out = tmp_path / "space.json"
    _run("scene", {"snapshot_dir": str(snapshot_dir)}, out)
    result = subprocess.run([ATLAS_BIN, "space", "check", str(out)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


# --------------------------------------------------------------------------- S7
#: 类型合法的占位值（键是 worker_arg_types 的类型词）：这条闸测的是「缺件」，
#: 不是「类型」，所以按注解给最小合法值，让校验能走到缺件判定。
_PLACEHOLDER_BY_KIND = {
    "string": "w165-placeholder",
    "integer": 0,
    "number": 0.0,
    "boolean": False,
    "array": [],
    "object": {},
    "null": None,
}


def _legal_value(kinds_module, fn, field):
    """字段的合法占位值；注解判不了（``Any`` / 自定义类）就退回 None（类型层不判）。"""
    expected = kinds_module.expected_of(kinds_module._signature_expected(fn).get(field))
    if expected is None:
        return None
    for kind in kinds_module._ORDER:
        if kind in expected[0]:
            return _PLACEHOLDER_BY_KIND[kind]
    return None


def test_every_callable_api_command_declares_the_transport_out(tmp_path):
    """G4 闸：清单公布的必填字段就是运行时判缺的字段。

    判据不比对两份表：拿清单里的 ``required`` 造一份 args 过运行时校验
    （``_api_kwargs``）。任何一条命令「按清单照抄」仍被判缺件，这条就红；
    把 ``_ApiSignature.command_required`` 换回库层 ``required`` 也会红（清单没有 out）。
    """
    kinds_module = command_surface.arg_types
    listed = {item["command"]: item for item in command_surface._api_inventory()}
    assert listed, "api 清单空了：这条闸就没在测任何命令"
    for name, item in listed.items():
        if item["blocked"]:
            continue
        assert command_surface.TRANSPORT_OUT in item["required"], (
            "%s 没有把 %s 公布成必填：%s"
            % (name, command_surface.TRANSPORT_OUT, item["required"]))
        fn = command_surface._api_function(name)
        assert fn is not None, "%s 在清单里却找不到函数" % name
        declared = {}
        for field in item["required"]:
            if field == command_surface.TRANSPORT_OUT:
                declared[field] = str(tmp_path / ("%s.json" % name))
            elif field == command_surface.LIBRARY_OUT:
                declared[field] = _legal_value(kinds_module, fn, command_surface.TRANSPORT_OUT)
            else:
                declared[field] = _legal_value(kinds_module, fn, field)
        try:
            command_surface._api_kwargs(fn, declared, name)
        except command_surface.CommandProblem as problem:
            raise AssertionError(
                "%s 按清单必填照抄仍被判缺件：%s（清单 required=%s）"
                % (name, problem, item["required"]))
