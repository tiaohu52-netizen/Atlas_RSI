"""``op=command``：把 Python library helpers 作为函数形态操作经唯一 worker 暴露。

Rust ``atlas`` 是唯一 CLI。该 op 仅路由到 ``atlas_runtime.api`` 的显式 API 命名空间，
不构造 ``argv``、不调用 argparse，也不导入历史 ``atlas_runtime.cli``。
Worker 本身是唯一 Python 进程入口，由 ``atlas`` 按 NDJSON 调起。

请求字段经目标函数签名检查：缺少必填字段或传入未知字段都点名报错，不静默补默认。
API 的 L2/L3 不由此 op 执行；模型测量仍由 worker 的 probe/measure/intervene 等 op 完成，
派生算术交给 IR 与 Rust ``atlas compute``。

API 的命令输出写入 stderr；stdout 保留为 NDJSON 响应通道。命令返回码进入 done 行的
``exit_code``，并作为本次 worker 请求的退出状态。
"""
from __future__ import annotations

import contextlib
import dataclasses
import importlib
import inspect
import io
import sys
from typing import Any, Dict, List, Tuple

operation_port_gap = "Listing, command entrypoints and API export have different request and file or stream results."

NAMESPACE = "atlas_runtime.commands"
#: 另一类可达形态：`atlas_runtime.api` 里的函数（typed 关键字入参 + 返回值）。
#: 它没有 argv、也没有 `__main__`，所以同样只能由 worker 调起。
API_NAMESPACE = "atlas_runtime.api"


class CommandProblem(ValueError):
    """请求进不了命令：缺件、多件、名字不对、模块没有函数形态。

    继承 ``ValueError`` 是为了让 worker 现成的 error 行通路（协议 §1.2）原样接住它，
    而不是再造第二种错误形状。
    """


def _module_name(command: Any) -> str:
    """把命令名认成 ``atlas_runtime.commands`` 下的一个模块名。

    只接受**普通标识符**且不以 ``_`` 开头：这不是能力名单，而是不让请求把点、连字符或
    dunder 拼成模块路径去 import 别的东西 —— 那是任意代码执行面，不是"执行一条命令"。
    """
    name = str(command or "")
    if not name.isidentifier() or name.startswith("_"):
        raise CommandProblem(
            "命令名必须是 %s 下的模块名（普通标识符、不以 `_` 开头），收到 %r" % (NAMESPACE, command))
    return "%s.%s" % (NAMESPACE, name)


def _command_entry(module: Any, command: str) -> Tuple[Any, Any]:
    """取出 ``main`` 与它的形参注解（必须是 dataclass）。"""
    entry = getattr(module, "main", None)
    if not callable(entry):
        raise CommandProblem(
            "模块 %s.%s 没有可调用的 `main`：这里的约定是 commands/<名字>.py 提供 "
            "main(<XxxArgs>)，XxxArgs 是 dataclass" % (NAMESPACE, command))
    parameters = list(inspect.signature(entry).parameters.values())
    if len(parameters) != 1:
        raise CommandProblem(
            "`%s.main` 需要恰好一个形参（那份 typed 入参），实际有 %d 个" % (command, len(parameters)))
    name = parameters[0].name
    spec = parameters[0].annotation
    if isinstance(spec, str):
        # `from __future__ import annotations`（PEP 563）下注解是字符串，
        # `dataclasses.is_dataclass('MergeSnapshotArgs')` 必然为假 —— 那会把签名
        # 完全正确的命令误判成「接不了」。在模块命名空间里把它解析成真正的对象。
        import typing

        try:
            spec = typing.get_type_hints(entry).get(name, spec)
        except Exception as exc:                            # noqa: BLE001
            raise CommandProblem(
                "`%s.main` 的形参注解 `%s` 解析不了：%s" % (command, spec, exc)) from exc
    if spec is inspect.Parameter.empty or not dataclasses.is_dataclass(spec):
        raise CommandProblem(
            "`%s.main` 的形参注解不是 dataclass（收到 %r）：请先把它装配成 dataclass 入参，"
            "字段名就是请求里的键" % (command, spec))
    return entry, spec


def _required_fields(spec: Any) -> List[str]:
    return sorted(
        field.name for field in dataclasses.fields(spec)
        if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING)


def _build_args(spec: Any, given: Any, command: str) -> Any:
    if given is None:
        given = {}
    if not isinstance(given, dict):
        raise CommandProblem(
            "请求的 `args` 必须是 JSON 对象（字段名 → 值），收到 %s" % type(given).__name__)
    fields = {field.name for field in dataclasses.fields(spec)}
    missing = sorted(name for name in _required_fields(spec) if name not in given)
    if missing:
        raise CommandProblem(
            "命令 %s 缺必填入参字段：%s（这些字段没有默认值，补上再跑）" % (command, ", ".join(missing)))
    extra = sorted(key for key in given if key not in fields)
    if extra:
        raise CommandProblem(
            "命令 %s 收到 %s 不认的入参键：%s（删掉这些键或改字段名；这里不按位置猜）"
            % (command, spec.__name__, ", ".join(extra)))
    return spec(**{name: given[name] for name in given})


def _inventory() -> List[Dict[str, Any]]:
    """扫出现有命令：``{command, args, required, blocked}``。

    这份清单是**运行时算出来的**，不是抄在源码里的名单 —— 名单会漂，扫出来的不会。
    装不进来的模块也列出来（``blocked`` 写明为什么）：静默少一条命令就等于把它删了。
    """
    import pkgutil

    package = importlib.import_module(NAMESPACE)
    out: List[Dict[str, Any]] = []
    for info in pkgutil.iter_modules(package.__path__):
        if info.name.startswith("_"):
            continue
        item: Dict[str, Any] = {"command": info.name, "args": "", "required": [], "blocked": ""}
        try:
            module = importlib.import_module("%s.%s" % (NAMESPACE, info.name))
            entry = getattr(module, "main", None)
            if not callable(entry):
                item["blocked"] = "没有可调用的 `main(<XxxArgs>)`"
            else:
                # **与真正调用共用同一判定**（`_command_entry`）：清单和调用各判一次，
                # 「清单说能接」和「真的接得上」迟早分叉（PEP 563 那次就是这么漏的）。
                _entry, spec = _command_entry(module, info.name)
                item["args"] = spec.__name__
                item["required"] = _required_fields(spec)
        except CommandProblem as problem:
            item["blocked"] = str(problem)
        except Exception as exc:
            item["blocked"] = "%s: %s" % (type(exc).__name__, exc)
        out.append(item)
    out.sort(key=lambda item: str(item["command"]))
    return out


def inventory() -> Dict[str, Any]:
    """Report the same command entry points that the CLI can dispatch."""
    return {"modules": _inventory(), "api": [
        {"command": name, "required": required, "optional": optional}
        for name, required, optional in _api_inventory()
    ]}


def _print_inventory() -> int:
    """清单给人看，所以走 stderr（stdout 归协议）。返回列出的条数。"""
    items = _inventory()
    print("op=command 能接的两类函数形态（运行时扫出来的，不是抄在源码里的名单）："
          "命名空间 %s 与 %s" % (NAMESPACE, API_NAMESPACE), file=sys.stderr)
    for item in items:
        if item["blocked"]:
            print("  atlas model %-22s  # 暂时接不了：%s" % (item["command"], item["blocked"]),
                  file=sys.stderr)
        else:
            print("  atlas model %-22s  # 入参 %s，必填：%s"
                  % (item["command"], item["args"],
                     ", ".join(item["required"]) if item["required"] else "（无）"),
                  file=sys.stderr)
    for name, required, optional in _api_inventory():
        print("  atlas model %-22s  # api 关键字入参，必填：%s，可选：%s；返回值落盘到 args.out"
              % (name, ", ".join(required) if required else "（无）",
                 ", ".join(optional) if optional else "（无）"), file=sys.stderr)
    print("  其它通路：模型测量用 worker op（ping / declare / probe / observe / measure / "
          "intervene / capture）；算术用 `atlas compute run`。", file=sys.stderr)
    return len(items)


def _api_function(command: str) -> Any:
    """取 `atlas_runtime.api` 里那个函数。

    只认**它自己定义的函数**：`api` 里还 import 了 `json` / `os` / 适配器模块，
    把那些名字当成可调用命令等于把模块命名空间暴露成执行面。
    """
    module = importlib.import_module(API_NAMESPACE)
    target = getattr(module, command, None)
    if not inspect.isfunction(target) or target.__module__ != API_NAMESPACE:
        return None
    return target


def _api_parameters(fn: Any) -> Dict[str, inspect.Parameter]:
    accepted: Dict[str, inspect.Parameter] = {}
    for name, parameter in inspect.signature(fn).parameters.items():
        if parameter.kind in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL):
            return {}
        accepted[name] = parameter
    return accepted


def _api_inventory() -> List[Tuple[str, List[str], List[str]]]:
    import pkgutil  # noqa: F401  （commands 那份清单用它，api 这份直接看命名空间）

    module = importlib.import_module(API_NAMESPACE)
    out = []
    for name in sorted(vars(module)):
        if name.startswith("_"):
            continue
        target = getattr(module, name, None)
        if not inspect.isfunction(target) or target.__module__ != API_NAMESPACE:
            continue
        accepted = _api_parameters(target)
        if not accepted:
            continue
        required = sorted(k for k, p in accepted.items() if p.default is inspect.Parameter.empty)
        optional = sorted(k for k in accepted if k not in required)
        out.append((name, required, optional))
    return out


def _api_kwargs(fn: Any, given: Any, command: str) -> Dict[str, Any]:
    if given is None:
        given = {}
    if not isinstance(given, dict):
        raise CommandProblem(
            "请求的 `args` 必须是 JSON 对象（关键字 → 值），收到 %s" % type(given).__name__)
    accepted = _api_parameters(fn)
    if not accepted:
        raise CommandProblem(
            "`api.%s` 的形参里有 **kwargs：请求里没有可核对的字段清单，请先把它改成显形参" % command)
    missing = sorted(name for name, parameter in accepted.items()
                     if parameter.default is inspect.Parameter.empty and name not in given)
    if missing:
        raise CommandProblem(
            "命令 %s 缺必填入参：%s（这些参数没有默认值，补上再跑）" % (command, ", ".join(missing)))
    extra = sorted(key for key in given if key not in accepted)
    if extra:
        raise CommandProblem(
            "`api.%s` 不认这些入参键：%s（删掉或改名；这里不按位置猜）" % (command, ", ".join(extra)))
    return dict(given)


def _write_out(result: Any, args: Dict[str, Any], command: str) -> str:
    """api 形态的返回值必须有落盘位置：它是 JSON 文档，不是协议响应行。"""
    import json
    import os

    path = str(args.get("out") or "")
    if not path:
        raise CommandProblem(
            "`api.%s` 的返回值需要落盘位置：在 args 里给 \"out\": \"<路径>\"；"
            "不想落盘就把 `atlas_runtime.api` 当库用" % command)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, indent=2)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
        if not text.endswith("\n"):
            handle.write("\n")
    return path


def _relay(captured: io.StringIO) -> None:
    text = captured.getvalue()
    if text:
        # 命令的打印不属于协议：原样转给 stderr，一行都不留在 stdout。
        sys.stderr.write(text)
        sys.stderr.flush()


def _done(name: str, exit_code: int, n_rows: int, namespace: str) -> Dict[str, Any]:
    return {"done": {"n_rows": int(n_rows), "n_skipped": 0, "n_errors": 0,
                     "elapsed_sec": None, "peak_alloc_gib": None, "device": None,
                     "dtype": None, "seed": None, "model_digest": None,
                     "ir_digest": {}, "ir_missing": [], "hits": {}, "n_forward": 0,
                     "level": "l1", "exit_code": int(exit_code),
                     "command": name, "command_namespace": namespace}}


def op_command(session: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    """执行一条函数形态命令 ⇒ done / error 响应行；退出码同时挂到进程上（见模块头）。"""
    if req.get("list"):
        return [_done("list", 0, n_rows=_print_inventory(), namespace=NAMESPACE)]

    command = str(req.get("command") or "")
    if not command.isidentifier() or command.startswith("_"):
        # 只接受普通标识符：这不是能力名单，而是不让请求把点 / dunder 拼成模块路径去
        # import 别的东西 —— 那是任意代码执行面，不是「执行一条命令」。
        raise CommandProblem("命令名必须是普通标识符（不以 `_` 开头），收到 %r" % command)
    module = None
    import_error = ""
    try:
        module = importlib.import_module("%s.%s" % (NAMESPACE, command.replace("-", "_")))
    except ModuleNotFoundError as exc:
        import_error = str(exc.name or "")
    if module is not None and callable(getattr(module, "main", None)):
        return _run_command(session, command, req, module)
    return _run_api(session, command, req, import_error)


def _run_command(session: Any, command: str, req: Dict[str, Any], module: Any) -> List[Dict[str, Any]]:
    entry, spec = _command_entry(module, command)
    args = _build_args(spec, req.get("args"), command)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        code = entry(args)
    _relay(captured)
    exit_code = 0 if code is None else int(code)
    session.exit_code = exit_code
    if exit_code != 0:
        raise CommandProblem(
            "命令 %s 返回退出码 %d（0 完成 / 1 失败 / 2 Rust validator 拒绝；输出已转在 stderr）"
            % (command, exit_code))
    return [_done(command, exit_code, 1, NAMESPACE)]


def _run_api(session: Any, command: str, req: Dict[str, Any], import_error: str) -> List[Dict[str, Any]]:
    fn = _api_function(command)
    if fn is None:
        raise CommandProblem(
            "%s 里没有命令模块 %r，%s 里也没有函数 %r%s"
            % (NAMESPACE, command, API_NAMESPACE, command,
               "（模块 import 失败的是 %r）" % import_error if import_error else ""))
    args = _api_kwargs(fn, req.get("args"), command)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        result = fn(**args)
    _relay(captured)
    path = _write_out(result, args, command)
    session.exit_code = 0
    print("[ok] %s -> %s" % (command, path), file=sys.stderr)
    return [_done(command, 0, 1, API_NAMESPACE)]

# --------------------------------------------------------------------------- 诊断（归这条 op 自己）
def where_of(req: Dict[str, Any]) -> str:
    return "command %s" % (req.get("command") or "?")


def hint_of(req: Dict[str, Any]) -> str:
    return ("命令是 atlas_runtime/commands/<名字>.py 的函数形态 main(<XxxArgs>)："
            "缺字段、多字段、模块不存在都会逐条点名；列出现有命令用 "
            "`atlas model --list`")
