"""``op=command``：把 Python library helpers 作为函数形态操作经唯一 worker 暴露。

Rust ``atlas`` 是唯一 CLI。该 op 仅路由到 ``atlas_runtime.api`` 的显式 API 命名空间，
不构造 ``argv``、不调用 argparse，也不导入历史 ``atlas_runtime.cli``。
Worker 本身是唯一 Python 进程入口，由 ``atlas`` 按 NDJSON 调起。

请求字段经目标函数签名检查：缺少必填字段或传入未知字段都点名报错，不静默补默认。
API 的 L2/L3 不由此 op 执行；模型测量仍由 worker 的 probe/measure/intervene 等 op 完成，
派生算术交给 IR 与 Rust ``atlas compute``。

**传输层 out 与库层 out 是两件事**：请求里的 ``out`` 是**返回值落盘的文件路径**
（op_command 自己消费）；库层同名形参 ``out`` 是**目录**语义（declare / geometry /
capture），命令面用 ``out_dir`` 指它。两者混起来就是把目录当文件写。

**api 形态的每条命令都必填 ``out``**：返回值总要落盘，不给就调不动。这份必填性由
``_ApiSignature.command_required`` 一处判定，清单（``atlas model --list``）与运行时
（``_api_kwargs``）读同一条规则 —— 照抄清单的参数一次就能调通，不必先撞一次运行时错误。

**清单不许说假话**：接不了的命令照样列出，但写明「暂时接不了：<原因>」；接得了的
命令在 ``atlas_runtime/tests/test_worker_command_surface.py`` 里有一条真实调用测试。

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

operation_description = "按命令名把请求路由到 atlas_runtime 的函数形态入口：先找 commands/<名字>.py 里的 main(<XxxArgs>)，再退到 atlas_runtime.api 里的函数；api 形态的返回值落盘到 args.out。"
operation_when_not = "它不是 CLI 面：不构造 argv、不走 argparse，也不接历史 atlas_runtime.cli；命令名必须是不以 _ 开头的普通标识符；入参按签名逐字段核对，缺字段、多字段、签名不是 dataclass 都直接报错；返回值不是 JSON 文档接不了，profile 与 attach 这两条会在清单里写明接不了的原因。"

operation_port_gap = "Listing, command entrypoints and API export have different request and file or stream results."
operation_goals = [
   "按命令名路由到 atlas_runtime 的显式 API 函数", "列出命令入口并按签名校验参数", "run an atlas_runtime command entry by name",
   "list command entrypoints and check typed arguments", "命令入口调用"]

NAMESPACE = "atlas_runtime.commands"
#: 另一类可达形态：``atlas_runtime.api`` 里的函数（typed 关键字入参 + 返回值）。
#: 它没有 argv、也没有 ``__main__``，所以同样只能由 worker 调起。
API_NAMESPACE = "atlas_runtime.api"

#: 传输层关键字：``out`` 是**返回值落盘的文件路径**，由 op_command 自己消费，
#: **绝不**作为库函数的形参传进去（库层同名形参是目录语义）。
TRANSPORT_OUT = "out"
#: 库层 ``out``（目录语义）在命令面的名字：显式分开，不与传输层 ``out`` 混淆。
LIBRARY_OUT = "out_dir"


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
    return arg_types.build_dataclass(spec, given, CommandProblem)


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
    return {"modules": _inventory(), "api": _api_inventory()}


def _print_inventory() -> int:
    """清单给人看，所以走 stderr（stdout 归协议）。返回列出的条数。"""
    items = _inventory()
    api_items = _api_inventory()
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
    for item in api_items:
        if item["blocked"]:
            print("  atlas model %-22s  # 暂时接不了：%s" % (item["command"], item["blocked"]),
                  file=sys.stderr)
            continue
        route = API_EQUIVALENT_ROUTES.get(item["command"])
        print("  atlas model %-22s  # api 关键字入参，必填：%s，可选：%s；"
              "返回值落盘到 args.out（文件路径）%s"
              % (item["command"],
                 ", ".join(item["required"]) if item["required"] else "（无）",
                 ", ".join(item["optional"]) if item["optional"] else "（无）",
                 "；等价通路：%s" % route if route else ""),
              file=sys.stderr)
    print("  其它通路：模型测量用 worker op（ping / declare / probe / observe / measure / "
          "intervene / capture）；算术用 `atlas compute run`。", file=sys.stderr)
    return len(items) + len(api_items)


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


class _ApiSignature:
    """一个 api 函数的形参事实：**能核对什么** + **能不能核对**。

    零参函数不是「没有形参表」，而是「形参表是空的」—— 以前这两种情况都被
    ``if not accepted`` 抹平了，于是零参命令（unavailable_adapters /
    schema_family）既不出现在清单里，调用时还说「形参里有 **kwargs」（假话）。
    """

    def __init__(self, fn: Any) -> None:
        self.accepted: Dict[str, inspect.Parameter] = {}
        self.var_keyword = False
        self.var_positional = False
        for name, parameter in inspect.signature(fn).parameters.items():
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                self.var_keyword = True
            elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
                self.var_positional = True
            else:
                self.accepted[name] = parameter
        self.required = sorted(name for name, parameter in self.accepted.items()
                               if parameter.default is inspect.Parameter.empty)
        self.optional = sorted(name for name in self.accepted if name not in self.required)

    @property
    def command_required(self) -> List[str]:
        """命令面必填字段：库层必填 + 传输层 ``out``（返回值一定要落盘）。

        ``out`` 不是库层形参：``_run_api`` 一定把返回值写到 ``args.out`` 这个**文件**。
        声明（``_api_inventory`` / ``atlas model --list``）与运行时（``_api_kwargs``）
        读同一条规则，所以清单说「必填什么」与调用时说「缺什么」不会再分叉。
        """
        library = {LIBRARY_OUT if name == TRANSPORT_OUT else name for name in self.required}
        return sorted(library | {TRANSPORT_OUT})

    @property
    def command_optional(self) -> List[str]:
        """命令面可选字段：库层可选字段；库层的 ``out``（目录语义）在命令面叫 ``out_dir``。"""
        return [LIBRARY_OUT if key == TRANSPORT_OUT else key for key in self.optional]

    @property
    def blocked(self) -> str:
        """这道命令面**接不了**的原因（空串 = 接得了）。"""
        if self.var_keyword:
            return "形参里有 **kwargs：请求里没有可核对的字段清单，请改成显形参"
        if self.var_positional:
            return "形参里有 *args：位置参数按名字核不了，请改成显形参"
        return ""


#: 签名接得住，但**返回值/口径**不满足命令面的契约 ⇒ 照实说清楚为什么接不了。
#: 原因会出现在清单（--list 显示「暂时接不了：…」）与调用时的报错里，
#: 不让命令「看起来可用」—— 那是让人白跑一趟的假话。
API_BLOCKED: Dict[str, str] = {
    "profile": ("返回值是 GPU 剖面快照（目录语义），而 Python 侧还在做 L2 折叠"
                "（mean_over_rows），与现行「探针只交 L1 张量」的契约冲突；"
                "守限与排队要调用方自备，命令面给不了"),
    "attach": ("返回值是 Loaded 对象（不是 JSON 文档），命令面没法把它落盘成 JSON；"
               "观测计划的落点用 atlas model describe_attachment 看"),
}

#: 已经有等价真实通路的命令：清单里点出来，别让人以为只有这一条路。
API_EQUIVALENT_ROUTES: Dict[str, str] = {
    "declare": "atlas worker --request '{\"op\":\"declare\",...}'",
    "capture": "atlas measurement capture",
    "report": "atlas report <快照 id>",
    "adapters": "atlas capability doctor",
    "check": "atlas check <产物>",
}


def _api_inventory() -> List[Dict[str, Any]]:
    """api 命名空间的命令清单（运行时扫出来的）。

    每条都带 ``blocked``：接不了的命令**照样列出**并写明原因 —— 静默少一条等于把它
    删了，假装能接等于让人白跑一趟。零参函数也是一条命令（形参表是空的，不是没有）。
    """
    module = importlib.import_module(API_NAMESPACE)
    out: List[Dict[str, Any]] = []
    for name in sorted(vars(module)):
        if name.startswith("_"):
            continue
        target = getattr(module, name, None)
        if not inspect.isfunction(target) or target.__module__ != API_NAMESPACE:
            continue
        signature = _ApiSignature(target)
        blocked = API_BLOCKED.get(name, "") or signature.blocked
        if blocked:
            out.append({"command": name, "required": [], "optional": [], "blocked": blocked})
            continue
        # 库层的 out 是目录语义 ⇒ 在命令面用 out_dir 指，别和传输层的 out 混。
        # 必填 / 可选都从 `_ApiSignature` 的同一条规则来：清单不另抄一份。
        out.append({"command": name, "required": list(signature.command_required),
                    "optional": list(signature.command_optional), "blocked": ""})
    return out


def _api_kwargs(fn: Any, given: Any, command: str) -> Tuple[Dict[str, Any], str]:
    """把请求的 args 拆成「库层入参」与「传输层落盘路径」。

    返回 (库层 kwargs, 传输层 out 路径)。**库层 kwargs 里没有传输层的 out**：
    库层同名形参是目录语义，混在一起就是把目录当文件写。
    """
    if given is None:
        given = {}
    if not isinstance(given, dict):
        raise CommandProblem(
            "请求的 `args` 必须是 JSON 对象（关键字 → 值），收到 %s" % type(given).__name__)
    signature = _ApiSignature(fn)
    blocked = API_BLOCKED.get(command, "") or signature.blocked
    if blocked:
        raise CommandProblem("`api.%s` 暂时接不了：%s" % (command, blocked))
    transport_out = given.get(TRANSPORT_OUT)
    library_out = given.get(LIBRARY_OUT)
    kwargs = {key: value for key, value in given.items()
              if key not in (TRANSPORT_OUT, LIBRARY_OUT)}
    if library_out is not None:
        if TRANSPORT_OUT not in signature.accepted:
            raise CommandProblem(
                "`api.%s` 没有库层 out 形参，给 %s 没有去处（删掉它）"
                % (command, LIBRARY_OUT))
        kwargs[TRANSPORT_OUT] = library_out
    # 缺件与多件一起报：只报一条会让人补完再撞下一条。判缺件读的是
    # `_ApiSignature.command_required`——与清单公布必填的那条规则同源。
    missing_library = sorted(name for name in signature.required if name not in kwargs)
    transport_given = str(transport_out or "").strip()
    extra = sorted(key for key in kwargs if key not in signature.accepted)
    clauses = []
    if missing_library or not transport_given:
        names = missing_library + ([] if transport_given else [TRANSPORT_OUT])
        clause = "缺必填入参：%s（这些参数没有默认值，补上再跑）" % ", ".join(names)
        if not transport_given:
            clause += ("；返回值需要落盘位置：args.%s 是文件路径"
                       "（库层的目录语义用 args.%s）" % (TRANSPORT_OUT, LIBRARY_OUT))
        clauses.append(clause)
    if extra:
        clauses.append("不认这些入参键：%s（删掉或改名；这里不按位置猜）" % ", ".join(extra))
    if clauses:
        raise CommandProblem("命令 %s（`api.%s`）%s" % (command, command, "；".join(clauses)))
    return arg_types.build_api_kwargs(fn, given, kwargs, transport_out, CommandProblem)


def _json_default(value: Any) -> Any:
    """numpy 标量/数组 → Python 值；其它类型不认（宁可报错也不写假值）。"""
    for name in ("item", "tolist"):
        method = getattr(value, name, None)
        if callable(method):
            try:
                return method()
            except Exception:                                # noqa: BLE001
                continue
    raise TypeError("不可序列化的返回值：%s" % type(value).__name__)


def _write_out(result: Any, path: str, command: str) -> str:
    """把返回值落盘成**文件**（不是目录）。

    传输层的 out 必须是文件路径：库里同名的 out 是目录语义，混起来就是
    「IsADirectoryError」这种看不出意图的破口。
    """
    import json
    import os

    if not path:
        raise CommandProblem(
            "`api.%s` 的返回值需要落盘位置：在 args 里给 \"%s\": \"<文件路径>\"；"
            "不想落盘就把 `atlas_runtime.api` 当库用" % (command, TRANSPORT_OUT))
    if os.path.isdir(path):
        raise CommandProblem(
            "`api.%s` 的落盘位置 %s 是目录：args.%s 指的是**文件**路径"
            "（库层的目录语义用 args.%s 指）" % (command, path, TRANSPORT_OUT, LIBRARY_OUT))
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    if isinstance(result, str):
        text = result
    else:
        try:
            text = json.dumps(result, ensure_ascii=False, indent=2)
        except TypeError:
            try:
                text = json.dumps(result, ensure_ascii=False, indent=2, default=_json_default)
            except (TypeError, ValueError) as exc:
                raise CommandProblem(
                    "`api.%s` 的返回值不是 JSON 文档（%s）：%s；命令面只落 JSON 文档"
                    % (command, type(result).__name__, exc)) from exc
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
            "命令 %s 返回退出码 %d（0 成功 / 1 运行失败 / 2 用法错；输出已转在 stderr）"
            % (command, exit_code))
    return [_done(command, exit_code, 1, NAMESPACE)]


def _run_api(session: Any, command: str, req: Dict[str, Any], import_error: str) -> List[Dict[str, Any]]:
    fn = _api_function(command)
    if fn is None:
        raise CommandProblem(
            "%s 里没有命令模块 %r，%s 里也没有函数 %r%s"
            % (NAMESPACE, command, API_NAMESPACE, command,
               "（模块 import 失败的是 %r）" % import_error if import_error else ""))
    kwargs, transport_out = _api_kwargs(fn, req.get("args"), command)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        result = fn(**kwargs)
    _relay(captured)
    path = _write_out(result, transport_out, command)
    session.exit_code = 0
    print("[ok] %s -> %s" % (command, path), file=sys.stderr)
    return [_done(command, 0, 1, API_NAMESPACE)]

# --------------------------------------------------------------------------- 诊断（归这条 op 自己）
def where_of(req: Dict[str, Any]) -> str:
    return "command %s" % (req.get("command") or "?")


def hint_of(req: Dict[str, Any]) -> str:
    return ("命令是 atlas_runtime/commands/<名字>.py 的函数形态 main(<XxxArgs>)，"
            "或 atlas_runtime.api 里的函数形态（关键字入参）：缺字段、多字段、模块不存在"
            "都会逐条点名；api 形态的返回值落盘到 args.out（文件路径），"
            "库层的目录语义用 args.out_dir；列出现有命令用 `atlas model --list`")


# --------------------------------------------------------------------------- 类型点名
# 装配写在文件末尾：本文件的行号会进入 worker 的错误消息（error_line 附最后一帧），
# 上面那些 raise 的行号就是既有文案的一部分；把 import 放顶部会把行号整体推移，
# 等于悄悄改掉「缺字段 / 多字段 / 未知命令」三条已经点名的消息。
import worker_arg_types as arg_types  # noqa: E402
