"""atlas_runtime.space_ir -- 场景里的**每一个派生数**都由 IR 公式经 Rust 求值（设计 §3.2 PY-1）。

`space_builder` 这一族模块以前在 Python 里算中位数、均值、比值、份额、尺度归一化——
那些都是 L2（不访问模型、只由已有值算出），按 PY-1 必须写成 IR 公式交给 Rust。
本模块就是那条通道，形态与 `atlas_runtime/ir_eval.py` 一致（写 IR ⇒ 调唯一的 `atlas`
⇒ 把读数取回来），差别只在**一次调用带很多个节点**：一个场景要几百个派生量，
逐条起进程会把构建时间推到分钟级，所以这里把请求攒成一份 `atlas.computation/2`
文档、一次 `compute run` 求完，结果里每个输出自带 `unit / estimator / derivation`，
直接进场景的 provenance（出处不再是一句"我们算的"，而是可回放的 computation 节点）。

这里一个算式都没有：公式名与参数名都来自 `atlas formula list --json`
（`ir_eval.formula_signatures()`），所以 Python 侧不存在第二张算子表（PY-4）。

失败就是失败，不降级：
  * 公式不在库里 ⇒ `needs_formula`（并写出缺哪条公式）；
  * CLI 起不来 / 类型检查不过 ⇒ `needs_backend`（带 CLI 原文）；
  * 输入里没有有限值 ⇒ `missing`（带缺的是哪个字段）；
  任何一种情况都**不会**回退成 Python 自己算一遍——那等于把 PY-1 重新欠一遍。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import ir_doc, ir_eval
from .space_values import (MISSING, NEEDS_BACKEND, NEEDS_FORMULA, gap, is_number)


class NodeRef(str):
    """一个已经登记过的请求的输出引用（可以当作后续请求的输入端口）。"""

    @property
    def key(self) -> str:
        return str(self)


class SpaceIr:
    """把一批 L2 派生量攒成一份 IR 计算文档，交给 Rust 求值。

    `computation_id` 会写进每个求出的值的 provenance，所以场景里的任何数字都能
    指回「哪份 IR 的哪个节点」，而不是指回一段 Python。
    """

    #: 一次 resolve 里最多起几个求值进程（批处理 + 二分隔离坏请求的上限）。
    #: 这是**进程数上限**，不是任何判据阈值：它不改变任何值，只限制重试代价。
    MAX_DOCS_PER_RESOLVE = 10

    def __init__(self, computation_id: str, keep_doc: Optional[str] = None):
        self.computation_id = computation_id
        self.keep_doc = keep_doc
        self._sigs: Optional[Dict[str, Dict[str, Any]]] = None
        self._sig_error: Optional[str] = None
        self._requests: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._results: Dict[str, Dict[str, Any]] = {}
        self._doc_count = 0

    # ------------------------------------------------------------------ 登记
    def request(self, formula: str, args: Sequence[Tuple[str, Any, Optional[str]]],
                out_unit: Optional[str] = None, estimator: str = "",
                quantity: str = "derived", what: str = "") -> NodeRef:
        """登记一个派生量请求，返回它的引用（`NodeRef`）。

        `args` 的每一项是 `(参数名, 值, 单位)`：`值` 可以是内联读数（标量或数组）
        或另一个请求的 `NodeRef`。参数名必须与公式形参名一致——这条由 CLI 的图闸
        硬核对，这里只是提前用同一份签名表拦住，避免一条坏请求拖垮整份文档。
        """
        sig = (self.signatures() or {}).get(formula)
        norm: List[Tuple[str, Any, Optional[str]]] = []
        for port, value, unit in args:
            norm.append((port, value, unit))
        key = "%s|%s|%s|%s" % (formula, ";".join(
            "%s=%s@%s" % (p, _sig_of(v), u or "") for p, v, u in norm), out_unit or "",
            estimator or "")
        if key not in self._requests:
            self._requests[key] = {
                "formula": formula, "args": norm, "out_unit": out_unit,
                "estimator": estimator, "quantity": quantity, "what": what,
                "signature": sig, "key": key,
            }
            self._order.append(key)
        return NodeRef(key)

    def pending(self) -> List[str]:
        return [k for k in self._order if k not in self._results]

    # ------------------------------------------------------------------ 求值
    def signatures(self) -> Dict[str, Dict[str, Any]]:
        """公式库的签名表（来自 CLI；取不到就记下来，全部请求按 needs_backend 处理）。"""
        if self._sigs is None and self._sig_error is None:
            try:
                self._sigs = ir_eval.formula_signatures()
            except (ir_eval.IrEvalError, OSError, ValueError) as exc:
                self._sig_error = str(exc)
                self._sigs = {}
        return self._sigs or {}

    def resolve(self) -> None:
        """把当前待求的请求打成一份 IR 文档交给 `atlas compute run`（一次进程）。

        一条坏请求不该掩盖其它请求：批处理失败时**二分重试**（次数有上限），
        仍然失败的按 `needs_backend` 记录并带 CLI 原文——绝不回退成 Python 自己算。
        """
        todo = [k for k in self._order if k not in self._results]
        if not todo:
            return
        runnable, blocked = self._plan(todo)
        for key, problem in blocked.items():
            self._results[key] = _gap_for(self._requests[key], problem["status"],
                                          problem["reason"])
        if runnable:
            self._run(runnable, [self.MAX_DOCS_PER_RESOLVE])

    # ---------------------------------------------------------------- 文档构造
    def _plan(self, keys: List[str]) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
        """可求值的请求 + 就地记下的缺口（签名不合规 / 上游没有值 / 没有可用读数）。"""
        runnable: List[str] = []
        blocked: Dict[str, Dict[str, str]] = {}
        for key in keys:
            req = self._requests[key]
            problem = self._signature_problem(req)
            if problem is not None:
                blocked[key] = problem
                continue
            problem = self._args_problem(req, blocked)
            if problem is not None:
                blocked[key] = problem
                continue
            runnable.append(key)
        return runnable, blocked

    def _args_problem(self, req: Dict[str, Any], blocked: Dict[str, Dict[str, str]]
                      ) -> Optional[Dict[str, str]]:
        for port, value, _unit in req["args"]:
            if isinstance(value, NodeRef):
                dep = str(value)
                if dep in blocked or self._results.get(dep, {}).get("value") is None:
                    if dep in self._requests and dep not in self._results and \
                            dep not in blocked:
                        continue        # 上游同批求值，值会在 harvest 时回来
                    return {"status": NEEDS_BACKEND,
                            "reason": "上游请求没有值：%s（沿同一原因记缺失，不补默认值）" % dep}
                continue
            if _numbers(value) is None:
                return {"status": MISSING,
                        "reason": ("输入里没有可用的读数（what=%s，端口 %s）；缺的是这条量"
                                   "所需的 L1 读数本身" % (req.get("what") or "", port))}
        return None

    def _closure(self, keys: List[str]) -> List[str]:
        """请求的依赖闭包（上游节点必须出现在同一份文档里）。"""
        want: List[str] = []
        seen = set()

        def visit(key: str) -> None:
            if key in seen:
                return
            seen.add(key)
            for _port, value, _unit in self._requests[key]["args"]:
                if isinstance(value, NodeRef):
                    visit(str(value))
            want.append(key)
        for key in keys:
            visit(key)
        return want

    def _doc_for(self, keys: List[str]) -> Optional[Dict[str, Any]]:
        self._doc_count += 1
        inputs: List[Dict[str, Any]] = []
        input_ids: Dict[str, str] = {}
        nodes: List[Dict[str, Any]] = []
        outputs: List[Dict[str, Any]] = []
        for key in self._closure(keys):
            req = self._requests[key]
            node_args = []
            for port, value, unit in req["args"]:
                if isinstance(value, NodeRef):
                    node_args.append({"port": port, "node": _node_id(str(value)),
                                      "output": "v"})
                    continue
                nums = _numbers(value)
                if nums is None:
                    return None
                unit = unit or "scalar"
                sig = _value_sig(nums, unit)
                iid = input_ids.get(sig)
                if iid is None:
                    iid = "i%d" % len(inputs)
                    inputs.append({"id": iid, "role": "measurement", "unit": unit,
                                   "value": nums})
                    input_ids[sig] = iid
                node_args.append({"port": port, "input": iid})
            out_unit = req["out_unit"] or _inherited_unit(req) or "scalar"
            nodes.append(ir_doc.node(
                _node_id(key), req["formula"],
                # 操作数有两种来源：输入读数（input）与上游节点输出（node）；
                # `node:` 前缀是唯一组织者的约定，不在每个调用点各写一遍。
                [(arg["port"],
                  arg["input"] if "input" in arg else "node:%s" % arg["node"])
                 for arg in node_args],
                out_unit=out_unit,
                estimator=req["estimator"] or ("ir.%s" % req["formula"]),
                meta={"what": req.get("what") or ""},
            ))
            outputs.append(ir_doc.output_value(key, _node_id(key),
                                               req["quantity"] or "derived"))
        if not nodes:
            return None
        doc = ir_doc.Document("%s#%d" % (self.computation_id, self._doc_count), meta={
            "purpose": "模型空间构建期的 L2 派生量（设计 PY-1：Python 不自己算）",
            "source_design":
                "docs/DESIGN_IR_AND_PYTHON_STANDARD_20261101.md §3.2 PY-1",
        })
        for item in inputs:
            doc.add_input(item)
        for item in nodes:
            doc.add_node(item)
        for item in outputs:
            doc.add_output(item)
        return doc.build()

    def _run(self, keys: List[str], budget: List[int]) -> None:
        doc = self._doc_for(keys)
        if doc is None:
            for key in keys:
                self._results.setdefault(key, _gap_for(self._requests[key], MISSING,
                                                       "构造不出 IR 文档（可用读数缺席）"))
            return
        workdir = tempfile.mkdtemp(prefix="atlas-space-ir-")
        doc_path = os.path.join(workdir, "computation.json")
        out_path = os.path.join(workdir, "result.json")
        with open(doc_path, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, ensure_ascii=False)
        if self.keep_doc:
            with open(self.keep_doc, "w", encoding="utf-8") as handle:
                json.dump(doc, handle, ensure_ascii=False, indent=1)
        try:
            proc = subprocess.run([ir_eval.ATLAS_BIN, "compute", "run", doc_path,
                                   "--out", out_path], capture_output=True, text=True)
        except OSError as exc:
            detail = "求值入口 `%s` 起不来：%s" % (ir_eval.ATLAS_BIN, exc)
            for key in keys:
                self._results.setdefault(key, _gap_for(self._requests[key],
                                                       NEEDS_BACKEND, detail))
            return
        if proc.returncode != 0 or not os.path.exists(out_path):
            detail = (proc.stderr or proc.stdout).strip()[:400] or "没有产出结果文件"
            if len(keys) > 1 and budget[0] > 0:
                budget[0] -= 1
                mid = len(keys) // 2
                self._run(keys[:mid], budget)
                self._run(keys[mid:], budget)
                return
            for key in keys:
                self._results.setdefault(key, _gap_for(self._requests[key], NEEDS_BACKEND,
                                                       "IR 求值没有成立：%s" % detail))
            return
        with open(out_path, encoding="utf-8") as handle:
            result = json.load(handle)
        got = {str(item.get("id")): item for item in (result.get("outputs") or [])
               if isinstance(item, dict)}
        for key in keys:
            if key in self._results:
                continue
            item = got.get(key)
            if item is None or not is_number(item.get("value")):
                self._results[key] = _gap_for(self._requests[key], NEEDS_BACKEND,
                                              "求值结果里没有这个输出的有限值")
                continue
            self._results[key] = {"value": float(item["value"]), "unit": item.get("unit"),
                                  "estimator": item.get("estimator"), "status": "ok",
                                  "provenance": {
                                      "source": "ir.computation",
                                      "computation": result.get("computation"),
                                      "node": _nested(item, "derivation", "provenance", "node"),
                                      "port": _nested(item, "derivation", "provenance", "port"),
                                      "evaluator": _nested(item, "derivation", "provenance",
                                                           "evaluator"),
                                      "formula": self._requests[key]["formula"]}}

    def value(self, ref: NodeRef) -> Optional[float]:
        item = self.result(ref)
        return item.get("value")

    def result(self, ref: NodeRef) -> Dict[str, Any]:
        key = str(ref)
        if key not in self._results:
            self.resolve()
        return self._results.get(key) or _gap_for(self._requests[key], NEEDS_BACKEND,
                                                  "求值通道没有覆盖这条请求")

    def provenance(self, ref: NodeRef) -> Dict[str, Any]:
        """这个派生量的出处（IR 节点），拿不到值时给出的是缺口记录而不是伪造来源。"""
        item = self.result(ref)
        if item.get("value") is None:
            return {"source": "ir.computation", "computation": self.computation_id,
                    "status": item.get("status"), "reason": item.get("reason"),
                    "needed": item.get("needed")}
        return dict(item.get("provenance") or {})

    def note(self, ref: NodeRef) -> Dict[str, Any]:
        """进场景 meta 的一句话：值 + 单位 + 哪条公式（口径可追溯）。"""
        item = self.result(ref)
        if item.get("value") is None:
            return {"status": item.get("status"), "reason": item.get("reason"),
                    "needed": item.get("needed")}
        return {"value": item["value"], "unit": item.get("unit"),
                "estimator": item.get("estimator"),
                "formula": item.get("provenance", {}).get("formula"),
                "ir": item.get("provenance", {})}

    # ------------------------------------------------------------------ 内部
    def _signature_problem(self, req: Dict[str, Any]) -> Optional[Dict[str, str]]:
        """按 CLI 的签名表核对「公式在不在库里 / 元数对不对」。

        端口**名字**对不对由 CLI 的图闸（`atlas-compute` 的 `graph.arg_ports`）硬核对；
        `atlas formula list --json` 只给类型串（`u` / `u[]` / `scalar`），这里不去猜名字。
        """
        formula = req["formula"]
        sigs = self.signatures()
        if self._sig_error is not None:
            return {"status": NEEDS_BACKEND,
                    "reason": "公式库签名取不到（%s）⇒ 派生量一律不自己算" % self._sig_error}
        sig = sigs.get(formula)
        if sig is None:
            return {"status": NEEDS_FORMULA,
                    "reason": ("公式库里没有 `%s`；缺的是一条写进 "
                               "crates/atlas-formula/formulas/*.atlas 的公式"
                               "（设计 §2.1 列出的缺失算子）" % formula)}
        want = list(sig.get("params") or [])
        given = [p for p, _v, _u in req["args"]]
        if len(want) != len(given):
            return {"status": NEEDS_BACKEND,
                    "reason": "`%s` 要 %d 个操作数（%s），给了 %d 个"
                              % (formula, len(want), ",".join(want), len(given))}
        return None


def _node_id(key: str) -> str:
    """稳定的节点 id：同一请求在任何进程里都落在同一个 id 上（可复算，不吃哈希随机化）。"""
    return "n" + hashlib.blake2b(key.encode("utf-8"), digest_size=8).hexdigest()


def _numbers(value: Any) -> Optional[Any]:
    """内联读数的合法性：标量或**全为有限数**的数组；否则 None（= 没有这个读数）。"""
    from .space_values import flatten
    if isinstance(value, NodeRef):
        return None
    flat = flatten(value)
    if not flat:
        return None
    if len(flat) == 1:
        return float(flat[0]) if is_number(flat[0]) else None
    if all(is_number(x) for x in flat):
        return [float(x) for x in flat]
    return None


def _value_sig(nums: Any, unit: str) -> str:
    return "%s@%s" % (json.dumps(nums), unit)


def _sig_of(value: Any) -> str:
    if isinstance(value, NodeRef):
        return "node:%s" % value
    return json.dumps(value, sort_keys=True, default=str)


def _inherited_unit(req: Dict[str, Any]) -> Optional[str]:
    """输出单位优先由调用方声明；没声明时取参数里第一个声明出来的单位。"""
    for _port, _value, unit in req["args"]:
        if unit:
            return unit
    return None


def _nested(item: Dict[str, Any], *path: str) -> Any:
    """按路径取嵌套字段；任何一段不存在就返回 None（不猜、不给默认值）。"""
    cur: Any = item
    for part in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def _gap_for(req: Dict[str, Any], status: str, reason: str) -> Dict[str, Any]:
    needed = req.get("needed") or ("公式 `%s` 的 IR 求值通道" % req.get("formula"))
    out = gap(status, req.get("what") or req.get("formula") or "", needed)
    out["reason"] = reason
    out["formula"] = req.get("formula")
    return out
