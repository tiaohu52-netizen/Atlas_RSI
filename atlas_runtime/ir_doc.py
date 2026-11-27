"""**唯一的计算包组织者**：汇总 / 分发 / 统一语言。

为什么需要它：Python 侧曾有 7 处各自拼 ``atlas.computation/2``
（``ir_eval`` 1 处、``ir_fold`` 3 处、``traj_trace`` 2 处、``joint/ir_step`` 1 处、
``space_ir`` 1 处），每处自己写 ``schema / id / meta / inputs / nodes / outputs``，
自己起 ``atlas compute run``、自己处理错误。字段与端口名一旦有一处漂移，
Rust 侧只会在求值时拒，而不知道是谁写歪的——这就是「两侧分别组织」。

这个模块把三件事收成一份：

* **汇总**：``Document`` 只接受「算什么」——输入、节点、输出、公式源、元信息；
  契约字段由这里统一填，调用方不再拼 dict。
* **统一语言**：端口名、单位、输出身份（``estimator``）、层号（``level``）只在
  这里定义；``atlas.`` 前缀也在这里补，不让每个调用点各写一遍。
* **分发**：``dispatch`` 是唯一出口，只调 ``atlas`` 二进制的 ``compute run``；
  失败信息统一带 CLI 的违规明细（stdout）与原因（stderr），不吞成一句「失败了」。

它不执行算术（PY-1）、不新增进程入口（PY-8）：算术仍在 Rust，入口仍是 ``atlas``。
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .contract.generated import SCHEMA_IDS
from .paths import native_executable

#: 唯一语言里的计算包 schema id（由 Rust 注册表生成，不在这里抄字面量）。
COMPUTATION_SCHEMA = SCHEMA_IDS["computation"]
#: Python 侧唯一的求值入口（PY-8：只认这一个二进制）。
ATLAS_BIN = native_executable()


class IrDocError(RuntimeError):
    """组织或分发失败；消息里必须带得上真实原因。"""


def _qualified(op: str) -> str:
    """算子名统一带 ``atlas.`` 前缀：调用方只写公式名，不各自拼前缀。"""
    return op if op.startswith("atlas.") else "atlas." + op


def node(node_id: str, op: str, args: Sequence[Tuple[str, str]], *,
         out_unit: str = "scalar", estimator: str = "",
         params: Optional[Dict[str, Any]] = None,
         meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """一个算术节点：端口名必须与公式形参同名（图闸会硬核对）。"""
    qualified = _qualified(op)
    built: List[Dict[str, Any]] = []
    for port, ref in args:
        text = str(ref)
        # `node:<id>` 表示操作数来自另一个节点的输出，其余都是输入 id。
        # 这个约定只在这里定义一次，调用方不再各自判断前缀。
        if text.startswith("node:"):
            built.append({"port": port, "node": text.split(":", 1)[1]})
        else:
            built.append({"port": port, "input": text})
    item: Dict[str, Any] = {
        "id": node_id,
        "op": qualified,
        "level": "l2",
        "args": built,
        "outputs": [{"name": "v", "identity": {
            "unit": out_unit, "estimator": estimator or qualified}}],
    }
    if params:
        item["params"] = dict(params)
    if meta:
        item["meta"] = dict(meta)
    return item


def input_value(ident: str, value: Any, *, unit: str = "scalar",
                role: str = "measurement", **extra: Any) -> Dict[str, Any]:
    """一条输入读数：数值原样交出，不做任何换算（PY-1）。"""
    item: Dict[str, Any] = {"id": ident, "role": role, "unit": unit, "value": value}
    item.update(extra)
    return item


def output_value(ident: str, node_id: str, quantity: str, *, port: str = "v",
                 unit: Optional[str] = None, estimator: str = "") -> Dict[str, Any]:
    """一条测量输出：``quantity`` 是量的名字，不是节点 id。

    ``unit`` / ``estimator`` 省略就不写：契约里两者都是可选项，不替调用方编一个。
    """
    item: Dict[str, Any] = {
        "id": ident, "node": node_id, "port": port, "quantity": quantity,
    }
    if unit:
        item["unit"] = unit
    if estimator:
        item["estimator"] = estimator
    return item


class Document:
    """一份 ``atlas.computation/2`` 的**唯一**构造器（汇总）。"""

    def __init__(self, doc_id: str, *, meta: Optional[Dict[str, Any]] = None,
                 local_formulas: Optional[Iterable[str]] = None):
        self._doc: Dict[str, Any] = {
            "schema": COMPUTATION_SCHEMA,
            "id": doc_id,
            "meta": dict(meta or {}),
            "inputs": [],
            "nodes": [],
            "outputs": [],
        }
        if local_formulas:
            self._doc["local_formulas"] = [str(item) for item in local_formulas]

    def add_input(self, item: Dict[str, Any]) -> str:
        self._doc["inputs"].append(item)
        return str(item["id"])

    def add_node(self, item: Dict[str, Any]) -> str:
        self._doc["nodes"].append(item)
        return str(item["id"])

    def add_output(self, item: Dict[str, Any]) -> str:
        self._doc["outputs"].append(item)
        return str(item["id"])

    def meta(self, key: str, value: Any) -> "Document":
        self._doc["meta"][key] = value
        return self

    def objects(self, items: Iterable[Dict[str, Any]]) -> "Document":
        """文档级对象表（模型 / 语料 / 条件等被节点引用的实体）。"""
        self._doc["objects"] = [dict(item) for item in items]
        return self

    def provenance(self, value: Dict[str, Any]) -> "Document":
        """文档级溯源：谁生成的、为什么、证据指针在哪。"""
        self._doc["provenance"] = dict(value)
        return self

    def build(self) -> Dict[str, Any]:
        return self._doc

    def run(self, *, keep: Optional[str] = None, error_cls: Any = None,
            binary: Optional[str] = None) -> Dict[str, Any]:
        return dispatch(self._doc, keep=keep, error_cls=error_cls, binary=binary)


def assemble(doc_id: str, *, inputs: Iterable[Dict[str, Any]] = (),
             nodes: Iterable[Dict[str, Any]] = (),
             outputs: Iterable[Dict[str, Any]] = (),
             meta: Optional[Dict[str, Any]] = None,
             objects: Optional[Iterable[Dict[str, Any]]] = None,
             provenance: Optional[Dict[str, Any]] = None,
             local_formulas: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """已有列表的构造点用这个入口：契约字段由这里填，调用方只交出内容。"""
    doc = Document(doc_id, meta=meta, local_formulas=local_formulas)
    for item in inputs:
        doc.add_input(item)
    for item in nodes:
        doc.add_node(item)
    for item in outputs:
        doc.add_output(item)
    if objects is not None:
        doc.objects(objects)
    if provenance is not None:
        doc.provenance(provenance)
    return doc.build()


def dispatch(doc: Dict[str, Any], *, keep: Optional[str] = None,
             error_cls: Any = None, binary: Optional[str] = None) -> Dict[str, Any]:
    """**唯一分发出口**：把组织好的计算包交给 ``atlas compute run``。

    ``binary`` 允许调用方传入自己的入口路径（既有模块的 ``ATLAS_BIN`` 模块常量
    可以继续被测试替换，从而保留「缺二进制必须大声失败、不许 Python 兜底」这条纪律）。

    失败时抛 ``error_cls``（调用方传自己的异常类以保持既有 API）或
    :class:`IrDocError`；消息里带 CLI 的违规明细，而不是只说「失败了」。
    """
    executable = binary or ATLAS_BIN
    if keep:
        with open(str(keep), "w", encoding="utf-8") as handle:
            json.dump(doc, handle, ensure_ascii=False, indent=1)
    with tempfile.TemporaryDirectory(prefix="atlas-ir-doc-") as workdir:
        doc_path = os.path.join(workdir, "computation.json")
        out_path = os.path.join(workdir, "result.json")
        with open(doc_path, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, ensure_ascii=False)
        try:
            proc = subprocess.run([executable, "compute", "run", doc_path, "--out", out_path],
                                  capture_output=True, text=True)
        except OSError as exc:
            raise (error_cls or IrDocError)(
                "求值入口 `%s` 起不来：%s" % (executable, exc)) from exc
        if proc.returncode != 0 or not os.path.exists(out_path):
            detail = ((proc.stdout or "") + (proc.stderr or "")).strip()
            raise (error_cls or IrDocError)(
                "计算包 `%s` 的 IR 求值没有成立：%s" % (doc.get("id"), detail[:800]))
        with open(out_path, encoding="utf-8") as handle:
            return json.load(handle)


def read_output(result: Dict[str, Any], ident: str, *, error_cls: Any = None) -> Any:
    """从结果文档里取一条读数；取不到就报错，不猜字段名。"""
    for key in ("outputs", "values", "results"):
        bag = result.get(key)
        if isinstance(bag, list):
            for item in bag:
                if isinstance(item, dict) and item.get("id") == ident:
                    return item.get("value", item.get("readout"))
        elif isinstance(bag, dict) and ident in bag:
            inner = bag[ident]
            return inner.get("value", inner) if isinstance(inner, dict) else inner
    if isinstance(result.get("value"), (int, float, list)):
        return result["value"]
    raise (error_cls or IrDocError)(
        "求值结果里读不到输出 %r：%s" % (ident, json.dumps(result, ensure_ascii=False)[:400]))
