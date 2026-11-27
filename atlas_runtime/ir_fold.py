"""atlas_runtime.ir_fold -- 把**读数的折叠量**交给 Rust 求值（PY-1 的执行侧，一份算术）

`ir_eval.py` 一次求一条公式的一个量；本模块管的是另一种更常见的形状：**同一份 L1 读数
要同时折叠出好几个量**（抽头摘要 mean/norm/std/…、张量描述子的 mean/std、在线累加器的
范数与均方根）。做法是把它们写成**一份** ``atlas.computation/2`` 文档（多个节点、多个
输出），调一次 ``atlas compute run``，读回每个输出自带的 ``derivation``（公式名、实参、
求值者）——内部计算设计 §8 阶段 I 第 3 条要的「Python 生产端与 Rust 消费端统一的
provenance 报告协议」就是这条：读数是谁、按哪条公式折的、结果从哪来，全部由 Rust 写在
读数里，Python 不再自己转述一遍算式。

这里**一个算式都没有**：
  * 哪个量用哪条公式、实参叫什么、张量按什么形状喂 ⇒ ``atlas_runtime/data/summary_formulas.json``
    （数据；改数据不改 Python）；
  * 数学本体 ⇒ ``crates/atlas-formula/formulas/*.atlas``（公式数据）。

失败就是失败：公式不在库里 ⇒ :class:`FoldUnavailable`（并带上数据里登记的 ``needs_formula``
理由）；Rust 非零退出或某个输出读不到 ⇒ :class:`FoldFailed`。不返回 NaN、不补 0、
不退回 Python 自己算（那会把 PY-1 重新欠一遍）。
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import data_tables, ir_doc
from .contract.generated import SCHEMA_IDS
from .paths import native_executable

TABLE = "summary_formulas"

#: 求值入口与 `ir_eval` 同一个二进制（PY-8：不存在第二个入口）。
ATLAS_BIN = native_executable("ATLAS_IR_EVAL_BIN")

COMPUTATION_SCHEMA = SCHEMA_IDS["computation"]


class FoldUnavailable(RuntimeError):
    """这个折叠量没有分发的公式（缺内核 / 缺语言支持）：问题保留，值不由 Python 代算。"""


class FoldFailed(RuntimeError):
    """IR 求值没有成立；携带 CLI 的原始说明。"""


def fold_spec(name: str) -> Dict[str, Any]:
    """某个折叠量的 IR 归属（公式名 / 参数名 / 形状 / 产出单位）。"""
    folds = data_tables.entries(TABLE, "folds")
    if name not in folds:
        raise FoldUnavailable("%r 不在 %s.json 的 folds 里（%s）"
                              % (name, TABLE, os.path.join(data_tables.DATA_DIR, "%s.json" % TABLE)))
    return dict(folds[name])


def online_spec(name: str) -> Dict[str, Any]:
    """在线累加器折叠量（平方和 ⇒ 范数 / 均方根）的 IR 归属。"""
    folds = data_tables.entries(TABLE, "online_folds")
    if name not in folds:
        raise FoldUnavailable("在线折叠 %r 没有登记" % (name,))
    return dict(folds[name])


def needs_formula(name: str) -> str:
    """数据里登记的「还缺什么内核/语言支持」；没登记返回空串（= 不缺）。"""
    bag = data_tables.entries(TABLE, "needs_formula")
    return str(bag.get(name, "")) if isinstance(bag, dict) else ""


def _shapes(values: Any) -> Tuple[List[float], List[List[float]], List[List[float]]]:
    """同一份读数按三种形状各摆一次：展平 / 列向量 / 行向量。

    摆形状是**数据的排布**，不是算术（不改任何一个数）：公式声明的命名轴不同
    （``u[]`` / ``u[,]`` / ``u[pos,feat]``），同一条读数要按各自的样子喂进去。
    """
    import numpy as np                       # 惰性：PY-10（numpy 不在导入期拉起）

    arr = np.asarray(values, dtype=np.float64)
    flat = arr.reshape(-1).tolist()
    column = [[float(v)] for v in flat]
    row = [flat] if flat else [[]]
    return flat, column, row


def _input_id(shape: str, index: int) -> str:
    return {"flat": "in.flat", "column": "in.column", "row": "in.row",
            "identity": "in.identity"}[shape] + ("#%d" % index if index else "")


def _node(node_id: str, formula: str, args: Sequence[Tuple[str, str]],
          unit: str) -> Dict[str, Any]:
    """内部节点构造也走唯一组织者，不在折叠通道里另写一份。"""
    return ir_doc.node(node_id, formula, args, out_unit=unit)


def fold_tensor(values: Any, names: Iterable[str], *,
                doc_path: Optional[str] = None) -> Dict[str, Any]:
    """一份读数 ⇒ 若干折叠量（一次 ``compute run``，每个量一个 IR 节点）。

    返回 ``{名字: {"value":…, "formula":…, "unit":…, "derivation":…}}``；
    形状事实（``numel`` / ``shape`` / ``rank``）走 ``identity`` 通路：整数原样交出，
    不参与任何算术（PY-1 管的是数值的再计算，不是「不许数行数」）。
    """
    wanted = [str(name) for name in names]
    flat, column, row = _shapes(values)
    shapes = {"flat": flat, "column": column, "row": row}
    arrays: Dict[str, List[Any]] = {}
    nodes: List[Dict[str, Any]] = []
    outputs: List[Dict[str, Any]] = []
    facts: Dict[str, Any] = {}
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    for name in wanted:
        spec = fold_spec(name)
        if spec.get("identity"):
            key = str(spec["identity"])
            facts[name] = ({"shape": [int(v) for v in arr.shape],
                            "numel": int(arr.size), "rank": int(arr.ndim)}[key])
            continue
        why = needs_formula(name)
        if why:
            raise FoldUnavailable("%s 没有分发的公式：%s" % (name, why))
        formula = str(spec["formula"])
        shape = str(spec.get("shape", "flat"))
        ref = _input_id(shape, 0)
        arrays.setdefault(ref, shapes[shape])
        ports = spec.get("params") or [str(spec.get("param", "x"))]
        args = [(port, ref) for port in ports]
        if spec.get("same_operand") and len(ports) > 1:
            args = [(port, ref) for port in ports]
        node_id = "f_%s" % _clean(name)
        nodes.append(_node(node_id, formula, args, str(spec.get("unit", "scalar"))))
        outputs.append({"id": "o.%s" % _clean(name), "node": node_id, "port": "v",
                        "quantity": name, "unit": str(spec.get("returns", "scalar"))})

    out: Dict[str, Any] = {name: {"value": value, "formula": "", "unit": "count",
                                  "derivation": {"method": "shape_fact"}}
                           for name, value in facts.items()}
    if not nodes:
        return out
    doc = ir_doc.Document("ir.fold.tensor", meta={
        "why": "读数的折叠量由 Rust 公式求值（PY-1）；表在 data/summary_formulas.json",
        "quantities": wanted,
    })
    for ref in sorted(arrays):
        doc.add_input(ir_doc.input_value(ref, arrays[ref]))
    for item in nodes:
        doc.add_node(item)
    for item in outputs:
        doc.add_output(item)
    result = _run(doc.build(), doc_path=doc_path, what="、".join(wanted))
    by_id = {str(item.get("id")): item for item in (result.get("outputs") or [])}
    for name in wanted:
        if name in facts:
            continue
        item = by_id.get("o.%s" % _clean(name))
        if item is None:
            raise FoldFailed("求值结果里没有 %r：%s" % (name, json.dumps(result)[:300]))
        spec = fold_spec(name)
        out[name] = {"value": (item.get("derivation") or {}).get("value", item.get("value")),
                     "formula": "atlas." + str(spec["formula"]),
                     "unit": str(spec.get("returns", "scalar")),
                     "derivation": item.get("derivation")}
    return out


def node(node_id: str, formula: str, args: Sequence[Tuple[str, str]],
         out_unit: str, estimator: str = "") -> Dict[str, Any]:
    """一个 IR 节点；``args`` 的第二个元素是输入 id，``"node:<id>"`` 表示取上游节点的输出。

    产出单位取自**公式声明**（``graph.unit_equality`` 按标签核对，不做隐式换算），
    轴形状写在 ``out_unit`` 里（``scalar[pos]`` ⇒ 身份单位 ``scalar``、形状带 pos 轴）。
    """
    # 节点构造与「node: 引用」约定都由唯一组织者定义；这里只保留折叠通道的
    # 一个约定：`out_unit` 里的轴形状（`scalar[pos]`）不进身份单位。
    return ir_doc.node(node_id, formula, args,
                       out_unit=out_unit.split("[", 1)[0],
                       estimator=estimator or "atlas." + formula)


def document(doc_id: str, inputs: Sequence[Tuple[str, str, Any, str]],
             nodes: Sequence[Dict[str, Any]], outputs: Sequence[Tuple[str, str, str]],
             meta: Optional[Mapping[str, Any]] = None,
             local_formulas: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """一份 ``atlas.computation/2``：
    ``inputs=(id, 单位, 值, 角色)``、``nodes`` 由 :func:`node` 建、``outputs=(id, 节点, 量名)``。

    ``local_formulas`` 是随包携带的 ``.atlas`` 公式源（正式字段 ``local_formulas``）：
    不用注册、不用重编译，Rust 现编译并做语法 / 单位 / 类型检查。
    """
    doc = ir_doc.Document(doc_id, meta=dict(meta or {}), local_formulas=local_formulas)
    for ident, unit, value, role in inputs:
        doc.add_input(ir_doc.input_value(ident, value, unit=unit, role=role))
    for item in nodes:
        doc.add_node(item)
    for ident, node_id, quantity in outputs:
        doc.add_output(ir_doc.output_value(ident, node_id, quantity))
    return doc.build()


def run_document(doc: Dict[str, Any], *, doc_path: Optional[str] = None) -> Dict[str, Any]:
    """把一份现成的 ``atlas.computation/2`` 交 ``atlas compute run``，返回
    ``{输出 id: {"value":…, "derivation":…}}``。

    探针/轨迹侧的计算各自有文档形状（多节点、按位置实例化），但求值入口只有这一个；
    结果里的 ``derivation`` 原样带出（公式、实参、求值者），消费端不必信 Python 的转述
    （内部计算设计 §8 阶段 I 第 3 条：Python 生产端与 Rust 消费端同一份 provenance）。
    """
    result = _run(doc, doc_path=doc_path, what=str(doc.get("id", "computation")))
    out: Dict[str, Any] = {}
    for item in result.get("outputs") or []:
        if isinstance(item, dict) and item.get("id"):
            out[str(item["id"])] = {"value": (item.get("derivation") or {}).get("value",
                                                                               item.get("value")),
                                    "derivation": item.get("derivation")}
    return out


def fold_scalars(name: str, values: Mapping[str, Any]) -> Any:
    """已经求得的**标量**按一条公式折一次（在线累加器的平方和 ⇒ 范数 / 均方根）。"""
    spec = online_spec(name)
    ports = spec.get("params") or [str(spec.get("param", "x"))]
    missing = [port for port in ports if port not in values]
    if missing:
        raise FoldFailed("折叠 %s 缺输入端口 %s（不补默认值）" % (name, missing))
    why = needs_formula(name)
    if why:
        raise FoldUnavailable("%s 没有分发的公式：%s" % (name, why))
    formula = str(spec["formula"])
    doc = ir_doc.Document("ir.fold.online.%s" % name)
    for port in ports:
        doc.add_input(ir_doc.input_value(port, float(values[port])))
    doc.add_node(_node("m", formula, [(port, port) for port in ports],
                       str(spec.get("unit", "scalar"))))
    doc.add_output(ir_doc.output_value("out", "m", name,
                                       unit=str(spec.get("returns", "scalar"))))
    result = _run(doc.build(), what=name)
    for item in result.get("outputs") or []:
        if isinstance(item, dict) and item.get("id") == "out":
            return (item.get("derivation") or {}).get("value", item.get("value"))
    raise FoldFailed("求值结果里没有 out：%s" % json.dumps(result)[:300])


def _run(doc: Dict[str, Any], *, what: str,
         doc_path: Optional[str] = None) -> Dict[str, Any]:
    """分发只走唯一组织者；这里补上「折叠哪个量」的上下文。"""
    try:
        return ir_doc.dispatch(doc, keep=doc_path, error_cls=FoldFailed, binary=ATLAS_BIN)
    except FoldFailed as exc:
        raise FoldFailed("折叠 %s 的 IR 求值没有成立：%s" % (what, exc)) from exc


def _clean(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(name))
