"""atlas_runtime.joint.ir_step -- 联合场/联合测量的**折叠步**交给 Rust 求值（PY-1 执行侧）。

``ir_eval.py`` 一次求一条公式的一个量。联合场要的是另一种形状：**同一批 L1 累加量
一次折出许多个读数**（逐模块的 rms、捕获率、余弦、按 seed 的均值/标准差）。做法与
``ir_eval`` 相同但一份文档里有多个节点、多个输出：

1. Python 只做**常内存的累加**（平方和、内积、计数）——那是求和，不是算术结论；
2. 开方、除法、按 seed 的均值/标准差全部写成 ``atlas.computation/2`` 的节点，
   点名的公式在 ``crates/atlas-formula/formulas/*.atlas``（数学只有一份）；
3. 调一次唯一的 ``atlas`` 入口（``compute run``），把每个输出连同它自带的
   ``derivation``（公式名 + 实参 + 求值者）读回来。

这里**一个算式都没有**。口径参数（数值下限之类）作为**输入**进来并写进 ``caliber.extra``
（PY-6），不散在 Python 字面量里。

失败就是失败：文档不过类型/单位闸、公式不在库里、某个输出读不到 ⇒
:class:`JointFoldError`（带 CLI 原始说明）。不返回 NaN、不补 0、不退回 Python 自己算。

规格文档：``ir/joint_field_capture.json``（同一批公式的注册形态，过 ``atlas compute check``）。
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .. import ir_doc
from ..contract.generated import SCHEMA_IDS
from ..paths import native_executable

COMPUTATION_SCHEMA = SCHEMA_IDS["computation"]

ATLAS_BIN = native_executable("ATLAS_IR_EVAL_BIN")

#: 下面这些名字是**公式库里的名字**（`atlas formula list` 能看到），不是本地算子表：
#: 每条 helper 只把一种折叠接到一个公式上；新增一种折叠 = 加一条公式 + 一个 helper，
#: 数学本体仍然只在 ``crates/atlas-formula/formulas/*.atlas``（PY-4）。
FORMULA_RMS = "root_mean_of_sum_sq"            # sqrt(sum_sq / n)
FORMULA_SQRT = "scalar_sqrt"                   # sqrt(x)
FORMULA_MEAN = "estimator_mean"                # mean(x[])
FORMULA_STD = "population_std"                 # 总体标准差（除以 n）
FORMULA_RATIO = "ratio"                        # x / y
FORMULA_SCALE = "scaled_ratio"                 # x / y * scale


class JointFoldError(RuntimeError):
    """这一批折叠没有成立；携带 CLI 的原始说明，让调用方看清缺什么。"""


def _node(node_id: str, formula: str, args: Sequence[Tuple[str, str]], unit: str,
          estimator: str) -> Dict[str, Any]:
    return {
        "id": node_id,
        "op": "atlas." + formula,
        "level": "l2",
        "args": [{"port": port, "input": ref} for port, ref in args],
        "outputs": [{"name": "v", "identity": {"unit": unit, "estimator": estimator}}],
    }


def _input(ident: str, value: Any, unit: str = "scalar") -> Dict[str, Any]:
    return {"id": ident, "role": "measurement", "unit": unit, "value": value}


def _run(doc: Dict[str, Any], what: str, keep_doc: Optional[str] = None) -> Dict[str, Any]:
    """写临时文档 → 调一次 ``atlas compute run`` → 读回结果；任何一步不过就抛。"""
    workdir = tempfile.mkdtemp(prefix="atlas-joint-fold-")
    path = os.path.join(workdir, "computation.json")
    out_path = os.path.join(workdir, "result.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, ensure_ascii=False)
    if keep_doc:
        with open(str(keep_doc), "w", encoding="utf-8") as handle:
            json.dump(doc, handle, ensure_ascii=False, indent=1)
    try:
        proc = subprocess.run([ATLAS_BIN, "compute", "run", path, "--out", out_path],
                              capture_output=True, text=True)
    except OSError as exc:
        raise JointFoldError("求值入口 `%s` 起不来：%s" % (ATLAS_BIN, exc)) from exc
    if proc.returncode != 0 or not os.path.exists(out_path):
        detail = (proc.stderr or proc.stdout).strip()
        raise JointFoldError("折叠 %s 的 IR 求值没有成立：%s" % (what, detail[:400]))
    with open(out_path, encoding="utf-8") as handle:
        result = json.load(handle)
    if result.get("status") not in (None, "ok"):
        raise JointFoldError("折叠 %s 的结果状态不是 ok：%s" % (what, str(result)[:300]))
    return result


def _collect(result: Dict[str, Any], wanted: Mapping[str, str], what: str) -> Dict[str, Any]:
    """按 ``{key: output_id}`` 取回每个值；取不到就抛，不猜字段、不补默认。"""
    by_id: Dict[str, Any] = {}
    for item in result.get("outputs") or []:
        if isinstance(item, dict) and item.get("id") is not None:
            by_id[str(item["id"])] = item
    out: Dict[str, Any] = {}
    for key, output_id in wanted.items():
        item = by_id.get(output_id)
        if item is None or "value" not in item:
            raise JointFoldError("折叠 %s 的结果里没有输出 %r（%s）" % (what, output_id, key))
        out[key] = item["value"]
    return out


def _doc(ident: str, inputs: List[Dict[str, Any]], nodes: List[Dict[str, Any]],
         outputs: List[Dict[str, Any]], quantities: Iterable[str]) -> Dict[str, Any]:
    doc = ir_doc.Document(ident, meta={
        "why": "联合场/联合测量的折叠量由 Rust 公式求值（PY-1）；"
               "规格见 ir/joint_field_capture.json，Python 侧一个算式都没有。",
        "quantities": sorted(quantities),
    })
    for item in inputs:
        doc.add_input(item)
    for item in nodes:
        doc.add_node(item)
    for item in outputs:
        doc.add_output(item)
    return doc.build()


def _clean(key: Any) -> str:
    return "".join(ch if ch.isalnum() or ch in "._" else "_" for ch in str(key))


def _fold(ident: str, formula: str, ports: Sequence[str], rows: Mapping[str, Sequence[Any]],
          out_unit: str, estimator: str, in_unit: str = "scalar",
          matrix_port: str = "") -> Dict[str, Any]:
    """每个 key 一条 IR 节点；**一次** ``compute run`` 把这批折叠全部做完。

    ``rows`` 是 ``{key: [按 ports 顺序的实参]}``。``matrix_port`` 指定哪一个实参是
    「一批标量」（按 ``[n,1]`` 的列形状喂给 ``u[,]`` 型公式）。
    """
    inputs: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []
    outputs: List[Dict[str, Any]] = []
    wanted: Dict[str, str] = {}
    for key, values in sorted(rows.items(), key=lambda kv: str(kv[0])):
        if len(values) != len(ports):
            raise JointFoldError("%s 的 %r 有 %d 个实参，公式要 %d 个（%s）"
                                 % (ident, key, len(values), len(ports), formula))
        clean = _clean(key)
        node_id = "f_%s" % clean
        args: List[Tuple[str, str]] = []
        for port, value in zip(ports, values):
            ref = "%s.%s" % (port, clean)
            if port == matrix_port and isinstance(value, (list, tuple)):
                value = [[float(v)] for v in value]
            inputs.append(_input(ref, value, in_unit))
            args.append((port, ref))
        nodes.append(_node(node_id, formula, args, out_unit, estimator))
        output_id = "o.%s" % clean
        outputs.append({"id": output_id, "node": node_id, "port": "v",
                        "quantity": str(key), "unit": out_unit})
        wanted[key] = output_id
    if not nodes:
        return {}
    result = _run(_doc(ident, inputs, nodes, outputs, rows.keys()), ident)
    return _collect(result, wanted, ident)


def rms_from_sums(rows: Mapping[str, Sequence[Any]], estimator: str = "ir.joint.rms") -> Dict[str, Any]:
    """``{key: [平方和, 计数]}`` ⇒ ``sqrt(sum_sq / n)``（``root_mean_of_sum_sq``）。

    联合场里逐模块的 ``target_rms`` / ``response_rms`` / ``path_rms`` 与按秩捕获率都是这个
    形状：分子是**平方和**，分母是元素数或总能量。计数为 0 的行不该进来（调用方按缺测处理），
    这里不替调用方把 0 除成 inf 或 0。
    """
    return _fold("ir.fold.rms", FORMULA_RMS, ("sum_sq", "n"), rows, "scalar", estimator)


def sqrt_rows(rows: Mapping[str, Any], estimator: str = "ir.joint.sqrt") -> Dict[str, Any]:
    """``{key: 平方和}`` ⇒ ``sqrt(x)``（``scalar_sqrt``）。"""
    return _fold("ir.fold.sqrt", FORMULA_SQRT, ("x",),
                 {key: [value] for key, value in rows.items()}, "scalar", estimator)


def mean_rows(rows: Mapping[str, Sequence[Any]], estimator: str = "ir.joint.mean") -> Dict[str, Any]:
    """``{key: [一批已求得的标量]}`` ⇒ 均值（``estimator_mean``）。空列表不进来。"""
    return _fold("ir.fold.mean", FORMULA_MEAN, ("x",),
                 {key: [list(values)] for key, values in rows.items()}, "scalar", estimator)


def std_rows(rows: Mapping[str, Sequence[Any]], estimator: str = "ir.joint.std") -> Dict[str, Any]:
    """``{key: [一批已求得的标量]}`` ⇒ **总体**标准差（``population_std``，除以 n）。

    按 ``scalar[,]`` 的形状喂：一列 n 行（``var_axis0`` 沿行归约）。
    """
    return _fold("ir.fold.std", FORMULA_STD, ("x",),
                 {key: [list(values)] for key, values in rows.items()}, "scalar", estimator,
                 matrix_port="x")


def ratio_rows(rows: Mapping[str, Sequence[Any]], estimator: str = "ir.joint.ratio",
               out_unit: str = "ratio") -> Dict[str, Any]:
    """``{key: [分子, 分母]}`` ⇒ ``x / y``（``ratio``）。分母为 0 的行不该进来。"""
    return _fold("ir.fold.ratio", FORMULA_RATIO, ("x", "y"), rows, out_unit, estimator)


def score_scale_from_ir(head_dim: int) -> float:
    """注意力分数缩放 ``1/√d_head`` —— 数学是 ``root_mean_of_sum_sq(1, d_head)``。

    ``atlas.attn`` 把 ``scale`` 声明成**显式输入口径参数**
    （``softmax(contract(q, k, head_dim) * scale, key)``），所以这个数必须由 IR 给出、
    随读数写进 ``caliber.extra``，不能在 Python 里 ``1/math.sqrt(dh)``（PY-1 / PY-6）。
    """
    if int(head_dim) <= 0:
        raise JointFoldError("head_dim 必须是正数，得到 %r" % (head_dim,))
    folded = rms_from_sums({"scale": [1.0, int(head_dim)]}, estimator="ir.joint.score_scale")
    return float(folded["scale"])
