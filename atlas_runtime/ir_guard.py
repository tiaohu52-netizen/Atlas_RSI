"""IR 保障器：L1 读数 → 程序化 computation 文档 → Rust 求值 → 带 derivation 的 L2。

照搬 archify 的范式（程序化投影、单来源、字节级对账、失败具名不降级），
再叠加 `space_ir.py` / `ir_fold.py` 已有的「生成 → compute run → derivation」闭环，
把这条闭环变成**唯一合法路径**：

* **不手写 IR**：文档只由 `ir_doc.Document`（唯一构造器）从 L1 读数 +
  `summary_formulas.json` 的公式声明装配；schema id 来自生成契约表。
* **不抄公式名单**：公式名、形参、单位从 `atlas formula list --json` 取（Rust 唯一源），
  调用方只能点名要哪个折叠量，名字表在数据文件里。
* **不能只靠声明**：`derive()` 真的调 `atlas compute run`；每个输出必须带回
  `derivation`（公式 / 实参 / 求值者），缺一个就抛 `IrGuardError`。
  不返回 NaN、不补 0、不退回 Python 自己算。
* **可复算对账**：生成文档带 `generated_by` / `input_digest` / `folds` /
  `formula_signatures_digest`；`check_document()` 重新生成并逐字节比对，
  手写或漂移的文档只能标成 `spec`（历史规格），不得作为 IR 契约。
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from . import data_tables, ir_doc, ir_eval, ir_fold
from .contract.generated import SCHEMA_IDS

GENERATOR = "atlas_runtime.ir_guard"
TABLE = "summary_formulas"
COMPUTATION_SCHEMA = SCHEMA_IDS["computation"]


class IrGuardError(RuntimeError):
    """IR 没有成立；消息带上缺什么，不用默认值把失败伪装成读数。"""


def stable(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value: Any) -> str:
    """Stable JSON rendering 的 sha256（`sha256:<64 hex>`）：文档对账按内容身份使用。"""
    return "sha256:" + hashlib.sha256(stable(value).encode("utf-8")).hexdigest()


def _clean(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(name))


def _fold_specs() -> Mapping[str, Any]:
    return data_tables.entries(TABLE, "folds")


def _needs_formula(name: str) -> str:
    reasons = data_tables.entries(TABLE, "needs_formula")
    return str(reasons.get(name, "")) if isinstance(reasons, dict) else ""


def _signatures() -> Mapping[str, Any]:
    return ir_eval.formula_signatures()


def _signature_digest(signatures: Mapping[str, Any]) -> str:
    return digest({name: row.get("digest", "") for name, row in signatures.items()})


def build(readings: Mapping[str, Any], folds: Sequence[str], *,
          doc_id: str = "ir.guard") -> Dict[str, Any]:
    """程序化装配一份 `atlas.computation/2`。这里一个算式都没有。

    `readings` 是 L1 原始读数（键 = 端口名），`folds` 是要折叠出的量名。
    公式名、形参数、端口名、单位全部来自数据声明与 Rust 公式库签名。
    """
    if not readings:
        raise IrGuardError("没有 L1 读数，无法构造 IR（不生成空文档）")
    requested = [str(name) for name in folds]
    if not requested:
        raise IrGuardError("没有指定折叠量，无法构造 IR")
    specs = _fold_specs()
    signatures = _signatures()
    doc = ir_doc.Document(doc_id, meta={
        "generated_by": GENERATOR,
        "input_digest": digest(readings),
        "folds": requested,
        "formula_signatures_digest": _signature_digest(signatures),
        "note": "本文件由 ir_guard.build 生成，不得手改；重生成对账见 check_document",
    })
    for port, value in readings.items():
        doc.add_input(ir_doc.input_value(str(port), value, unit="scalar"))
    for name in requested:
        spec = specs.get(name)
        if not isinstance(spec, dict):
            raise IrGuardError("折叠量 %r 没有在 %s 里登记（不猜公式）" % (name, TABLE))
        why = _needs_formula(name)
        if why:
            raise IrGuardError("折叠量 %r 没有分发的公式：%s" % (name, why))
        formula = str(spec["formula"])
        signature = signatures.get(formula)
        if signature is None:
            raise IrGuardError("公式 %r 不在 Rust 公式库（先写进 formulas/*.atlas）" % formula)
        ports = [str(port) for port in (spec.get("params") or [spec.get("param", "x")])]
        missing = [port for port in ports if port not in readings]
        if missing:
            raise IrGuardError("折叠 %r 缺 L1 输入端口 %s（不补默认值）" % (name, missing))
        if len(ports) != len(signature["params"]):
            raise IrGuardError("公式 %r 的形参 %s 与登记端口 %s 不一致"
                               % (formula, signature["params"], ports))
        unit = str(spec.get("returns") or spec.get("unit") or signature["ret"])
        node_id = "node." + _clean(name)
        doc.add_node(ir_doc.node(node_id, formula, [(port, port) for port in ports],
                                 out_unit=unit, estimator=formula))
        doc.add_output(ir_doc.output_value("out." + _clean(name), node_id, name,
                                           unit=unit, estimator=formula))
    return doc.build()


def derive(readings: Mapping[str, Any], folds: Sequence[str], *,
           doc_id: str = "ir.guard", keep: Optional[str] = None) -> Dict[str, Any]:
    """生成 IR → `compute run` → 校验 derivation，返回 `{量名: {value, derivation, computation_ref}}`。

    任何一步不成立都抛 `IrGuardError`；没有「Python 再算一遍」的退路。
    """
    doc = build(readings, folds, doc_id=doc_id)
    result = ir_fold.run_document(doc, doc_path=keep)
    reference = digest(doc)
    by_id = {"out." + _clean(name): str(name) for name in folds}
    derived: Dict[str, Any] = {}
    for out_id, item in result.items():
        name = by_id.get(str(out_id))
        if name is None:
            raise IrGuardError("IR 返回了未登记的输出 %r" % out_id)
        derivation = item.get("derivation")
        if not isinstance(derivation, dict):
            raise IrGuardError("输出 %r 没有 derivation，不能当作 L2 读数" % name)
        provenance = derivation.get("provenance") or {}
        if not derivation.get("method") or not provenance.get("computation") \
                or not provenance.get("evaluator"):
            raise IrGuardError("输出 %r 的 derivation 缺 method / provenance（公式、求值者）" % name)
        value = item.get("value")
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            raise IrGuardError("输出 %r 不是有限数（不返回 NaN/Inf）" % name)
        if derivation.get("value") != value:
            raise IrGuardError("输出 %r 的 derivation.value 与输出值不一致" % name)
        derived[name] = {"value": value, "derivation": derivation,
                         "computation_ref": reference}
    absent = [str(name) for name in folds if str(name) not in derived]
    if absent:
        raise IrGuardError("IR 没有产出这些量：%s" % absent)
    return derived


def check_document(doc: Mapping[str, Any]) -> Dict[str, Any]:
    """判定一份 computation 文档能否作为 IR 契约，并对生成文档做逐字节重生成对账。

    * `generated`  由保障器生成且与当前公式库对账一致 ⇒ 可求值。
    * `spec`       明确标注的历史规格文档 ⇒ 不是契约，不得被生产路径求值。
    * `invalid`    手写未标注 / 漂移 / 结构不合规 ⇒ 必须失败。
    """
    problems: List[str] = []
    if doc.get("schema") != COMPUTATION_SCHEMA:
        problems.append("schema 不是 %s" % COMPUTATION_SCHEMA)
    meta = doc.get("meta") or {}
    if meta.get("doc_role") == "spec":
        return {"status": "spec", "problems": [],
                "detail": "历史规格文档，不是 IR 契约；生产路径不得用它求值"}
    if meta.get("generated_by") != GENERATOR:
        problems.append("手写 IR 未标注 doc_role=spec，也没有 generated_by；不能作为契约")
        return {"status": "invalid", "problems": problems, "detail": ""}
    if not doc.get("nodes") or not doc.get("outputs"):
        problems.append("生成文档缺节点或输出")
    readings = {str(item["id"]): item.get("value")
                for item in doc.get("inputs", []) if isinstance(item, dict) and item.get("id")}
    folds = list(meta.get("folds") or [])
    try:
        rebuilt = build(readings, folds, doc_id=str(doc.get("id", "")))
    except IrGuardError as exc:
        problems.append("无法重新生成：%s" % exc)
    else:
        if stable(rebuilt) != stable(dict(doc)):
            problems.append("生成漂移：文档与当前公式库/输入重生成结果不一致")
    return {"status": "generated" if not problems else "invalid",
            "problems": problems, "detail": ""}


def guard_directory(root: str) -> Dict[str, Any]:
    """对 `ir/` 下所有 computation 文档跑保障器，返回分类清单（不静默跳过手写件）。"""
    import os

    results: List[Dict[str, Any]] = []
    for dirpath, _dirs, files in os.walk(root):
        for filename in sorted(files):
            if not filename.endswith(".json"):
                continue
            path = os.path.join(dirpath, filename)
            with open(path, encoding="utf-8") as handle:
                doc = json.load(handle)
            if doc.get("schema") != COMPUTATION_SCHEMA:
                continue
            report = check_document(doc)
            results.append({"file": os.path.relpath(path, root), **report})
    counts = {status: sum(1 for row in results if row["status"] == status)
              for status in ("generated", "spec", "invalid")}
    return {"root": root, "documents": results, "counts": counts,
            "ok": counts["invalid"] == 0}
