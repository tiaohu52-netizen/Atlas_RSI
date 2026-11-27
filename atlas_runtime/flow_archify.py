"""把 Atlas 计算计划与运行回执转换成 Archify 的 architecture IR。

边界：这里只做**证据到视图**的投影，不计算任何指标。节点上的每个数字都来自
``run_receipt.json``；连接来自 ``atlas.plan/1`` 的输入依赖。输出是
Archify 的 `architecture` JSON，可在装有 Node 的机器上离线渲染。

用法：
    python -m atlas_runtime.commands.export_flow_archify \
        --plan plans/head_causal.plan.json \
        --receipt work/plan_head_20261021/run_receipt.json \
        --out work/plan_head_20261021/flow.architecture.json
"""
from __future__ import annotations
from . import data_tables

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from .contract.generated import artifact_id

SCHEMA_VERSION = 1

# 算子 -> Archify 组件类型（架构图只有这几种语义槽位）
_COMPONENT_TYPE = data_tables.ref("protocol_tables", "flow_archify._component_type", kind="dict")

_STAGE = data_tables.ref("protocol_tables", "flow_archify._stage", kind="dict")

_STAGE_LABEL = data_tables.ref("protocol_tables", "flow_archify._stage_label", kind="dict")


def _metric_text(metric: Dict[str, Any]) -> str:
    """展示 IR 指标声明：`公式(地址)`。数学不在 Python 里，图上也只画引用。"""
    address = metric.get("address") or {}
    text = "%s@%s" % (address.get("atom", "?"), address.get("module", "?"))
    sl = address.get("slice")
    if isinstance(sl, dict) and "dim" in sl:
        text += "[%s:%s]" % (sl["dim"][0], sl["dim"][1])
    caliber = metric.get("params") or {}
    tail = ""
    if caliber:
        tail = " · " + ", ".join("%s=%s" % (k, caliber[k]) for k in sorted(caliber))
    return "%s(%s)%s" % (metric.get("formula", "?"), text, tail)


def _fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        if value != 0 and abs(value) < 1e-3:
            return "%.2e" % value
        return ("%." + str(digits) + "f") % value
    return str(value)


def _component_label(node: Dict[str, Any]) -> str:
    op = node["op"]
    p = node.get("params", {})
    if op == "load_batches":
        return "Load batches"
    if op == "measure_metric":
        return "Measure " + _metric_text(p["metric"])
    if op == "intervene":
        lo, hi = p["slice"]
        return "Intervene %s[%d:%d] %s" % (p["module"], lo, hi, p["primitive"])
    if op == "compare":
        return "Paired compare"
    if op == "decide":
        return "Decision gate"
    if op == "ngram_stats":
        return "N-gram stats (n=%d)" % p["n"]
    return op


def _slice_pair(value: Any) -> Any:
    if isinstance(value, dict) and "dim" in value:
        value = value["dim"]
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return value
    return (None, None)


def _sublabel(node: Dict[str, Any], entry: Optional[Dict[str, Any]]) -> str:
    """节点的副标题。op ⇒ 格式化函数（查表，不是 name-dispatch 链；PY-4）。"""
    out = (entry or {}).get("outputs") or {}

    def _load_batches():
        d = out.get("dataset") or {}
        return "%s batches · seq %s · seed %s" % (
            d.get("n_batches", "?"), d.get("seq_len", "?"), d.get("seed", "?"))

    def _measure_metric():
        s = out.get("series") or {}
        return "mean %s · n=%s" % (_fmt(s.get("mean")), s.get("n", "?"))

    def _intervene():
        d = out.get("dataset") or {}
        iv = d.get("intervention") or node.get("params", {})
        lo, hi = _slice_pair(iv.get("slice", [None, None]))
        return "%s · %s[%s:%s]" % (
            iv.get("primitive", "?"), iv.get("module", "?"), lo, hi)

    def _compare():
        d = out.get("delta") or {}
        return "Δ %s · 95%% CI [%s, %s] · p=%s" % (
            _fmt(d.get("delta")), _fmt(d.get("ci_low")), _fmt(d.get("ci_high")), _fmt(d.get("p")))

    def _decide():
        d = out.get("decision") or {}
        verdict = "ACCEPT" if d.get("accept") else "REJECT"
        return "%s · %s" % (verdict, (d.get("reason") or "")[:72])

    def _ngram_stats():
        c = out.get("coverage") or {}
        return "unseen %s · hapax %s · bigram repeat %s" % (
            _fmt(c.get("unseen_rate")), _fmt(c.get("hapax_rate")),
            _fmt(c.get("bigram_repeat_share")))

    formatters = {"load_batches": _load_batches, "measure_metric": _measure_metric,
                  "intervene": _intervene, "compare": _compare, "decide": _decide,
                  "ngram_stats": _ngram_stats}
    formatter = formatters.get(node["op"])
    return formatter() if formatter is not None else ""


def _source_refs(plan_path: Path, receipt_path: Path) -> List[Dict[str, str]]:
    refs: List[Dict[str, str]] = []
    for p in (plan_path, receipt_path):
        try:
            refs.append({"path": os.path.relpath(str(p), os.getcwd()).replace(os.sep, "/")})
        except ValueError:
            refs.append({"path": p.name})
    return refs


def build_architecture(
    plan: Dict[str, Any],
    receipt: Dict[str, Any],
    plan_path: Path,
    receipt_path: Path,
    output_html: str,
    title: str,
) -> Dict[str, Any]:
    """按 Archify architecture schema 生成文档；不添加 schema 之外的字段。"""
    entries = receipt.get("nodes") or {}
    components: List[Dict[str, Any]] = []
    node_index: Dict[str, Dict[str, Any]] = {}
    for node in plan["nodes"]:
        node_index[node["id"]] = node
        components.append({
            "id": node["id"],
            "type": _COMPONENT_TYPE.get(node["op"], "backend"),
            "label": _component_label(node),
            "sublabel": _sublabel(node, entries.get(node["id"])),
            "tag": node["op"],
            "sources": _source_refs(plan_path, receipt_path),
        })

    connections: List[Dict[str, Any]] = []
    for node in plan["nodes"]:
        for inp in node.get("inputs", []):
            src = inp["node"]
            src_node = node_index.get(src)
            port_type = "?"
            if src_node:
                for outp in src_node.get("outputs", []):
                    if outp["port"] == inp["port"]:
                        port_type = outp["type"]
                        break
            connections.append({
                "id": "%s_to_%s" % (src, node["id"]),
                "from": src,
                "to": node["id"],
                "label": port_type,
                "variant": "emphasis" if (src_node or {}).get("op") == "intervene" else "default",
            })

    groups: Dict[str, List[str]] = {}
    for node in plan["nodes"]:
        groups.setdefault(_STAGE.get(node["op"], "compute"), []).append(node["id"])
    boundaries = [
        {"kind": "region", "label": _STAGE_LABEL[stage], "wraps": ids}
        for stage, ids in groups.items()
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "diagram_type": "architecture",
        "meta": {
            "title": title,
            "subtitle": "%s · seed %s · plan %s" % (
                plan["meta"]["title"], plan["meta"]["seed"], receipt.get("plan_sha256", "")[:12]),
            "output": output_html,
            "visual_preset": "signal-flow",
        },
        "layout": {"mode": "grid", "cols": 3, "gapX": 64, "gapY": 56},
        "components": components,
        "boundaries": boundaries,
        "connections": connections,
    }


def validate_against_archify(doc: Dict[str, Any], archify_root: Path) -> None:
    """用 Archify 自己的 JSON Schema 校验；失败带路径抛出。"""
    import jsonschema
    from jsonschema import RefResolver

    schema_dir = archify_root / "archify" / "schemas"
    schema = json.loads((schema_dir / "architecture.schema.json").read_text(encoding="utf-8"))
    common = json.loads((schema_dir / "common.schema.json").read_text(encoding="utf-8"))
    resolver = RefResolver(
        base_uri=schema_dir.as_uri() + "/",
        referrer=schema,
        store={"common.schema.json": common},
    )
    jsonschema.Draft202012Validator(schema, resolver=resolver).validate(doc)


def export(
    plan_path: Path,
    receipt_path: Path,
    out_path: Path,
    archify_root: Path,
    output_html: Optional[str] = None,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("plan_sha256") and plan.get("schema") != artifact_id("plan", 1):
        raise ValueError("不是 atlas.plan/1 计划：%r" % (plan.get("schema"),))
    html = output_html or (out_path.stem.replace(".", "_") + ".html")
    doc = build_architecture(
        plan, receipt, plan_path, receipt_path, html,
        title or "Atlas flow · %s" % plan["meta"]["title"],
    )
    validate_against_archify(doc, archify_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return doc
