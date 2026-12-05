"""Python-side helpers used by Atlas adapters and IR producers.

Python has two roles only: the NDJSON worker backend invoked by the Rust
``atlas`` binary, and front-end helpers that produce inputs or IR documents for
Rust to validate and evaluate. This module is a library surface, not a CLI:
there is no ``atlas_runtime.cli`` entry point. Model operations exposed to users
are routed through ``atlas model`` and ``python/atlas_worker.py``.

This module must not become a parallel decision, derived-computation or report
layer. L2 calculations belong in Atlas formulas; L3 judgments belong in Rust
with explicit references. Remote serving and presentation belong to consumers.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from . import adapters as AD


# --------------------------------------------------------------------- 声明
def declare(spec: str, device: str = "cpu", out: str = "") -> Dict[str, Any]:
    """加载并声明一个模型（**模型自己说自己**）。"""
    loaded = AD.load(spec, device=device)
    doc = loaded.manifest
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "declaration.json"), "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=1)
    return doc


def geometry(spec: str, device: str = "cpu", out: str = "") -> Dict[str, Any]:
    """提取干预几何（零前向，只读模块树）。"""
    from .intervention_geometry import geometry as extract
    loaded = AD.load(spec, device=device)
    doc = extract(loaded, spec=spec)
    if out:
        from .intervention_geometry import write_geometry
        write_geometry(doc, out)
    return doc


def capture(spec: str, declaration: Any, input_ids: List[int], out: str = "",
            device: str = "cpu") -> Dict[str, Any]:
    """执行采集抽头：一次真实前向，返回逐 tap 结果与 observe 行。"""
    from .capture_taps import load_declaration, run_capture
    loaded = AD.load(spec, device=device)
    results, observe = run_capture(
        loaded.model, load_declaration(declaration), list(input_ids),
        out=out or None, device=device,
    )
    return {"results": results, "observe": observe}


# --------------------------------------------------------------------- 剖面
def profile(spec: str, out: str, *, n: int = 32, cut: int = 128, device: str = "cuda",
            vram_guard_pct: float = 92.0, probes: Optional[List[str]] = None,
            extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """跑剖面（GPU）。**守限 + 排队由调用方保证**（见 commands/ 里的现成命令）。"""
    from .batching import BatchBuilder
    from .jobs import Aggregator, run_rows, write_snapshot
    from .probes.base import ProbeContext, ProbeRegistry
    from .probes.readout import ReadoutProbe
    from .contract import Caliber, Provenance

    loaded = AD.load(spec, device=device)
    rs = loaded.row_source
    if rs is None or not os.path.exists(rs.rows_path):
        raise ValueError("这个适配器没有行集（%s）⇒ 跑不了真实行" % spec)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(rs.tokenizer_path)
    tmpl = open(rs.template_path, encoding="utf-8").read() if rs.template_path else ""
    bb = BatchBuilder(tok, template=tmpl, rowset=rs.rowset, device=device)
    rows = rs.rows(n)
    reg = ProbeRegistry()
    reg.register(ReadoutProbe())
    # 探针名 ⇒ 实现类（查表，不是 name-dispatch 链；PY-4）。
    def _probe_classes():
        from .probes.attention import AttentionProbe
        from .probes.inner import HeadGeomProbe, InnerGeomProbe
        from .probes.lexicon import LexiconProbe
        from .probes.space_geom import SpaceGeomProbe
        return {"attn": (AttentionProbe,),
                "inner": (InnerGeomProbe, HeadGeomProbe),
                "space": (SpaceGeomProbe, LexiconProbe)}

    probe_classes = _probe_classes()
    for name in (probes or []):
        for probe_cls in probe_classes.get(name, ()):
            reg.register(probe_cls())
    agg = Aggregator()
    cal = Caliber(estimator="atlas_runtime.probes.readout", rowset=rs.rowset, n=0,
                  aggregation="mean_over_rows(mean_over_positions)", scope="n/a")
    prov = Provenance(script="atlas profile", model_hash=loaded.manifest.get("weight_hash", ""),
                      snapshot_id=os.path.basename(os.path.abspath(out)))

    def one(row):
        batch = bb.build(row, cut=cut)
        ctx = ProbeContext(loaded.model, loaded.manifest, batch, device=device,
                           snapshot_id=prov.snapshot_id, script=prov.script,
                           model_hash=prov.model_hash)
        return reg.run(ctx)

    res = run_rows(rows, one, agg=agg, guard_pct=vram_guard_pct, device=device)
    bundles = agg.finalize()
    for b in bundles:
        b.caliber = cal
        b.provenance = prov
    info = write_snapshot(out, bundles, snapshot_id=prov.snapshot_id,
                          model={"name": loaded.name, "spec": spec, "model_kind": "real"},
                          enforce_schema=True)
    return {"snapshot": out, "n_bundles": info["n_bundles"],
            "rejected": info["rejected"], **res.summary()}


# --------------------------------------------------------------------- 嵌入式观测
def attach(spec: str, plan: str, *, device: str = "cpu", max_bytes: int = 64 * 1024 * 1024):
    """加载模型并按节点计划附着 Atlas 观测层。"""
    from .nodes import AtlasAttachment, load_plan
    specs = load_plan(plan)
    if not specs:
        # 空计划不是「什么都不挂」的合法状态：调用方给了 plan 文件，却一个节点
        # 都没有 —— 那多半是写错了文件。明确报错，不返回一个静默空转的附件。
        raise ValueError("观测计划 %s 里没有节点（阈值：至少 1 个）" % plan)
    loaded = AD.load_observed(spec, device=device, specs=specs)
    if loaded.attachment is None:
        # 适配器没有接 attachment 接缝时，仍然在这里补上同一个实现。
        loaded.attachment = AtlasAttachment(loaded.model, loaded.manifest, specs)
        loaded.attachment.attach()
    loaded.attachment.store.max_bytes = int(max_bytes)
    return loaded


def describe_attachment(spec: str, plan: str, *, device: str = "cpu") -> Dict[str, Any]:
    """只加载模型并打印节点计划如何落到声明的模块。"""
    from .nodes import describe, load_plan
    loaded = AD.load(spec, device=device)
    return {"spec": spec, "nodes": describe(loaded.model, loaded.manifest, load_plan(plan))}


# --------------------------------------------------------------------- 模型空间
#: Atlas 的 dtype 词表（Rust 侧是闭词表）：场景摘要里的 torch dtype 名要落到这里，
#: 否则模型空间契约认不得它（解析直接失败）。认不得的就整个不写（缺失就是缺失，不编）。
_DTYPE_NAMES = {
    "torch.float32": "f32", "float32": "f32", "f32": "f32",
    "torch.float64": "f64", "float64": "f64", "f64": "f64",
    "torch.float16": "f16", "float16": "f16", "f16": "f16",
    "torch.bfloat16": "bf16", "bfloat16": "bf16", "bf16": "bf16",
    "torch.int64": "i64", "int64": "i64", "i64": "i64",
    "torch.int32": "i32", "int32": "i32", "i32": "i32",
    "torch.uint8": "u8", "uint8": "u8", "u8": "u8",
    "torch.bool": "bool", "bool": "bool",
}


def _model_identity(model: Dict[str, Any], decl: Dict[str, Any]) -> Dict[str, Any]:
    """场景摘要的模型段 ⇒ 模型空间契约的模型身份（id / dtype / 参数量）。

    **只加不改**：摘要里认得的键（dtype）要落到 Atlas 的 dtype 词表，原值留在
    meta.dtype_name；认不得的 dtype 就整个不写。
    """
    out = dict(model or {})
    meta = dict(out.get("meta") or {})
    identity = str(out.get("name") or decl.get("spec") or "").strip()
    if identity:
        out["id"] = identity
    spec = decl.get("spec")
    if spec:
        meta.setdefault("spec", str(spec))
    dtype = out.get("dtype")
    if isinstance(dtype, str) and dtype:
        meta.setdefault("dtype_name", dtype)
        mapped = _DTYPE_NAMES.get(dtype.strip().lower())
        if mapped:
            out["dtype"] = mapped
        else:
            out.pop("dtype")
    count = out.get("n_params")
    if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
        out["n_parameters"] = int(count)
    if meta:
        out["meta"] = meta
    return out


def _space_nodes(instances: List[Dict[str, Any]],
                 edges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """场景实例 ⇒ 模型空间节点；边引用的端点若不在实例里，补一个占位节点并记账。

    悬空引用是模型空间契约的违规项（atlas space check 会报出来），不能靠少说一句
    过关；补出来的占位节点带 meta，说明它是从边里来的，不冒充场景里的实例。
    """
    nodes: List[Dict[str, Any]] = []
    known: Dict[str, bool] = {}
    for item in instances or []:
        node_id = str(item.get("id") or "").strip()
        if not node_id:
            continue
        role = item.get("role")
        node: Dict[str, Any] = {"id": node_id,
                                 "kind": str(role or item.get("kind") or "module")}
        if role:
            node["role"] = str(role)
        layer = item.get("layer")
        if isinstance(layer, int) and not isinstance(layer, bool):
            node["layer"] = int(layer)
        node["meta"] = {"instance_kind": item.get("kind"),
                        "provenance": item.get("provenance"),
                        "geometry_status": item.get("geometry_status")}
        nodes.append(node)
        known[node_id] = True
    for edge in edges or []:
        for key in ("from", "to"):
            endpoint = str(edge.get(key) or "").strip()
            if not endpoint or endpoint in known:
                continue
            nodes.append({"id": endpoint, "kind": "ungrounded-endpoint",
                          "meta": {"source": "edge_endpoint",
                                   "note": "场景实例里没有这个节点（边引用了它）"}})
            known[endpoint] = True
    return nodes


def _as_model_space(doc: Dict[str, Any], decl: Dict[str, Any]) -> Dict[str, Any]:
    """给场景规格补上模型空间的那部分（模型身份 + 节点），场景键原样保留。

    为什么在 Python 侧补：模型空间契约的消费者是 Rust 的 atlas space check；场景
    规格的实例/连线本来就是它的节点/连线，缺的只是模型身份与节点的显式列表。
    """
    out = dict(doc or {})
    out["model"] = _model_identity(out.get("model") or {}, decl or {})
    out["nodes"] = _space_nodes(out.get("instances") or [], out.get("edges") or [])
    meta = dict(out.get("meta") or {})
    meta.setdefault("scene_schema", out.get("schema"))
    out["meta"] = meta
    return out


# --------------------------------------------------------------------- 场景
def scene(snapshot_dir: str) -> Dict[str, Any]:
    """由声明 + 剖面长出**空间规格**（几何/场/动效/视图/挂载物/内部）。

    产出**同时是模型空间文档**（模型身份 + 节点 + 连线）：模型空间契约的消费者是
    Rust 的 atlas space check，而场景规格的实例/连线本来就是它的节点/连线，
    缺的只是模型身份与节点的显式列表。场景规格的键原样保留，不丢东西。
    """
    from .contract import Snapshot
    from .space_builder import build_scene
    decl_path = os.path.join(snapshot_dir, "declaration.json")
    if not os.path.exists(decl_path):
        raise FileNotFoundError("没有 declaration.json：%s" % snapshot_dir)
    with open(decl_path, encoding="utf-8") as fh:
        decl = json.load(fh)
    snap = None
    manifest_path = os.path.join(snapshot_dir, "manifest.json")
    if os.path.exists(manifest_path):
        try:
            snap = Snapshot.load(snapshot_dir)
        except Exception as exc:
            # 文件存在 != 没有快照：读不出来的清单不能降级成「只有声明」的场景，
            # 否则快照里的读数会无声消失。
            raise ValueError("快照清单存在但读不出来：%s（%s: %s）"
                             % (manifest_path, type(exc).__name__, exc)) from exc
    return _as_model_space(build_scene(decl, snap).to_dict(), decl)


# --------------------------------------------------------------------- 判决
def judge(snapshot_dir: str) -> List[Dict[str, Any]]:
    """判据求值（纯函数 × 剖面）。"""
    from .contract import Snapshot
    from .criteria import builtins as _b
    from .criteria.core import judge_all, to_json
    snap = Snapshot.load(snapshot_dir)
    return to_json(judge_all(snap, _b.all_criteria()))


def ask(snapshot_dir: str, question: str) -> Dict[str, Any]:
    """问模型一个问题：先用关键词路由到判据，再给出结论与口径。"""
    from .ask import route, default_criteria
    from .contract import Snapshot
    from .criteria.core import judge_all
    snap = Snapshot.load(snapshot_dir)
    crits = default_criteria()
    best, others = route(question, crits)
    js = judge_all(snap, crits)
    by_key = {j.criterion: j for j in js}
    if best is None:
        return {"question": question, "matched": False, "answers": [],
                "candidates": [c.key for c in crits]}
    j = by_key.get(best.key)
    if j is None or j.status != "ok":
        return {"question": question, "matched": False, "answers": [],
                "candidates": [best.key] + [c.key for c in others],
                "reason": (j.reason if j is not None else "判据未执行")}
    return {"question": question, "matched": True,
            "answers": [{"criterion": j.criterion, "proposition": j.proposition,
                         "verdict": j.verdict, "detail": j.detail,
                         "caliber": j.caliber.to_dict() if hasattr(j.caliber, "to_dict") else j.caliber}],
            "candidates": [c.key for c in others]}


# --------------------------------------------------------------------- 检查
def check(artifact: str) -> List[str]:
    """产出检查闸（schema / 溯源 / 非有限 / 退化几何）。"""
    from .checks import check_artifact
    return check_artifact(artifact)


# --------------------------------------------------------------------- 报告
def report(snapshot_dir: str) -> str:
    """**终端绑定**：把模型空间渲染成文本（引擎直出，不经任何前端）。"""
    spec = scene(snapshot_dir)
    m = spec.get("model") or {}
    lines: List[str] = []
    lines.append("模型：%s ｜ %s 层 ｜ %s 参数" % (m.get("name"), m.get("n_layers"),
                                                m.get("n_params")))
    lines.append("空间：%d 个块 ｜ %d 条连线 ｜ %d 个场 ｜ %d 个视图"
                 % (len(spec.get("instances") or []), len(spec.get("edges") or []),
                    len(spec.get("fields") or []), len(spec.get("views") or [])))
    for v in spec.get("views") or []:
        lines.append("  【%s】%s" % (v.get("title"), v.get("what_it_says")))
    for key, title in (("mounts", "挂载物 ⇒ 模型自己的反应"), ("internals", "模型内部")):
        cards = spec.get(key) or []
        if not cards:
            continue
        lines.append("")
        lines.append("—— %s ——" % title)
        for c in cards:
            lines.append("  【%s】%s" % (c.get("name"), c.get("plain")))
            for n in (c.get("numbers") or []):
                lines.append("      %-22s %s" % (n.get("label"), n.get("value")))
    return "\n".join(lines)


# --------------------------------------------------------------------- 其它
def adapters(*, include_unavailable: bool = False) -> List[Dict[str, Any]]:
    """适配器自索引（换模型 = 加一个适配器）。

    默认只列**现在能用**的（``status="ready"``）。``include_unavailable=True``
    时把本机依赖导入失败的可选适配器一起列出（``status="unavailable"``，
    带 ``extensions.unavailable``：模块 / 异常 / 认领条件 / 修复提示）——
    环境故障不藏起来，但也绝不把它们谎报成 ready。
    """
    return AD.self_index() if include_unavailable else AD.available()


def unavailable_adapters() -> List[Dict[str, Any]]:
    """本机**依赖导入失败**的适配器（环境故障，不是「没有适配器」）。"""
    return [record.to_dict() for record in AD.unavailable()]


def schema_family() -> List[Dict[str, str]]:
    """产物类型家族（字段契约）。"""
    from .schema import describe
    return describe()
