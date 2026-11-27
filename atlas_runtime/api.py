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


# --------------------------------------------------------------------- 场景
def scene(snapshot_dir: str) -> Dict[str, Any]:
    """由声明 + 剖面长出**空间规格**（几何/场/动效/视图/挂载物/内部）。"""
    from .contract import Snapshot
    from .space_builder import build_scene
    decl_path = os.path.join(snapshot_dir, "declaration.json")
    if not os.path.exists(decl_path):
        raise FileNotFoundError("没有 declaration.json：%s" % snapshot_dir)
    with open(decl_path, encoding="utf-8") as fh:
        decl = json.load(fh)
    snap = None
    if os.path.exists(os.path.join(snapshot_dir, "manifest.json")):
        try:
            snap = Snapshot.load(snapshot_dir)
        except Exception:
            snap = None
    return build_scene(decl, snap).to_dict()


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
