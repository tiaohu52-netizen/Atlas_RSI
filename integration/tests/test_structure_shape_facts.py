"""形状是结构事实：导出器必须把它交给 Rust，要求 `needs_shape` 的模式才可能命中。

背景（实测）：`fx.Tracer` 不做形状传播，旧导出器所有节点 `shape: []`，而
`patterns/norm_like.json` 声明 `needs_shape: true` —— 也就是说归一化类角色在
**真实前向图**上永远匹配不上，不是「没写模式」，是「结构事实没交给 Rust」。

现在导出器在样例输入上跑一次 `ShapeProp`（顶层用调用方给的 `sample_args`，
子模块用上游已导出的 `tensor_meta` 造样例）。形状推不出来时保留空表并记
`shape_propagation` 延迟态，**不猜**（ATLAS.md §1.4 / 禁止项 5）。

证据边界：这里的模型是合成夹具，`synthetic-only`，不构成 real_evidence；
它只证明「形状这条结构事实接通了」，不声称任何角色已经由结构路线顶替。
"""
from __future__ import annotations

import json
import os
import subprocess

import unittest

import pytest

try:
    import torch
    import torch.nn as nn
except ImportError as exc:
    raise unittest.SkipTest("torch 未安装；结构形状用例跳过") from exc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ATLAS_BIN = os.environ.get("ATLAS_BIN") or os.path.join(ROOT, "target", "debug", "atlas")


def _wrap(schema: str, body: dict) -> dict:
    return {"kind": "inline", "value": {"schema": schema, "value": body}}


def _match(graph, shipped):
    request = {
        "operation": "structure.pattern.match",
        "inputs": {
            "graph": _wrap("atlas.model_graph/1", graph),
            "patterns": _wrap("atlas.pattern_set/1", {
                "schema": "atlas.pattern_set/1", "patterns": [], "shipped": shipped}),
        },
    }
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        req = os.path.join(tmp, "request.json")
        out = os.path.join(tmp, "annotation.json")
        with open(req, "w", encoding="utf-8") as handle:
            json.dump(request, handle, ensure_ascii=False)
        proc = subprocess.run([ATLAS_BIN, "component", "invoke", req, "--out", out],
                              cwd=ROOT, capture_output=True, text=True)
        assert os.path.exists(out), (proc.stdout + proc.stderr)[:600]
        doc = json.load(open(out, encoding="utf-8"))
    assert doc.get("status") == "ready", doc.get("issues")
    return (doc.get("output") or {}).get("value") or {}


class _Normed(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(8)
        self.proj = nn.Linear(8, 8)

    def forward(self, x):
        return self.proj(self.norm(x))


def test_exported_graph_carries_shape_facts():
    from external.producers.fx_graph_export import export_graph

    graph = export_graph(_Normed(), sample_args=(torch.zeros(1, 4, 8),))
    assert graph["missing"] == [], graph["missing"]
    assert all(node["shape"] for node in graph["nodes"]), "每个节点都必须带形状"
    normalize = [node for node in graph["nodes"] if node["kind"] == "normalize"]
    assert normalize, "LayerNorm 必须按原语 normalize 出现"
    assert normalize[0]["shape"] == [1, 4, 8]


def test_norm_like_matches_because_shape_is_present():
    from external.producers.fx_graph_export import export_graph

    graph = export_graph(_Normed(), sample_args=(torch.zeros(1, 4, 8),))
    value = _match(graph, ["norm_like"])
    hits = [item for item in value.get("annotations") or []
            if item.get("role") == "norm_like"]
    assert len(hits) == 1, value.get("annotations")
    assert hits[0]["pattern_id"] == "norm_like"


def test_shape_propagation_failure_is_missing_not_guessed():
    """trace 成功但形状推不出来 ⇒ 空形状 + 一条 shape_propagation 延迟态。"""
    from external.producers.fx_graph_export import export_graph

    class _NeedsLong(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(10, 4)

        def forward(self, ids):
            return self.embed(ids)

    # 样例给 float，embedding 要 long ⇒ 形状传播会失败，但追踪本身成功。
    graph = export_graph(_NeedsLong(), sample_args=(torch.zeros(1, 4, 8),))
    assert graph["nodes"], "追踪成功就必须保留数据流节点"
    missing = [item for item in graph["missing"] if item.get("what") == "shape_propagation"]
    assert missing, graph["missing"]
    for item in missing:
        for field in ("needs", "unlocks", "retained"):
            assert item.get(field), "延迟态必须携带三要素：%s" % item
    # 失败点不许编形状；失败之前**真实推出**的上游形状保留（那是事实，不是猜）。
    lookup = [node for node in graph["nodes"] if node["kind"] == "lookup"]
    assert lookup and all(not node["shape"] for node in lookup), lookup
    upstream = [node for node in graph["nodes"]
                if node["kind"] in ("constant", "parameter")]
    assert upstream and all(node["shape"] for node in upstream), upstream
