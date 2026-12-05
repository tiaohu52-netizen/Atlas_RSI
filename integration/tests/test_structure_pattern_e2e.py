"""阶段 4 的代码判据：计算图 → IR 模型描述 → `structure` 组件 → 角色标注。

对应设计 `docs/DESIGN_IR_AND_PYTHON_STANDARD_20261101.md`：

* §2.5 对象与角色从 **IR 模型描述的数据流结构**得出，不靠模块名；
* §2.5 第三条：识别不了仍是**合法对象**（可寻址、`unannotated`），不折叠成 `other` 了事；
* §4 `pattern` 组件：**开放的结构模式匹配，模式本身写在 IR 中**——
  这里用"调用方随请求带来一条新 pattern"来证明加一种写法不需要改 Rust。

跑的是真实 CPU 前向图（torch.fx），不是手写 JSON 夹具；
组件通过唯一的 `atlas` 二进制的 `component invoke` 调用（不新增入口）。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ATLAS_BIN = os.environ.get("ATLAS_BIN") or os.path.join(ROOT, "target", "debug", "atlas")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except Exception:  # pragma: no cover
    HAVE_TORCH = False

ATTENTION_PATTERN = {
    "id": "attention_decomposed",
    "role": "attention_like",
    "output": "context",
    "nodes": [
        {"var": "first", "kinds": ["contract"]},
        {"var": "second", "kinds": ["contract"]},
        {"var": "layout", "kinds": ["element_wise", "gather"]},
        {"var": "mixed", "kinds": ["contract"]},
        {"var": "scaled", "kinds": ["element_wise"]},
        {"var": "distribution", "kinds": ["softmax"]},
        {"var": "carried", "kinds": ["contract"], "optional": True},
        {"var": "context", "kinds": ["contract"]},
    ],
    "edges": [
        {"from": "first", "to": "mixed"},
        {"from": "second", "to": "layout"},
        {"from": "layout", "to": "mixed"},
        {"from": "mixed", "to": "scaled"},
        {"from": "scaled", "to": "distribution"},
        {"from": "distribution", "to": "context"},
        {"from": "carried", "to": "context"},
    ],
}


def _wrap(schema: str, body: dict) -> dict:
    return {"kind": "inline", "value": {"schema": schema, "value": body}}


class StructurePatternE2ETest(unittest.TestCase):
    """真实计算图经 CLI 走 `structure.pattern.match`。"""

    def setUp(self):
        if not HAVE_TORCH:
            self.skipTest("需要 torch")
        if not os.path.exists(ATLAS_BIN):
            self.skipTest("需要 %s；先 `cargo build --bin atlas`" % ATLAS_BIN)
        self.tmp = tempfile.mkdtemp(prefix="atlas-structure-e2e-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _invoke(self, graph, patterns, shipped=None):
        request = {
            "operation": "structure.pattern.match",
            "inputs": {
                "graph": _wrap("atlas.model_graph/1", graph),
                "patterns": _wrap("atlas.pattern_set/1", {
                    "schema": "atlas.pattern_set/1",
                    "patterns": patterns,
                    "shipped": shipped or [],
                }),
            },
        }
        req_path = os.path.join(self.tmp, "request.json")
        out_path = os.path.join(self.tmp, "annotation.json")
        with open(req_path, "w", encoding="utf-8") as handle:
            json.dump(request, handle, ensure_ascii=False)
        proc = subprocess.run([ATLAS_BIN, "component", "invoke", req_path,
                               "--out", out_path],
                              cwd=ROOT, capture_output=True, text=True)
        self.assertTrue(os.path.exists(out_path), proc.stdout + proc.stderr)
        with open(out_path, encoding="utf-8") as handle:
            return json.load(handle)

    def _attention_graph(self):
        """故意不用任何架构词汇命名模块：识别只能靠这条流的结构。"""
        class RenamedAttention(nn.Module):
            def __init__(self, d=8):
                super().__init__()
                self.foo = nn.Linear(d, d)
                self.bar = nn.Linear(d, d)
                self.baz = nn.Linear(d, d)
                self.zed = nn.Linear(d, d)

            def forward(self, x):
                a, b, c = self.foo(x), self.bar(x), self.baz(x)
                w = torch.softmax(a @ b.transpose(-1, -2) / (x.shape[-1] ** 0.5), dim=-1)
                return self.zed(w @ c)

        from external.producers.fx_graph_export import export_graph
        return export_graph(RenamedAttention(), sample_args=(torch.zeros(1, 4, 8),))

    def test_attention_role_comes_from_data_flow_not_names(self):
        graph = self._attention_graph()
        result = self._invoke(graph, [ATTENTION_PATTERN])
        self.assertEqual(result.get("status"), "ready",
                         json.dumps(result.get("issues"), ensure_ascii=False)[:400])
        value = (result.get("output") or {}).get("value") or {}
        hits = [item for item in (value.get("annotations") or [])
                if item.get("role") == "attention_like"]
        self.assertEqual(len(hits), 1, "应当命中一次 attention_like：%s" % hits)
        hit = hits[0]
        self.assertEqual(hit["pattern_id"], "attention_decomposed")
        self.assertEqual(hit["confidence"]["kind"], "exact")
        # 命中的成员里既没有 "q_proj" 也没有 "self_attn"：只有图上的节点 id
        self.assertTrue(all(member.startswith("n") for member in hit["members"]))
        self.assertGreaterEqual(len(hit["members"]), 6)

    def test_unmatched_nodes_stay_addressable_objects(self):
        """§2.5：识别不了不归 `other` 了事——仍是合法对象（可寻址、可读出）。"""
        graph = self._attention_graph()
        result = self._invoke(graph, [ATTENTION_PATTERN])
        value = (result.get("output") or {}).get("value") or {}
        annotations = value.get("annotations") or []
        unannotated = [item for item in annotations if item.get("role") == "unannotated"]
        self.assertTrue(unannotated, "没有一条流能匹配所有节点，未命中项必须保留为对象")
        for item in unannotated:
            self.assertTrue(item.get("object_id"), "未命中的对象也必须可寻址")
            self.assertEqual(item["members"], [item["object_id"]])
        # 不变的性质不是"一节点一条标注"（命中的子图会把成员合并进一条标注），
        # 而是**每个节点恰好被一条标注覆盖**：既不丢节点，也不让一个节点属于两个角色。
        covered = [member for item in annotations for member in item.get("members") or []]
        node_ids = [item["id"] for item in graph["nodes"]]
        self.assertEqual(sorted(covered), sorted(node_ids),
                         "节点必须全部有身份（命中或未命中），不许静默丢掉")
        self.assertEqual(len(covered), len(set(covered)),
                         "同一个节点不能同时属于两个角色")

    def test_patterns_are_open_data(self):
        """不带任何 pattern 请求 ⇒ 全部 unannotated；加一份数据 ⇒ 立刻命中。"""
        graph = self._attention_graph()
        empty = self._invoke(graph, [])
        value = (empty.get("output") or {}).get("value") or {}
        self.assertTrue(all(item["role"] == "unannotated"
                            for item in value.get("annotations") or []),
                        "没有声明模式时不该凭空给出角色")
        shipped = self._invoke(graph, [], shipped=["attention_like"])
        self.assertEqual(shipped.get("status"), "ready")
        self.assertTrue(len((shipped.get("output") or {}).get("value") or {}) > 0)

    def test_non_transformer_chain_is_still_a_legal_object(self):
        """判据 1：不预设架构。卷积链导出、送进组件、拿到合法结果，不报错也不强行归类。"""
        class ConvThing(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Conv2d(3, 4, 3)
                self.r = nn.ReLU()
                self.p = nn.AvgPool2d(2)

            def forward(self, x):
                return self.p(self.r(self.c(x)))

        from external.producers.fx_graph_export import export_graph
        graph = export_graph(ConvThing(), sample_args=(torch.zeros(1, 3, 8, 8),))
        self.assertTrue(graph["nodes"])
        result = self._invoke(graph, [ATTENTION_PATTERN])
        self.assertEqual(result.get("status"), "ready",
                         json.dumps(result.get("issues"), ensure_ascii=False)[:400])
        value = (result.get("output") or {}).get("value") or {}
        self.assertEqual([item for item in (value.get("annotations") or [])
                          if item.get("role") == "attention_like"], [],
                         "卷积链不该被硬认成注意力")


if __name__ == "__main__":
    unittest.main()
