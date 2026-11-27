"""延迟态三要素的可复算证据（ATLAS.md §1.4 / 设计 §2.5 第三条）。

用**真实值依赖控制流**的合成 MoE 模型触发 fx 追踪失败，钉住四件事：

* ``missing`` 点名「缺什么 / 补上能走到哪 / 已算出什么」，且内容是本次真实失败；
* 图为空时**不产生任何角色**（``structure.pattern.match`` 返回空标注，符合
  组件 ``non_authorities`` 的「不给未匹配子图分配角色」）；
* 追不出前向图时，参数与容器事实仍然保留（实测 parameters 非空）；
* 两次导出逐字一致，延迟态可复算。

证据边界：**synthetic-only**。这条 ``missing`` 不是结果，只是「要说清这个对象
还差什么」；它不构成 ``real_evidence``，也不代表 MoE 已由结构路线识别。
W4 的删除前置见 ``test_w4_structure_precondition.py``。
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ATLAS_BIN = os.environ.get("ATLAS_BIN") or os.path.join(ROOT, "target", "debug", "atlas")

try:
    import torch
    HAVE_TORCH = True
except Exception:  # pragma: no cover
    HAVE_TORCH = False


def _export_empty_graph():
    from atlas_runtime.synth import moe_toy
    from external.producers.fx_graph_export import export_graph
    return export_graph(moe_toy(), sample_args=(torch.zeros(1, 4, dtype=torch.long),))


def _wrap(schema: str, body: dict) -> dict:
    return {"kind": "inline", "value": {"schema": schema, "value": body}}


@unittest.skipUnless(HAVE_TORCH, "需要 torch")
class DeferredStateTest(unittest.TestCase):
    def setUp(self):
        if not os.path.exists(ATLAS_BIN):
            self.skipTest("需要 %s；先 cargo build --bin atlas" % ATLAS_BIN)

    def test_control_flow_failure_names_all_three_deferred_facts(self):
        graph = _export_empty_graph()
        computational = [item for item in graph["missing"]
                         if item.get("what") == "compute_graph"]
        self.assertTrue(computational, "追不动必须记 missing，不能静默略过")
        for item in computational:
            for field in ("needs", "unlocks", "retained"):
                self.assertTrue(item.get(field), "延迟态缺 %s：%s" % (field, item))
            self.assertIn("structure.pattern.match", item["unlocks"])
        self.assertTrue(
            any("control flow" in item["needs"] for item in computational),
            "至少一条延迟态必须点名本次真实失败，不能全是泛泛的占位话")
        # 已算出什么：参数事实保留；没有数据流节点，也没有角色
        self.assertEqual(graph["nodes"], [])
        self.assertTrue(graph.get("parameters"), "参数与容器事实必须保留")
        self.assertNotIn("roles", graph, "生产者不分配角色")

    def test_empty_graph_does_not_invent_roles(self):
        graph = _export_empty_graph()
        request = {
            "operation": "structure.pattern.match",
            "inputs": {
                "graph": _wrap("atlas.model_graph/1", graph),
                "patterns": _wrap("atlas.pattern_set/1", {
                    "schema": "atlas.pattern_set/1", "patterns": [],
                    "shipped": ["attention_like"],
                }),
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            req_path = os.path.join(tmp, "request.json")
            out_path = os.path.join(tmp, "annotation.json")
            with open(req_path, "w", encoding="utf-8") as handle:
                json.dump(request, handle, ensure_ascii=False)
            proc = subprocess.run([ATLAS_BIN, "component", "invoke", req_path,
                                   "--out", out_path],
                                  cwd=ROOT, capture_output=True, text=True)
            self.assertTrue(os.path.exists(out_path), proc.stdout + proc.stderr)
            doc = json.load(open(out_path, encoding="utf-8"))
        self.assertEqual(doc.get("status"), "ready")
        value = (doc.get("output") or {}).get("value") or {}
        self.assertEqual(value.get("annotations") or [], [],
                         "空图不得凭空给出角色（structure.non_authorities）")

    def test_deferred_state_is_reproducible(self):
        first = json.dumps(_export_empty_graph(), ensure_ascii=False, sort_keys=True)
        second = json.dumps(_export_empty_graph(), ensure_ascii=False, sort_keys=True)
        self.assertEqual(first, second, "延迟态也必须能当身份用：两次导出逐字一致")
