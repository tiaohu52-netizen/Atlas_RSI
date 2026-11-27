"""IR 生产者（模型前端）的结构导出测试 —— 设计 §2.5 / §5 阶段 4 的代码判据。

这里证明的是**识别不靠名字**：把同一套计算图换成完全不同的模块名，导出的数据流必须一样。
以前 Python 用 `q_proj / c_attn / gate_proj / layers.\\d+` 这类字面量认对象，
改名就等于「这个模型不存在」；现在名字只作为 `attrs.target` 里的溯源保留。
"""
from __future__ import annotations

import collections
import json
import os
import re
import subprocess
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except Exception:  # pragma: no cover - 环境没有 torch 就跳过（不是降级通过）
    HAVE_TORCH = False


def _kinds(module, sample):
    from external.producers.fx_graph_export import export_graph
    graph = export_graph(module, sample_args=(sample,))
    return collections.Counter(node["kind"] for node in graph["nodes"]), graph


@unittest.skipUnless(HAVE_TORCH, "需要 torch")
class StructuralGraphExportTest(unittest.TestCase):
    def test_renaming_modules_does_not_change_recognition(self):
        """同构、不同名 ⇒ 同一份数据流。名字不参与识别（PY-5 的正面证据）。"""
        class Canonical(nn.Module):
            def __init__(self, d=8):
                super().__init__()
                self.q_proj = nn.Linear(d, d)
                self.k_proj = nn.Linear(d, d)
                self.v_proj = nn.Linear(d, d)
                self.o_proj = nn.Linear(d, d)

            def forward(self, x):
                q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
                w = torch.softmax(q @ k.transpose(-1, -2) / (x.shape[-1] ** 0.5), dim=-1)
                return self.o_proj(w @ v)

        class Renamed(nn.Module):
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

        sample = torch.zeros(1, 4, 8)
        left, left_graph = _kinds(Canonical(), sample)
        right, right_graph = _kinds(Renamed(), sample)
        self.assertEqual(left, right, "改名后数据流变了，说明识别仍然依赖名字")
        # 注意力类结构确实从数据流里读得出来：三条缩并 + 一条 softmax。
        self.assertGreaterEqual(left["contract"], 3)
        self.assertEqual(left["softmax"], 1)
        self.assertTrue(all(node["id"] for node in right_graph["nodes"]))
        self.assertGreater(sum(len(n["inputs"]) for n in right_graph["nodes"]), 0)

    def test_normalization_is_a_kind_not_a_name(self):
        """LayerNorm 出现在图里就是 `normalize`，不需要有人写下 "LayerNorm" 这个词。"""
        class Block(nn.Module):
            def __init__(self, d=8):
                super().__init__()
                self.n = nn.LayerNorm(d)
                self.l = nn.Linear(d, d)

            def forward(self, x):
                return self.l(self.n(x)) + x

        kinds, _ = _kinds(Block(), torch.zeros(1, 4, 8))
        self.assertEqual(kinds["normalize"], 1)
        self.assertEqual(kinds["element_wise"], 1)   # 残差加

    def test_non_transformer_model_is_still_an_object(self):
        """判据 1：任意模型能进入。卷积链不匹配任何注意力模式，也必须导出成合法图。"""
        class ConvThing(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Conv2d(3, 4, 3)
                self.p = nn.AvgPool2d(2)
                self.r = nn.ReLU()

            def forward(self, x):
                return self.p(self.r(self.c(x)))

        kinds, graph = _kinds(ConvThing(), torch.zeros(1, 3, 8, 8))
        self.assertGreaterEqual(kinds["activation"], 1)
        self.assertGreaterEqual(kinds["contract"], 1)      # conv 也是缩并
        self.assertGreaterEqual(kinds["reduce"], 1)        # pooling
        self.assertEqual(graph["missing"], [])

    def test_untraceable_graph_records_missing_not_guesses(self):
        """追不动就记 missing（缺什么、为什么），不套模板也不归成 other 了事。"""
        class PythonFlow(nn.Module):
            def forward(self, x):
                width = int(x.shape[-1])           # 依赖具体值 → fx 追不动
                out = []
                for i in range(width):
                    out.append(x * (i + 1))
                return torch.stack(out)

        from external.producers.fx_graph_export import export_graph
        graph = export_graph(PythonFlow(), sample_args=(torch.zeros(1, 3),))
        if graph["nodes"]:                          # 能追出多少算多少，但必须报告缺什么
            self.assertTrue(any(item["what"] == "compute_graph" for item in graph["missing"]))
        else:
            self.assertTrue(graph["missing"])

    def test_producer_contains_no_architecture_vocabulary(self):
        """前端不认识任何架构名：源码里不得出现模块名/家族名字面量（PY-5）。"""
        path = os.path.join(ROOT, "external", "producers", "fx_graph_export.py")
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        # 只检查**代码行**（文档字符串里作为「以前怎样」的反面例子提到过这些词）。
        code = "\n".join(line for line in text.splitlines()
                         if not line.strip().startswith(("#", "*")))
        docstring_end = code.find('"""', code.find('"""') + 3)
        code = code[docstring_end + 3:]
        for token in ("q_proj", "k_proj", "v_proj", "o_proj", "c_attn", "gate_proj",
                      "up_proj", "down_proj", "self_attn", "llama", "qwen", "mistral"):
            self.assertNotIn(token, code, "前端出现架构名字面量 %r，识别就又靠名字了" % token)


@unittest.skipUnless(HAVE_TORCH, "需要 torch")
class ReproducibleGraphExportTest(unittest.TestCase):
    """同一份模型，两次导出的文档必须**逐字一致** —— 摘要要能当身份用。

    `attrs.target` 原来是 `str(node.target)`，对内置函数得到
    `<built-in method softmax of type object at 0x7f3d9306bec0>`：那个地址换一次进程就换一个值，
    于是整篇 `atlas.model_graph/1` 的内容摘要跟着变。实测表现为
    `work/ir_python_standard_20261101/structure_e2e/annotation.json` 的 `inputs.graph`
    每跑一次测试就 diff 一次 —— 同一份模型在 Atlas 里成了两个对象，跨运行比较一律
    `incomparable`，而「摘要 = 身份」是整条证据链的地基。
    """

    _SCRIPT = (
        "import hashlib, json, torch\n"
        "from torch import nn\n"
        "from external.producers.fx_graph_export import export_graph\n"
        "class M(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.a = nn.Linear(8, 8)\n"
        "    def forward(self, x):\n"
        "        w = torch.softmax(self.a(x), dim=-1)\n"
        "        return torch.stack([w, w.transpose(-1, -2)])\n"
        "g = export_graph(M(), sample_args=(torch.zeros(1, 4, 8),))\n"
        "print(json.dumps(g, sort_keys=True, default=str))\n"
    )

    def _export_in_fresh_process(self):
        proc = subprocess.run([sys.executable, "-c", self._SCRIPT], cwd=ROOT,
                              env=dict(os.environ, PYTHONPATH=ROOT),
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])
        return proc.stdout.strip()

    def test_two_processes_export_the_same_document(self):
        left, right = self._export_in_fresh_process(), self._export_in_fresh_process()
        self.assertEqual(json.loads(left), json.loads(right),
                         "同一份模型两次导出对不上：文档里有不可复算的值（进程地址）")

    def test_exported_document_carries_no_process_address(self):
        """直接钉住「文档里不得出现 ` at 0x…`」这条不变式，不等两次运行撞出来。"""
        from external.producers.fx_graph_export import export_graph

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(8, 8)

            def forward(self, x):
                w = torch.softmax(self.a(x), dim=-1)
                return torch.stack([w, w.transpose(-1, -2)])

        graph = export_graph(M(), sample_args=(torch.zeros(1, 4, 8),))
        text = json.dumps(graph, sort_keys=True, default=str)
        self.assertNotIn(" at 0x", text, "导出文档里留着进程地址，摘要因此不可复算")
        targets = {node["attrs"]["target"] for node in graph["nodes"]
                   if isinstance(node.get("attrs"), dict) and "target" in node["attrs"]}
        self.assertTrue(any("softmax" in item for item in targets),
                        "算子名被剥没了：溯源字段必须还认得出是 softmax，got=%r" % sorted(targets))


if __name__ == "__main__":
    unittest.main()
