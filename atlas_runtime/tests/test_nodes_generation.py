#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_nodes_generation.py -- 生成会话（CPU / 纯 torch / 不依赖 transformers）

用一个手写玩具自回归模型（自带 ``generate`` 循环，不 import transformers）验证：

  G1  多步生成中**每一步**都收到事件（模块钩子事件 + token 事件）
  G2  token 计数正确（= 实际解码步数）
  G3  ``persist=True`` 时退出 ``with`` 不关闭钩子（可跨多次生成复用）
  G4  生成结束 ``close`` 后 hook 数为 0，之后前向不再产生事件
  G5  生成输出与未挂载时位级一致（观测零扰动）
  G6  模型不接受 ``observer``/``on_token`` 时也能工作（只是没有 token 事件）
  G7  ``observe_logits`` 摘要数值与手算一致，且不保留词表张量
"""
from __future__ import annotations

import math
import os
import sys
import unittest

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime.nodes import (  # noqa: E402
    CapturePolicy, GenerationSession, NodeSpec, ObservationEvent,
)
from atlas_runtime.nodes.sessions import _shape_of  # noqa: E402


class ToyLM(nn.Module):
    """极小自回归语言模型：embedding → 线性（按角色声明为 ``decoder``）→ lm_head。

    ``generate`` 自己写解码循环：贪心；若给了 ``observer`` 就逐 token 回调，
    给出 ``on_token`` 就逐 token 调回调（两种约定都支持）。
    """

    def __init__(self, vocab: int = 11, dim: int = 6):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.decoder = nn.Linear(dim, dim, bias=False)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids):
        h = self.embed(input_ids)
        h = torch.tanh(self.decoder(h))
        return self.lm_head(h)

    def generate(self, input_ids, max_new_tokens: int = 3, observer=None, on_token=None):
        """贪心解码；返回 {"sequences": 张量, "scores": [逐步 logits 摘要]}。"""
        seq = input_ids
        scores = []
        for step in range(int(max_new_tokens)):
            logits = self.forward(seq)[:, -1, :]
            scores.append(logits.detach().clone())
            token = int(torch.argmax(logits, dim=-1)[0])
            seq = torch.cat([seq, torch.tensor([[token]])], dim=1)
            if observer is not None:
                observer.observe_token(token, logits=logits, index=step + 1)
            elif on_token is not None:
                on_token(token)
        return {"sequences": seq, "scores": scores}


class ToyLmNoHooks(ToyLM):
    """``generate`` 不接受 observer 参数：用来验证会话不强行注入。"""

    def generate(self, input_ids, max_new_tokens: int = 3):
        return super().generate(input_ids, max_new_tokens=max_new_tokens)


def _specs():
    return [
        NodeSpec("dec", "decoder", capture=CapturePolicy.STATS_ONLY),
        NodeSpec("head", "lm_head", port="input"),
    ]


def _fresh(vocab: int = 11, dim: int = 6):
    torch.manual_seed(11)
    model = ToyLM(vocab=vocab, dim=dim)
    manifest = {"roles": {"decoder": ["decoder"], "lm_head": ["lm_head"]}}
    return model, manifest


class GenerationSessionTests(unittest.TestCase):
    def test_every_step_delivers_events_and_token_count(self):
        model, manifest = _fresh()
        events = []
        session = GenerationSession(model, manifest, _specs(), callback=events.append)
        out = session.generate(input_ids=torch.tensor([[1, 2, 3]]), max_new_tokens=4)
        hook_events = [e for e in events if isinstance(e, ObservationEvent)]
        token_events = [e for e in events if isinstance(e, dict) and e.get("event") == "token"]
        self.assertEqual(len(out["sequences"][0]) - 3, 4)
        self.assertEqual(len(hook_events), 4 * 2, "每步每个节点各一条事件")
        self.assertEqual(len(token_events), 4, "每步一条 token 事件")
        self.assertEqual(session.tokens, 4)
        self.assertEqual([e["index"] for e in token_events], [1, 2, 3, 4])
        self.assertEqual({e.node_id for e in hook_events}, {"dec", "head"})
        self.assertEqual(session.logits is None, False)
        self.assertEqual(len(session.logits), 4)
        session.close()
        self.assertEqual(session.hook_count, 0)

    def test_persist_true_keeps_hooks_across_runs(self):
        model, manifest = _fresh()
        events = []
        session = GenerationSession(model, manifest, _specs(), callback=events.append,
                                    persist=True)
        with session:
            session.generate(input_ids=torch.tensor([[1, 2]]), max_new_tokens=2)
            hooks_inside = session.hook_count
            self.assertGreater(hooks_inside, 0)
        self.assertGreater(session.hook_count, 0, "persist=True 退出 with 不应关闭钩子")
        self.assertFalse(session.closed)
        # 第二次复用：同一个会话再生成一轮，钩子没有重复挂载。
        with session:
            session.generate(input_ids=torch.tensor([[3, 4]]), max_new_tokens=2)
            self.assertEqual(session.hook_count, hooks_inside)
        token_events = [e for e in events if isinstance(e, dict) and e.get("event") == "token"]
        self.assertEqual(len(token_events), 4)
        session.close()
        self.assertEqual(session.hook_count, 0)
        self.assertTrue(session.closed)

    def test_persist_false_closes_after_generate(self):
        model, manifest = _fresh()
        session = GenerationSession(model, manifest, _specs())
        session.generate(input_ids=torch.tensor([[1]]), max_new_tokens=2)
        self.assertEqual(session.hook_count, 0)
        # 关闭之后再前向：不应有事件（callback 为空也不抛）。
        model(torch.tensor([[1, 2]]))

    def test_close_leaves_zero_hooks_and_no_further_events(self):
        model, manifest = _fresh()
        events = []
        session = GenerationSession(model, manifest, _specs(), callback=events.append)
        session.__enter__()
        session.generate(input_ids=torch.tensor([[1]]), max_new_tokens=1)
        before = len(events)
        self.assertGreater(before, 0)
        session.close()
        self.assertEqual(session.hook_count, 0)
        self.assertEqual(len(model.decoder._forward_hooks), 0)
        self.assertEqual(len(model.lm_head._forward_pre_hooks)
                         + len(model.lm_head._forward_hooks), 0)
        model(torch.tensor([[5, 6]]))
        self.assertEqual(len(events), before, "close 之后仍产生事件")

    def test_generation_is_bitwise_identical_when_observed(self):
        model, manifest = _fresh()
        prompt = torch.tensor([[1, 2, 3]])
        with torch.no_grad():
            expected = model.generate(input_ids=prompt.clone(), max_new_tokens=5)["sequences"]
        session = GenerationSession(model, manifest, _specs(), persist=True)
        session.__enter__()
        with torch.no_grad():
            got = model.generate(input_ids=prompt.clone(), max_new_tokens=5)["sequences"]
        session.close()
        self.assertTrue(torch.equal(expected, got))

    def test_model_without_observer_support_still_works(self):
        torch.manual_seed(12)
        model = ToyLmNoHooks()
        events = []
        session = GenerationSession(model, {"roles": {"decoder": ["decoder"]}},
                                    [NodeSpec("dec", "decoder")], callback=events.append)
        out = session.generate(input_ids=torch.tensor([[1, 2]]), max_new_tokens=3)
        session.close()
        self.assertEqual(len(out["sequences"][0]), 5)
        self.assertTrue(events, "没有 token 事件时模块钩子事件仍应到达")
        self.assertEqual(session.tokens, 0, "模型不支持回调时不应编造 token 计数")

    def test_observe_logits_matches_manual(self):
        torch.manual_seed(13)
        model = ToyLM(vocab=5, dim=4)
        session = GenerationSession(model, {"roles": {"decoder": ["decoder"]}},
                                    [NodeSpec("dec", "decoder")])
        logits = torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0]]])
        summary = session.observe_logits(logits)
        scores = logits.float()
        probs = torch.softmax(scores, dim=-1)
        log_probs = torch.log_softmax(scores, dim=-1)
        entropy = float(-(probs * log_probs).sum(dim=-1).mean())
        self.assertAlmostEqual(summary["entropy"], entropy, places=6)
        # top_margin 需要排序/名次内核；公式库没有 ⇒ 如实 None + missing，不在 Python 里代算。
        self.assertIsNone(summary["top_margin"])
        self.assertTrue(any(g.get("quantity") == "top_margin" for g in summary["missing"]))
        nll = session.observe_logits(logits, torch.tensor([[2]]))["nll"]
        self.assertAlmostEqual(nll, float(-log_probs[0, 0, 2]), places=6)
        session.close()

    def test_observe_token_logits_summary_is_serializable(self):
        model, manifest = _fresh()
        events = []
        session = GenerationSession(model, manifest, _specs(), callback=events.append)
        session.generate(input_ids=torch.tensor([[1, 2]]), max_new_tokens=2)
        session.close()
        tokens = [e for e in events if isinstance(e, dict) and e.get("event") == "token"]
        self.assertEqual(len(tokens), 2)
        self.assertTrue(all(isinstance(t.get("summary"), dict) for t in tokens))
        self.assertTrue(all(math.isfinite(t["summary"]["entropy"]) for t in tokens))
        self.assertTrue(all(math.isfinite(t["summary"]["nll"]) for t in tokens))
        self.assertTrue(all(t["summary"]["nll"] >= 0 for t in tokens))

    def test_tokens_counter_reset_between_sessions(self):
        model, manifest = _fresh()
        a = GenerationSession(model, manifest, _specs())
        a.generate(input_ids=torch.tensor([[1]]), max_new_tokens=2)
        a.close()
        b = GenerationSession(model, manifest, _specs())
        b.generate(input_ids=torch.tensor([[1]]), max_new_tokens=3)
        b.close()
        self.assertEqual((a.tokens, b.tokens), (2, 3))


class SessionHelperTests(unittest.TestCase):
    def test_shape_of(self):
        self.assertEqual(_shape_of(torch.zeros(2, 3)), [2, 3])
        self.assertEqual(_shape_of([1, 2, 3]), "list")


if __name__ == "__main__":
    unittest.main(verbosity=2)
