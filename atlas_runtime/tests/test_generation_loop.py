#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真实贪心循环 / 统一 GenerationResult 的回归测试（CPU，纯 torch）。

覆盖：

  L1  prefill 只一次，decode 每步只送新 token（past 长度严格递增）
  L2  cache 长度与 prefill_len + step 对账，token 事件带 cache 字段
  L3  与“每步全前缀重算”的参考贪心 sequences 逐位一致
  L4  模型不接受 cache 时显式回退（supported=False + reason），不冒充 KV-cache
  L5  GenerationSession 走循环、close 后 hook_count=0，异常路径也移除钩子
  L6  model.generate 接受 observer 时仍走原路径，但返回统一形状
"""
from __future__ import annotations

import os
import sys
import types
import unittest

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime.nodes import CapturePolicy, GenerationSession, NodeSpec, ObservationEvent  # noqa: E402
from atlas_runtime.nodes.generation import (  # noqa: E402
    GenerationResult, cache_length, looks_like_causal_lm, run_greedy_generation,
)


class FakeCache:
    """模仿 HF ``DynamicCache`` 的最小缓存：只保存可加的隐状态和长度。"""

    def __init__(self, state: torch.Tensor, length: int):
        self.state = state
        self._length = int(length)

    def get_seq_length(self) -> int:
        return self._length


class FakeHFOutput:
    def __init__(self, logits: torch.Tensor, past_key_values):
        self.logits = logits
        self.past_key_values = past_key_values


class FakeHFModel(nn.Module):
    """标准 HF 形状的极小 causal LM（logits 是前缀 embedding 的和）。

    这样“带 cache 的逐步解码”和“每步全前缀重算”在数学上必须给出同一结果，
    任何把前缀漏掉或重跑前缀的偷懒都会在 sequences / 调用记录上暴露。
    """

    def __init__(self, vocab: int = 13, dim: int = 6, supports_cache: bool = True):
        super().__init__()
        torch.manual_seed(7)
        self.config = types.SimpleNamespace(vocab_size=vocab, hidden_size=dim)
        self.embed = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.supports_cache = supports_cache
        self.calls = []
        self.fail_on_call = None

    def forward(self, input_ids, past_key_values=None, use_cache=False,
                attention_mask=None):
        past_len = None if past_key_values is None else past_key_values.get_seq_length()
        self.calls.append({"input_len": int(input_ids.shape[1]), "past_len": past_len})
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("fake forward failure")
        h = self.embed(input_ids)
        if past_key_values is not None:
            h = h + past_key_values.state.unsqueeze(1)
        cumulative = torch.cumsum(h, dim=1)
        logits = self.head(cumulative)
        past = None
        if use_cache and self.supports_cache:
            past = FakeCache(cumulative[:, -1, :].detach(),
                             (past_len or 0) + int(input_ids.shape[1]))
        return FakeHFOutput(logits, past)


class FakeNoKwargModel(FakeHFModel):
    """forward 完全不接受 cache 参数（旧式玩具模型）。"""

    def forward(self, input_ids):
        return super().forward(input_ids, use_cache=False)


class ObserverGenerateLM(nn.Module):
    """自带 generate 循环、显式接受 observer 的模型（兼容路径）。"""

    def __init__(self, vocab: int = 9, dim: int = 4):
        super().__init__()
        torch.manual_seed(3)
        self.config = types.SimpleNamespace(vocab_size=vocab)
        self.embed = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids):
        return self.head(torch.tanh(self.embed(input_ids)))

    def generate(self, input_ids, max_new_tokens: int = 1, observer=None):
        seq = input_ids
        for step in range(int(max_new_tokens)):
            logits = self.forward(seq)[:, -1, :]
            token = int(torch.argmax(logits, dim=-1)[0])
            seq = torch.cat([seq, torch.tensor([[token]])], dim=1)
            if observer is not None:
                observer.observe_token(token, logits=logits, index=step + 1)
        return {"sequences": seq}


class Recorder:
    def __init__(self):
        self.calls = []

    def observe_token(self, token, *, logits=None, index=None,
                      cache_position=None, cache_len=None, phase=None):
        self.calls.append({"token": int(token), "index": index,
                           "cache_position": cache_position,
                           "cache_len": cache_len, "phase": phase,
                           "logits_shape": tuple(logits.shape) if logits is not None else None})


def reference_greedy(model, prompt: torch.Tensor, max_new: int,
                     eos_token_id=None) -> torch.Tensor:
    """每步重跑完整前缀的参考贪心（测试参照，不参与实现）。"""
    seq = prompt.clone()
    with torch.no_grad():
        for _ in range(int(max_new)):
            logits = model(input_ids=seq, use_cache=False).logits[:, -1, :]
            token = logits.argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, token], dim=1)
            if eos_token_id is not None and int(token[0, 0]) == int(eos_token_id):
                break
    return seq


class GreedyLoopTests(unittest.TestCase):
    def test_nested_text_config_for_a_decoder_with_a_generation_head(self):
        model = FakeHFModel()
        model.can_generate = lambda: True
        model.get_output_embeddings = lambda: model.head
        for config in ({"text_config": {"vocab_size": 13}},
                       types.SimpleNamespace(text_config=types.SimpleNamespace(vocab_size=13))):
            model.config = config
            self.assertTrue(looks_like_causal_lm(model))
        model.config = {"text_config": {"vocab_size": 13}, "is_encoder_decoder": True}
        self.assertFalse(looks_like_causal_lm(model))
        model.config = {"text_config": {"vocab_size": 13}}
        model.can_generate = lambda: False
        self.assertFalse(looks_like_causal_lm(model))

    def setUp(self):
        self.prompt = torch.tensor([[1, 2, 3, 4]])

    def test_prefill_once_decode_steps_and_cache_growth(self):
        model = FakeHFModel()
        recorder = Recorder()
        with torch.no_grad():
            result = run_greedy_generation(model, self.prompt, 4, observer=recorder,
                                           keep_scores=True)
        self.assertIsInstance(result, GenerationResult)
        self.assertEqual(len(model.calls), 4, "prefill + 3 次 decode")
        self.assertEqual(model.calls[0]["input_len"], 4)
        self.assertIsNone(model.calls[0]["past_len"])
        self.assertEqual([c["input_len"] for c in model.calls[1:]], [1, 1, 1])
        self.assertEqual([c["past_len"] for c in model.calls[1:]], [4, 5, 6])
        self.assertTrue(result.cache["supported"])
        self.assertEqual(result.cache["source"], "kv_cache")
        self.assertEqual(result.cache["prefill_len"], 4)
        self.assertEqual(result.cache["decode_steps"], 3)
        self.assertEqual(result.cache["final_len"], 7)
        self.assertEqual(result.cache["lengths"], [4, 5, 6, 7])
        self.assertEqual(result.cache["positions"], [4, 5, 6, 7])
        self.assertIs(result.cache["consistent"], True)
        self.assertEqual([p["phase"] for p in result.phase], ["prefill", "decode", "decode", "decode"])
        self.assertEqual([e["index"] for e in result.token_events], [1, 2, 3, 4])
        self.assertEqual([e["cache_len"] for e in result.token_events], [4, 5, 6, 7])
        self.assertEqual(len(result.scores), 4)
        self.assertIsInstance(result.scores[0], torch.Tensor)
        # 与全前缀参考逐位一致
        expected = reference_greedy(model, self.prompt, 4)
        self.assertTrue(torch.equal(result.sequences, expected))
        # observer 每步都收到 token + logits + cache 对账字段
        self.assertEqual([c["token"] for c in recorder.calls],
                         [int(v) for v in expected[0, 4:].tolist()])
        self.assertEqual([c["cache_len"] for c in recorder.calls], [4, 5, 6, 7])
        self.assertEqual([c["phase"] for c in recorder.calls],
                         ["prefill", "decode", "decode", "decode"])
        self.assertTrue(all(c["logits_shape"] == (1, 13) for c in recorder.calls))

    def test_scores_are_bounded(self):
        model = FakeHFModel()
        with torch.no_grad():
            result = run_greedy_generation(model, self.prompt, 6, keep_scores=True,
                                           max_stored_scores=3)
        self.assertEqual(len(result.scores), 3)
        self.assertEqual(result.metadata["scores_dropped"], 3)
        with torch.no_grad():
            no_scores = run_greedy_generation(FakeHFModel(), self.prompt, 3,
                                              keep_scores=False)
        self.assertIsNone(no_scores.scores)

    def test_no_cache_model_falls_back_explicitly(self):
        model = FakeHFModel(supports_cache=False)
        with torch.no_grad():
            result = run_greedy_generation(model, self.prompt, 4)
        self.assertFalse(result.cache["supported"])
        self.assertEqual(result.cache["source"], "full_prefix_recompute")
        self.assertIn("past_key_values", result.cache["reason"])
        self.assertIsNone(result.cache["final_len"])
        self.assertEqual(result.cache["lengths"], [None, None, None, None])
        self.assertEqual([c["input_len"] for c in model.calls], [4, 5, 6, 7])
        self.assertEqual(result.metadata["full_prefix_recompute_calls"], 3)
        self.assertEqual(result.metadata["decode_calls"], 0)
        # 回退后必须仍然与全前缀参考一致
        self.assertTrue(torch.equal(result.sequences,
                                    reference_greedy(model, self.prompt, 4)))

    def test_forward_without_cache_kwargs_is_honest(self):
        model = FakeNoKwargModel()
        with torch.no_grad():
            result = run_greedy_generation(model, self.prompt, 3)
        self.assertFalse(result.cache["supported"])
        self.assertIn("does not accept", result.cache["reason"])
        self.assertEqual([c["input_len"] for c in model.calls], [4, 5, 6])
        self.assertEqual(len(result.cache["lengths"]), 3)

    def test_use_cache_false_is_explicit(self):
        model = FakeHFModel()
        with torch.no_grad():
            result = run_greedy_generation(model, self.prompt, 2, use_cache=False)
        self.assertFalse(result.cache["supported"])
        self.assertIn("use_cache=False", result.cache["reason"])
        self.assertEqual(result.metadata["full_prefix_recompute_calls"], 1)
        # 两次前向都是完整前缀（4, 5），不存在“只送新 token”的假 cache
        self.assertEqual([c["input_len"] for c in model.calls], [4, 5])

    def test_eos_stops_before_an_extra_decode(self):
        model = FakeHFModel()
        with torch.no_grad():
            first = run_greedy_generation(model, self.prompt, 1)
        eos = int(first.sequences[0, -1])
        with torch.no_grad():
            result = run_greedy_generation(model, self.prompt, 4, eos_token_id=eos)
        self.assertEqual(result.sequences.shape[1], 5)
        self.assertEqual(result.cache["decode_steps"], 0)
        self.assertEqual(result.cache["final_len"], 4)
        self.assertEqual(len(model.calls), 2, "新模型上只有 prefill 一次")

    def test_cache_length_of_legacy_tuple(self):
        key = torch.zeros(1, 2, 6, 3)
        value = torch.zeros(1, 2, 6, 3)
        self.assertEqual(cache_length(((key, value),)), 6)
        self.assertIsNone(cache_length(None))


class SessionLoopTests(unittest.TestCase):
    def test_session_uses_loop_and_closes_hooks(self):
        model = FakeHFModel()
        events = []
        session = GenerationSession(model, {}, [NodeSpec("head", "head",
                                                         capture=CapturePolicy.STATS_ONLY)],
                                    callback=events.append)
        result = session.generate(input_ids=torch.tensor([[1, 2, 3]]), max_new_tokens=3)
        self.assertIsInstance(result, GenerationResult)
        self.assertTrue(result.cache["supported"])
        self.assertEqual(result.cache["decode_steps"], 2)
        self.assertEqual(session.hook_count, 0)
        self.assertEqual(session.tokens, 3)
        self.assertIs(session.last_result, result)
        self.assertEqual(session.cache["final_len"], 5)
        token_events = [e for e in events
                        if isinstance(e, dict) and e.get("event") == "token"]
        self.assertEqual(len(token_events), 3)
        self.assertEqual([e["cache_len"] for e in token_events], [3, 4, 5])
        self.assertTrue(any(isinstance(e, ObservationEvent) for e in events))

    def test_exception_removes_hooks_even_with_persist(self):
        model = FakeHFModel()
        model.fail_on_call = 2
        session = GenerationSession(model, {}, [NodeSpec("head", "head")],
                                    persist=True)
        with self.assertRaisesRegex(RuntimeError, "fake forward failure"):
            session.generate(input_ids=torch.tensor([[1, 2]]), max_new_tokens=3)
        self.assertEqual(session.hook_count, 0)
        self.assertTrue(session.closed)

    def test_duck_generate_is_wrapped_into_same_result_shape(self):
        model = ObserverGenerateLM()
        events = []
        session = GenerationSession(model, {"roles": {"lm_head": ["head"]}},
                                    [NodeSpec("head", "head", port="input")],
                                    callback=events.append)
        result = session.generate(input_ids=torch.tensor([[1, 2]]), max_new_tokens=3)
        self.assertIsInstance(result, GenerationResult)
        self.assertEqual(result.sequences.shape[1], 5)
        self.assertEqual(len(result.token_events), 3)
        self.assertEqual([e["index"] for e in result.token_events], [1, 2, 3])
        self.assertFalse(result.cache["supported"])
        self.assertIn("opaque", result.cache["reason"])
        self.assertEqual(result.phase, [])
        # 既有调用方的两种取法都仍然可用
        self.assertTrue(torch.equal(result["sequences"], result.sequences))
        self.assertTrue(torch.equal(result[:, 2:], result.sequences[:, 2:]))
        self.assertEqual(session.hook_count, 0)
        self.assertTrue(any(isinstance(e, ObservationEvent) for e in events))


if __name__ == "__main__":
    unittest.main(verbosity=2)
