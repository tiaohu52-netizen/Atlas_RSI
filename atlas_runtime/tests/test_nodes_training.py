#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_nodes_training.py -- 训练会话 + 聚合器（CPU / 纯 torch / 无 transformers）

覆盖：

  T1  ``before_forward / after_forward / after_backward / after_step`` 的顺序
  T2  梯度摘要数值与 torch 手算一致（小张量逐位 / 高精度比较）
  T3  ``close`` 后不残留 hook
  T4  ``aggregate.py`` 输出字段齐全（与 Rust ``atlas.observation/1`` 对齐）
  T5  未知状态不被折叠（→ ``needs_backend``，原因保留原文）
  T6  missing / dropped 如实表达，不补 0
  T7  同一 (node, op, level, port, kind) 合并；状态取最坏；计数累加
  T8  端到端：训练会话事件 → 聚合 → JSON 可序列化
  T9  level / kind 归一到 Rust 词表；不可序列化值记 dropped
"""
from __future__ import annotations

import json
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
    Aggregator, NodeSpec, ObservationEvent, Phase, StreamingObserver, TrainingSession,
    aggregate_events,
)
from atlas_runtime.nodes.aggregate import SCHEMA, STATUS_ORDER  # noqa: E402


# ---------------------------------------------------------------------- 玩具模型
class ToyNet(nn.Module):
    """两层线性 + 均方误差：梯度可手算，足够验证摘要口径。"""

    def __init__(self, dim: int = 3):
        super().__init__()
        self.hidden = nn.Linear(dim, dim, bias=True)
        self.out = nn.Linear(dim, 1, bias=False)

    def forward(self, x, target):
        h = torch.tanh(self.hidden(x))
        pred = self.out(h)
        loss = ((pred - target) ** 2).mean()
        return {"loss": loss, "pred": pred}


class _Recorder:
    """外部 observer：记录会话生命周期回调的顺序。"""

    def __init__(self, log):
        self.log = log

    def before_forward(self, step, batch):
        self.log.append(("observer.before_forward", step))

    def after_forward(self, step, output):
        self.log.append(("observer.after_forward", step))

    def after_backward(self, step):
        self.log.append(("observer.after_backward", step))

    def after_optimizer_step(self, step):
        self.log.append(("observer.after_step", step))

    def close(self):
        self.log.append(("observer.close", None))


def _batch(seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(4, 3, generator=generator)
    target = torch.randn(4, 1, generator=generator)
    return x, target


# ====================================================================== T1
class TrainingOrderTests(unittest.TestCase):
    def test_lifecycle_order(self):
        torch.manual_seed(3)
        model = ToyNet()
        log = []
        session = TrainingSession(model, callback=lambda e: log.append(
            (e.get("event"), e.get("step")) if isinstance(e, dict)
            else ("node:" + e.node_id, e.sequence)),
            observer=_Recorder(log),
            specs=[NodeSpec("hidden", "hidden")],
            manifest={"roles": {"hidden": ["hidden"]}})
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        session.__enter__()
        x, target = _batch()
        session.before_forward(x)                 # 1
        out = model(x, target)                    # 2 —— 模块钩子事件在 forward 中产生
        session.after_forward(out)                # 3
        out["loss"].backward()                    # 4
        session.after_backward()                  # 5
        optimizer.step()                          # 6
        session.after_step()                      # 7
        session.close()                           # 8

        events = [entry for entry in log if entry[0] != "observer.close"]
        names = [name for name, _ in events]
        expected = [
            "observer.before_forward", "before_forward",
            "node:hidden",
            "training_loss", "after_forward", "observer.after_forward",
            "gradient_summary", "after_backward", "observer.after_backward",
            "observer.after_step", "after_step",
        ]
        self.assertEqual(names, expected)
        self.assertEqual(session.step, 1)
        self.assertEqual(session.last_loss, float(out["loss"].detach()))
        self.assertEqual(log[-1], ("observer.close", None), "close 必须通知外部 observer")

    def test_two_steps_increment(self):
        torch.manual_seed(4)
        model = ToyNet()
        steps = []

        def callback(event):
            if isinstance(event, dict) and event.get("event") == "after_step":
                steps.append(event["step"])

        session = TrainingSession(model, callback=callback)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        session.__enter__()
        for i in range(2):
            x, target = _batch(i)
            session.before_forward(x)
            out = model(x, target)
            session.after_forward(out)
            out["loss"].backward()
            session.after_backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            session.after_step()
        session.close()
        self.assertEqual(steps, [0, 1])
        self.assertEqual(session.gradients.total()["n"], 2)


# ====================================================================== T2
class GradientSummaryTests(unittest.TestCase):
    def test_gradient_summary_matches_manual(self):
        model = ToyNet(dim=3)
        # 手写小梯度：逐元素精确可算，避免前向路径带来的误差。
        torch.manual_seed(5)
        for parameter in model.parameters():
            parameter.grad = torch.randn_like(parameter)
        session = TrainingSession(model)
        summary = session.gradient_summary()
        manual_sq = sum(float(torch.sum(p.grad.detach().double() ** 2))
                        for p in model.parameters())
        manual_n = sum(int(p.grad.numel()) for p in model.parameters())
        self.assertAlmostEqual(summary["norm_sq"], manual_sq, places=12)
        self.assertAlmostEqual(summary["norm"], math.sqrt(manual_sq), places=12)
        self.assertAlmostEqual(summary["parameters_detail"]["hidden.weight"]["norm_sq"],
                               float(torch.sum(dict(model.named_parameters())["hidden.weight"]
                                               .grad.detach().double() ** 2)), places=12)
        self.assertEqual(summary["elements"], manual_n)
        self.assertEqual(summary["parameters"], len(list(model.parameters())))
        for name, detail in summary["parameters_detail"].items():
            grad = dict(model.named_parameters())[name].grad.detach().double()
            self.assertAlmostEqual(detail["norm_sq"], float(torch.sum(grad ** 2)), places=12)
            self.assertEqual(detail["elements"], grad.numel())
        session.close()

    def test_tiny_tensor_exact_values(self):
        model = nn.Linear(2, 1, bias=True)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.0, 2.0]]))
            model.bias.copy_(torch.tensor([0.5]))
            model.weight.grad = torch.tensor([[3.0, 4.0]])
            model.bias.grad = torch.tensor([12.0])
        session = TrainingSession(model)
        summary = session.gradient_summary()
        self.assertEqual(summary["norm_sq"], 9.0 + 16.0 + 144.0)
        self.assertEqual(summary["norm"], math.sqrt(169.0))
        self.assertEqual(summary["elements"], 3)
        self.assertEqual(summary["parameters_detail"]["weight"]["norm_sq"], 25.0)
        self.assertEqual(summary["parameters_detail"]["bias"]["norm"], 12.0)
        session.close()

    def test_after_backward_accumulates_into_gradient_moments(self):
        torch.manual_seed(6)
        model = ToyNet()
        session = TrainingSession(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for i in range(2):
            x, target = _batch(i)
            out = model(x, target)
            out["loss"].backward()
            session.after_backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            session.after_step()
        total = session.gradients.total()
        self.assertEqual(total["n"], 2)
        self.assertIsNotNone(total["norm_sq"])
        self.assertGreater(total["norm_sq"], 0.0)
        session.close()


# ====================================================================== T3
class HookCleanupTests(unittest.TestCase):
    def test_close_leaves_no_hooks(self):
        model = ToyNet()
        events = []
        session = TrainingSession(model, specs=[NodeSpec("h", "hidden"), NodeSpec("o", "out")],
                                  manifest={"roles": {"hidden": ["hidden"], "out": ["out"]}},
                                  callback=events.append)
        session.__enter__()
        self.assertEqual(session.hook_count, 2)
        x, target = _batch()
        out = model(x, target)
        self.assertTrue(events)
        session.close()
        self.assertEqual(session.hook_count, 0)
        self.assertTrue(session.closed)
        self.assertEqual(len(model.hidden._forward_hooks), 0)
        self.assertEqual(len(model.out._forward_hooks), 0)
        before = len(events)
        model(x, target)
        self.assertEqual(len(events), before, "close 之后仍有模块事件")

    def test_context_manager_closes_on_exception(self):
        model = ToyNet()
        with self.assertRaises(RuntimeError):
            with TrainingSession(model, specs=[NodeSpec("h", "hidden")],
                                 manifest={"roles": {"hidden": ["hidden"]}}) as session:
                raise RuntimeError("训练炸了")
        self.assertEqual(session.hook_count, 0)
        self.assertEqual(len(model.hidden._forward_hooks), 0)


# ====================================================================== T4
#: ``atlas.observation/1`` 的每条记录必须有的字段（与 Rust 侧对齐）。
REQUIRED_FIELDS = ("node", "op", "level", "port", "kind", "status", "value", "unit",
                   "sample_count", "window", "state_version", "freshness", "cost",
                   "reason", "provenance", "meta")


class AggregatorTests(unittest.TestCase):
    def _event(self, **overrides):
        """一条普通事件字典（聚合器同时接受 dict 与 ObservationEvent）。"""
        payload = {
            "node": "dec", "op": "forward", "port": "output",
            "stats": {"shape": [2, 3], "numel": 6, "mean": 0.5, "std": 1.0},
            "provenance": {"target": "decoder", "window": 2, "window_begin": 0},
        }
        payload.update(overrides)
        return payload

    def test_observation_event_object_is_accepted(self):
        event = ObservationEvent(node_id="dec", phase=Phase.PRE, sequence=1,
                                 stats={"mean": 0.25, "numel": 4},
                                 provenance={"port": "input", "window": 3,
                                             "window_begin": 2, "window_end": 2})
        doc = aggregate_events([event])
        record = doc["events"][0]
        self.assertEqual(record["node"], "dec")
        self.assertEqual(record["op"], "pre", "Phase 枚举应折成字符串")
        self.assertEqual(record["port"], "input")
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["sample_count"], 4)
        self.assertEqual(record["window"], {"size": 3, "begin": 2, "end": 2})
        self.assertEqual(record["kind"], "side", "只有摘要 ⇒ 旁路端口")

    def test_document_fields_are_complete(self):
        doc = aggregate_events([self._event()])
        self.assertEqual(doc["schema"], SCHEMA)
        self.assertEqual(doc["n_records"], 1)
        self.assertEqual(len(doc["events"]), 1)
        record = doc["events"][0]
        for name in REQUIRED_FIELDS:
            self.assertIn(name, record, "缺少契约字段 %s" % name)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["node"], "dec")
        self.assertEqual(record["op"], "forward")
        self.assertEqual(record["kind"], "side", "stats_only 摘要 ⇒ side")
        self.assertEqual(record["port"], "output")
        self.assertEqual(record["level"], "l1", "默认层级是原始测量 l1")
        self.assertEqual(record["sample_count"], 6)
        self.assertEqual(record["window"], {"size": 2, "begin": 0, "end": 0})
        self.assertEqual(record["provenance"]["target"], "decoder")
        self.assertIsInstance(record["state_version"], int)
        self.assertGreaterEqual(record["state_version"], 1)
        self.assertIsNone(record["cost"], "没算成本就留 None，不补 0")
        self.assertIsNone(record["reason"])
        self.assertIsNone(record["unit"], "没声明单位就留 None")
        json.dumps(doc)  # 可序列化
        # 顶层也带审计键（Rust 侧忽略未知键）。
        self.assertEqual(doc["provenance"]["n_records"], 1)
        self.assertEqual(doc["counts"]["ok"], 1)

    def test_missing_payload_is_missing_not_zero(self):
        doc = aggregate_events([self._event(stats={"mean": None, "numel": 0},
                                            dropped=True, reason="empty tensor")])
        record = doc["events"][0]
        self.assertEqual(record["status"], "dropped")
        self.assertEqual(record["sample_count"], 0)
        self.assertEqual(record["window"], {"size": 2, "begin": 0, "end": 0})

        doc2 = aggregate_events([self._event(stats={}, provenance={})])
        record2 = doc2["events"][0]
        self.assertEqual(record2["status"], "missing")
        self.assertIsNone(record2["sample_count"], "缺失的样本数是 None，不是 0")
        self.assertIsNone(record2["window"])
        self.assertIsNone(record2["value"])

    def test_unknown_status_is_needs_backend_not_ok(self):
        doc = aggregate_events([self._event(status="partially_ok")])
        record = doc["events"][0]
        self.assertEqual(record["status"], "needs_backend")
        self.assertIn("partially_ok", record["reason"])
        self.assertNotIn(record["status"], ("ok", "partial"))

    def test_explicit_statuses_are_preserved(self):
        for status in ("missing", "needs_backend", "error", "undetermined"):
            doc = aggregate_events([self._event(status=status, reason="r")])
            self.assertEqual(doc["events"][0]["status"], status)
            self.assertEqual(doc["events"][0]["reason"], "r")
        doc = aggregate_events([self._event(status="ok", stats={})])
        self.assertEqual(doc["events"][0]["status"], "missing",
                         "声称 ok 但没有测量值 ⇒ missing")

    def test_unknown_op_is_needs_backend(self):
        doc = aggregate_events([self._event(op="custom_metric", stats={"mean": 1.0})])
        record = doc["events"][0]
        self.assertEqual(record["status"], "needs_backend")
        self.assertIn("custom_metric", record["reason"])

    def test_merging_keeps_worst_status_and_counts(self):
        aggregator = Aggregator()
        aggregator.add(self._event())
        aggregator.add(self._event())
        aggregator.add(self._event(status="missing", reason="window closed empty"))
        doc = aggregator.finalize()
        self.assertEqual(doc["n_records"], 1)
        record = doc["events"][0]
        self.assertEqual(record["status"], "missing")
        self.assertEqual(record["observations"], 3)
        self.assertEqual(record["statuses"], {"ok": 2, "missing": 1})
        self.assertEqual(record["sample_count"], 18)
        self.assertEqual(doc["counts"]["missing"], 1)
        self.assertEqual(aggregator.state_version, 3)

    def test_distinct_op_port_level_are_distinct_records(self):
        aggregator = Aggregator()
        aggregator.add(self._event())
        aggregator.add(self._event(port="input"))
        aggregator.add(self._event(op="loss", kind="event", stats={"mean": 0.1}))
        aggregator.add(self._event(level="l2"))
        doc = aggregator.finalize()
        self.assertEqual(doc["n_records"], 4)

    def test_level_and_kind_are_normalized(self):
        doc = aggregate_events([self._event(level="L3"), self._event(level=1),
                                {"node": "x", "op": "token", "value": None,
                                 "level": "L1"}])
        levels = [r["level"] for r in doc["events"]]
        self.assertIn("l3", levels)
        self.assertIn("l1", levels)
        token = [r for r in doc["events"] if r["node"] == "x"][0]
        self.assertEqual(token["kind"], "event", "token 是事件端口")
        self.assertEqual(token["status"], "ok", "标记事件发生过即为 ok")

    def test_scalar_value_is_recorded_and_typed(self):
        doc = aggregate_events([{"node": "n", "op": "loss", "value": 0.25,
                                 "unit": "scalar", "cost": {"forward": 2}}])
        record = doc["events"][0]
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["value"], 0.25)
        self.assertEqual(record["unit"], "scalar")
        self.assertEqual(record["cost"], 2.0, "映射成本取 forward 计数")
        self.assertEqual(record["kind"], "primary")

    def test_unserializable_value_is_dropped_not_faked(self):
        class Weird:
            pass

        doc = aggregate_events([{"node": "n", "op": "forward", "value": Weird()}])
        record = doc["events"][0]
        self.assertEqual(record["status"], "dropped")
        self.assertIn("JSON", record["reason"])
        self.assertIsNone(record["value"])
        json.dumps(doc)  # 仍然可序列化

    def test_status_order_constant(self):
        self.assertGreater(STATUS_ORDER["error"], STATUS_ORDER["needs_backend"])
        self.assertGreater(STATUS_ORDER["needs_backend"], STATUS_ORDER["missing"])
        self.assertGreater(STATUS_ORDER["missing"], STATUS_ORDER["dropped"])
        self.assertGreater(STATUS_ORDER["dropped"], STATUS_ORDER["ok"])
        self.assertIn("undetermined", STATUS_ORDER)

    def test_unmatched_event_is_kept_for_audit(self):
        doc = aggregate_events([{"event": "something", "index": 1}])
        self.assertEqual(doc["events"], [])
        self.assertEqual(len(doc["unmatched"]), 1)
        self.assertIn("no node identity", doc["unmatched"][0]["reason"])

    def test_reset(self):
        aggregator = Aggregator()
        aggregator.add(self._event())
        aggregator.reset()
        doc = aggregator.finalize()
        self.assertEqual(doc["events"], [])
        self.assertEqual(doc["state_version"], 0)

    def test_merge_false_keeps_every_observation(self):
        aggregator = Aggregator(merge=False)
        aggregator.add(self._event())
        aggregator.add(self._event())
        doc = aggregator.finalize()
        self.assertEqual(doc["n_records"], 2)
        self.assertTrue(all(r["observations"] == 1 for r in doc["events"]))


# ====================================================================== T8
class EndToEndTests(unittest.TestCase):
    def test_training_events_aggregate_to_serializable_document(self):
        torch.manual_seed(8)
        model = ToyNet()
        aggregator = Aggregator()
        stream = StreamingObserver(default_window=2)

        def callback(event):
            aggregator.add(event)
            if not isinstance(event, dict):
                stream(event)  # 只有 ObservationEvent 有 stats.mean

        session = TrainingSession(
            model,
            specs=[NodeSpec("hidden", "hidden", window=2),
                   NodeSpec("out", "out", port="input")],
            manifest={"roles": {"hidden": ["hidden"], "out": ["out"]}},
            callback=callback,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        session.__enter__()
        for i in range(3):
            x, target = _batch(i)
            session.before_forward(x)
            out = model(x, target)
            session.after_forward(out)
            out["loss"].backward()
            session.after_backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            session.after_step()
        session.close()

        doc = aggregator.finalize(id="obs-0", plan="plan-0")
        payload = json.dumps(doc)
        self.assertIn(SCHEMA, payload)
        self.assertEqual(doc["id"], "obs-0")
        self.assertEqual(doc["plan"], "plan-0")
        nodes = {record["node"] for record in doc["events"]}
        self.assertEqual(nodes, {"hidden", "out", "step0", "step1", "step2"})
        hidden = [r for r in doc["events"] if r["node"] == "hidden"][0]
        self.assertEqual(hidden["status"], "ok")
        self.assertEqual(hidden["observations"], 3)
        self.assertGreaterEqual(hidden["sample_count"], 3)
        self.assertEqual(hidden["window"]["size"], 2)
        # 训练生命周期的 loss 事件带 ``node=step0``，应被聚合成一条 l1/loss 记录，
        # 而不是进 unmatched；未带 node 的值仍进 unmatched（见下一条用例）。
        self.assertEqual(doc["unmatched"], [])
        step_records = [r for r in doc["events"] if r["node"] == "step0"]
        self.assertTrue(step_records)
        ops = {r["op"] for r in step_records}
        self.assertIn("training_loss", ops)
        self.assertIn("gradient_summary", ops)
        loss = [r for r in step_records if r["op"] == "training_loss"][0]
        self.assertEqual(loss["status"], "ok")
        self.assertEqual(loss["level"], "l1")
        first_loss = [e["loss"] for e in session.history
                      if e.get("event") == "training_loss" and e.get("step") == 0][0]
        self.assertAlmostEqual(loss["value"], first_loss, places=6)
        self.assertEqual(loss["kind"], "primary", "loss 有标量值 ⇒ 主值端口")
        self.assertGreater(loss["sample_count"], 0)
        self.assertIsNotNone(loss["provenance"])
        # 窗口统计：hidden 3 个样本、窗口 2 ⇒ 1 个整窗 + 1 个半窗。
        hidden_flushes = [f for f in stream.flushes if f["node_id"] == "hidden"]
        self.assertEqual(len(hidden_flushes), 1)
        self.assertEqual(stream.snapshot()["hidden"]["total"]["n"], 3)

    def test_loss_event_with_node_is_recorded(self):
        doc = aggregate_events([{"node": "step0", "op": "loss", "kind": "event",
                                 "level": "l2", "value": 0.25, "cost": {"forward": 1}}])
        record = doc["events"][0]
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["kind"], "event")
        self.assertEqual(record["level"], "l2")
        self.assertEqual(record["value"], 0.25)
        self.assertEqual(record["cost"], 1.0)
        self.assertEqual(record["sample_count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
