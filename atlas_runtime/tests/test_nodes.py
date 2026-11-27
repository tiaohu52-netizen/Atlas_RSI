#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_nodes.py -- 嵌入式观测节点层（CPU / 纯 torch / 不依赖 transformers）

覆盖：
  N1  observe-only 零扰动：输出、参数位级相等
  N2  role / selector 解析（层号、名字正则、port 规范化）
  N3  大模块树只遍历一次（mock named_modules 计数）
  N4  pause / resume；重复 attach 幂等；detach→attach 可重入；同模块多节点
  N5  fail-closed：任一节点解析失败 ⇒ 不部分附着（钩子数为 0）
  N6  stats_only 不持有张量（存储值类型检查 + weakref 观察原张量释放）
  N7  预算淘汰不抛异常，返回 Captured(dropped=…)
  N8  every / window 跳过与逐窗口统计、StreamingObserver.reset
  N9  transform 改变输出但不改变权重；与 observe 共存且顺序确定
  N10 异常时 hook 全部移除（注入一个会抛异常的模块）
  N11 GradientMoments：Kahan 求和、逐组矩、reset
"""
from __future__ import annotations

import math
import os
import sys
import unittest
import weakref

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime.nodes import (  # noqa: E402
    AtlasAttachment, CapturePolicy, CaptureStore, Captured, GradientMoments, NodeResolver,
    NodeSpec, ObservationMode, OnlineMoments, Phase, StreamingObserver, TreeIndex,
    normalize_port, parse_selector,
)
from atlas_runtime.nodes.contracts import ObservationEvent  # noqa: E402
from atlas_runtime.nodes.store import _Entry  # noqa: E402
from atlas_runtime.nodes.stream import KahanSum, WindowedStats  # noqa: E402


# ---------------------------------------------------------------------- 玩具模型
class Tiny(nn.Module):
    """最小模型：一个 Linear，可当 module / role / path 三种解析目标。"""

    def __init__(self, dim: int = 4):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return self.proj(x)


class Boom(nn.Module):
    """前向必炸的模块：验证“异常时 hook 全部移除”。"""

    def forward(self, x):
        raise RuntimeError("boom")


class TinyWithBoom(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.explode = Boom()

    def forward(self, x):
        return self.explode(self.proj(x))


class Stack(nn.Module):
    """多层模型：``layers.<i>``，真实 ModuleList（按对象身份回查路径）。"""

    def __init__(self, depth: int = 3, dim: int = 4):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(depth)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


# ---------------------------------------------------------------------- 工具
def count_walks(model: nn.Module):
    """给实例挂一个**计数外壳**的 ``named_modules``（可调用属性，覆盖类方法）。

    ``named_modules`` 在实例上可写，所以既能计数又不碰类。返回
    ``(restore, counter)``。
    """
    original = model.named_modules
    counter = {"calls": 0}

    def wrapped(*args, **kwargs):
        counter["calls"] += 1
        return original(*args, **kwargs)

    model.named_modules = wrapped  # type: ignore[assignment]

    def restore():
        try:
            del model.named_modules
        except AttributeError:
            model.named_modules = original  # type: ignore[assignment]
    return restore, counter


def is_tensor_anywhere(value, seen=None) -> bool:
    """递归检查字典/列表里是否藏着张量（stats_only 路径必须为 False）。"""
    seen = seen if seen is not None else set()
    if id(value) in seen:
        return False
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, dict):
        return any(is_tensor_anywhere(v, seen) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(is_tensor_anywhere(v, seen) for v in value)
    return False


# ====================================================================== N1
class ObserveOnlyTests(unittest.TestCase):
    def test_observe_only_preserves_output_and_parameters(self):
        torch.manual_seed(4)
        model = Tiny()
        x = torch.randn(2, 4)
        before = model(x).detach().clone()
        weight = model.proj.weight.detach().clone()
        events = []
        observer = AtlasAttachment(
            model, {}, [NodeSpec("p", "proj", capture=CapturePolicy.STATS_ONLY)],
            callback=events.append,
        ).attach()
        after = model(x)
        observer.detach()
        self.assertTrue(torch.equal(before, after), "观测改变了前向输出")
        self.assertTrue(torch.equal(weight, model.proj.weight), "观测改变了参数")
        self.assertEqual(len(events), 1)
        self.assertIn("mean", events[0].stats)
        self.assertIsNone(events[0].value, "stats_only 事件不应带张量")

    def test_zero_disturbance_over_many_forwards(self):
        torch.manual_seed(1)
        model = Stack(depth=2)
        spec = NodeSpec("all", "layer", target_kind="regex", every=1)
        inputs = [torch.randn(3, 4) for _ in range(4)]
        params = {n: p.detach().clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            expected = [model(x).clone() for x in inputs]
        observer = AtlasAttachment(model, {}, [spec]).attach()
        got = [model(x).clone() for x in inputs]
        observer.close()
        for a, b in zip(expected, got):
            self.assertTrue(torch.equal(a, b))
        for name, value in params.items():
            self.assertTrue(torch.equal(model.get_parameter(name), value))


# ====================================================================== N2
class ResolverTests(unittest.TestCase):
    def test_role_resolution_uses_manifest(self):
        model = Tiny()
        observer = AtlasAttachment(
            model, {"roles": {"linear": ["proj"]}},
            [NodeSpec("r", "linear", target_kind="role")],
        ).attach()
        self.assertIsNotNone(observer.session)
        observer.close()
        self.assertIsNone(observer.session)

    def test_selector_layer_and_regex(self):
        model = Stack(depth=4)
        resolver = NodeResolver(model, {"roles": {"linear": ["layers.0", "layers.1",
                                                           "layers.2", "layers.3"]}})
        by_layer = resolver.resolve_paths(NodeSpec("r", "linear", target_kind="role",
                                                   selector=2))
        self.assertEqual(by_layer, ["layers.2"])
        by_str = resolver.resolve_paths(NodeSpec("r", "linear", target_kind="role",
                                                 selector="layers[3]"))
        self.assertEqual(by_str, ["layers.3"])
        by_regex = resolver.resolve_paths(NodeSpec("r", r"layers\.[01]$", target_kind="regex"))
        self.assertEqual(by_regex, ["layers.0", "layers.1"])
        narrowed = resolver.resolve_paths(NodeSpec("r", r"layers\.[03]$", target_kind="regex",
                                                   selector="layers.0"))
        self.assertEqual(narrowed, ["layers.0"])
        none_left = resolver.resolve_paths(NodeSpec("r", "linear", target_kind="role",
                                                    selector={"layer": 9}))
        self.assertEqual(none_left, [])

    def test_selector_can_live_in_metadata_and_lists(self):
        model = Stack(depth=3)
        # 正则先匹配到三层，再由 metadata 里的 selector 收窄到第 1 层。
        spec = NodeSpec("r", r"layers\.\d+$", target_kind="regex",
                        metadata={"selector": {"layer": 1}})
        self.assertEqual(NodeResolver(model).resolve_paths(spec), ["layers.1"])
        spec2 = NodeSpec("r", r"layers\.\d+$", target_kind="regex", selector=[0, 2])
        self.assertEqual(NodeResolver(model).resolve_paths(spec2), ["layers.0", "layers.2"])
        kind, patterns = parse_selector([1, r"mlp$"])
        self.assertEqual(kind, "name")
        self.assertEqual(sum(1 for p in patterns if p.search("layers.1")), 1)
        self.assertEqual(sum(1 for p in patterns if p.search("layers.1.mlp")), 2)

    def test_invalid_selector_regex_raises(self):
        with self.assertRaises(ValueError):
            parse_selector("[unclosed")

    def test_port_semantics(self):
        self.assertEqual(normalize_port("output"), "output")
        self.assertEqual(normalize_port("in"), "input")
        self.assertEqual(normalize_port(None), "output")
        with self.assertRaises(ValueError):
            normalize_port("sideways")
        with self.assertRaises(ValueError):
            NodeSpec("p", "proj", port="sideways")

    def test_input_port_records_module_input(self):
        torch.manual_seed(2)
        model = Tiny()
        x = torch.randn(2, 4)
        events = []
        observer = AtlasAttachment(model, {}, [NodeSpec("i", "proj", port="input")],
                                  callback=events.append).attach()
        model(x)
        observer.close()
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0].stats["mean"], float(x.mean()), places=6)
        self.assertEqual(events[0].provenance["port"], "input")

    def test_pre_phase_with_output_port_is_reported_missing(self):
        model = Tiny()
        events = []
        observer = AtlasAttachment(model, {},
                                  [NodeSpec("p", "proj", phase=Phase.PRE, port="output")],
                                  callback=events.append).attach()
        model(torch.randn(1, 4))
        observer.close()
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0].dropped, "missing 不是 dropped")
        self.assertEqual(events[0].provenance["status"], "missing")
        self.assertIn("pre-phase", events[0].reason)
        self.assertEqual(events[0].stats, {})


# ====================================================================== N3
class TreeIndexTests(unittest.TestCase):
    def test_tree_is_walked_exactly_once(self):
        model = Stack(depth=12)
        roles = {"linear": index_paths(model)}
        restore, counter = count_walks(model)
        try:
            index = TreeIndex(model, {"roles": roles})
            resolver = NodeResolver(model, {"roles": roles}, index=index)
            for i in range(12):
                resolver.resolve_paths(NodeSpec("n%d" % i, "linear", target_kind="role",
                                                selector=i % 3))
            resolver.resolve_paths(NodeSpec("re", r"layers\.", target_kind="regex"))
            resolver.resolve_paths(NodeSpec("path", "layers", target_kind="path"))
            resolver.describe(NodeSpec("d", "linear", target_kind="role"))
        finally:
            restore()
        self.assertEqual(counter["calls"], 1,
                         "named_modules 被遍历了 %d 次（应恰好 1 次）" % counter["calls"])

    def test_resolve_never_rewalks_after_index_built(self):
        model = Stack(depth=5)
        index = TreeIndex(model)
        model.named_modules = lambda *a, **k: (_ for _ in ()).throw(  # type: ignore
            AssertionError("named_modules 被再次调用"))
        resolver = NodeResolver(model, {"roles": {"linear": ["layers.1"]}}, index=index)
        self.assertEqual(resolver.resolve_paths(NodeSpec("r", "linear", target_kind="role")),
                         ["layers.1"])
        self.assertEqual(len(resolver.resolve(NodeSpec("r", "layers.2", target_kind="module"))), 1)
        self.assertEqual(resolver.resolve_paths(NodeSpec("p", "layers", target_kind="path")),
                         ["layers"])

    def test_describe_reports_missing_without_raising(self):
        model = Stack(depth=2)
        row = NodeResolver(model, {"roles": {"linear": ["layers.0"]}}).describe(
            NodeSpec("r", "cnn", target_kind="role"))
        self.assertEqual(row["status"], "missing")
        self.assertEqual(row["resolved"], 0)

    def test_path_target_expands_module_list_index(self):
        model = Stack(depth=3)
        resolver = NodeResolver(model)
        self.assertEqual(resolver.resolve_paths(NodeSpec("p", "layers.1", target_kind="path")),
                         ["layers.1"])
        self.assertEqual(resolver.resolve_paths(NodeSpec("p", "layers.9", target_kind="path")), [])
        self.assertEqual(len(resolver.resolve(NodeSpec("m", "layers.2", target_kind="module"))), 1)

    def test_layer_selector_zero_is_not_treated_as_absent(self):
        model = Stack(depth=2)
        resolver = NodeResolver(model, {"roles": {"linear": ["layers.0", "layers.1"]}})
        self.assertEqual(resolver.resolve_paths(NodeSpec("r", "linear", target_kind="role",
                                                         selector=0)), ["layers.0"])


def index_paths(model):
    return [name for name, _module in model.named_modules()]


# ====================================================================== N4
class LifecycleTests(unittest.TestCase):
    def test_pause_and_idempotent_attach(self):
        model = Tiny()
        events = []
        observer = AtlasAttachment(model, {}, [NodeSpec("p", "proj")],
                                  callback=events.append).attach()
        session = observer.session
        observer.attach()
        self.assertIs(observer.session, session)
        x = torch.randn(1, 4)
        model(x)
        observer.pause()
        model(x)
        self.assertEqual(len(events), 1)
        observer.resume()
        model(x)
        self.assertEqual(len(events), 2)
        observer.close()

    def test_detach_then_attach_is_reentrant(self):
        model = Tiny()
        observer = AtlasAttachment(model, {}, [NodeSpec("p", "proj")])
        observer.attach()
        self.assertEqual(observer.hook_count, 1)
        observer.detach()
        observer.detach()
        self.assertEqual(observer.hook_count, 0)
        observer.attach()
        self.assertEqual(observer.hook_count, 1)
        observer.close()
        self.assertEqual(observer.hook_count, 0)
        self.assertEqual(len(model.proj._forward_hooks), 0)

    def test_same_module_multiple_nodes(self):
        model = Tiny()
        events = []
        observer = AtlasAttachment(
            model, {},
            [NodeSpec("a", "proj", port="input"),
             NodeSpec("b", "proj", port="output"),
             NodeSpec("c", "proj", port="output")],
            callback=events.append,
        ).attach()
        self.assertEqual(observer.hook_count, 3)
        model(torch.randn(2, 4))
        observer.close()
        self.assertEqual(sorted(e.node_id for e in events), ["a", "b", "c"])


# ====================================================================== N5
class FailClosedTests(unittest.TestCase):
    def test_unresolvable_node_leaves_no_partial_attachment(self):
        model = Tiny()
        events = []
        observer = AtlasAttachment(model, {}, [
            NodeSpec("ok", "proj"),
            NodeSpec("broken", "does.not.exist"),
        ], callback=events.append)
        with self.assertRaises(ValueError):
            observer.attach()
        self.assertIsNone(observer.session)
        self.assertEqual(observer.hook_count, 0)
        self.assertEqual(len(model.proj._forward_hooks), 0)
        model(torch.randn(1, 4))
        self.assertEqual(events, [], "fail-closed 之后仍有事件产生")

    def test_bad_selector_on_second_node_aborts_everything(self):
        model = Tiny()
        observer = AtlasAttachment(model, {}, [
            NodeSpec("ok", "proj"),
            NodeSpec("bad", "proj", selector="[unclosed"),
        ])
        with self.assertRaises(ValueError):
            observer.attach()
        self.assertEqual(observer.hook_count, 0)

    def test_transform_without_function_is_rejected_before_attach(self):
        model = Tiny()
        observer = AtlasAttachment(model, {}, [
            NodeSpec("a", "proj"),
            NodeSpec("x", "proj", mode=ObservationMode.TRANSFORM),
        ])
        with self.assertRaises(ValueError):
            observer.attach()
        self.assertEqual(observer.hook_count, 0)
        self.assertEqual(len(model.proj._forward_hooks), 0)

    def test_unknown_target_kind_is_rejected(self):
        model = Tiny()
        with self.assertRaises(ValueError):
            NodeResolver(model).resolve(NodeSpec("z", "proj", target_kind="magic"))


# ====================================================================== N6
class StoreTests(unittest.TestCase):
    def test_stats_only_holds_no_tensors(self):
        store = CaptureStore()
        value = torch.randn(8, requires_grad=True)
        captured = store.put("k", value, CapturePolicy.STATS_ONLY)
        self.assertIsInstance(captured, Captured)
        self.assertIsInstance(captured.value, dict)
        self.assertFalse(is_tensor_anywhere(captured.value))
        self.assertFalse(is_tensor_anywhere(store.stats()))
        self.assertFalse(is_tensor_anywhere(store.get("k")))
        self.assertEqual(captured.value["numel"], 8)
        self.assertEqual(store.bytes_used, 0, "摘要不应计入字节预算")
        for entry in store._items.values():
            self.assertIsInstance(entry, _Entry)
            self.assertNotIsInstance(entry.value, torch.Tensor)

    def test_stats_only_tensor_is_freed(self):
        store = CaptureStore()
        value = torch.randn(4, 4, requires_grad=True)
        ref = weakref.ref(value)
        store.put("k", value, CapturePolicy.STATS_ONLY)
        del value
        self.assertIsNone(ref(), "stats_only 之后原张量仍被存储引用")

    def test_store_never_holds_tensor_on_stats_only(self):
        store = CaptureStore()
        for i in range(3):
            store.put("k%d" % i, torch.full((2, 2), float(i)), CapturePolicy.STATS_ONLY)
        stats = store.stats()
        self.assertEqual(set(stats), {"k0", "k1", "k2"})
        self.assertEqual(stats["k2"]["mean"], 2.0)
        self.assertFalse(is_tensor_anywhere(stats))

    def test_retain_policy_holds_tensor_and_stats_reports_shape(self):
        store = CaptureStore()
        value = torch.randn(2, 2)
        store.put("k", value, CapturePolicy.RETAIN_GRAPH)
        self.assertIs(store.get("k"), value)
        stats = store.stats()["k"]
        self.assertEqual(stats["shape"], [2, 2])
        self.assertNotIn("mean", stats, "张量条目的 stats() 只报形状，不假装是测量")
        self.assertEqual(store.bytes_used, value.numel() * value.element_size())

    def test_budget_eviction_never_raises(self):
        store = CaptureStore(max_bytes=64)
        first = store.put("a", torch.zeros(8), CapturePolicy.DETACH_CPU)   # 32 字节
        self.assertIsNone(first.reason)
        second = store.put("b", torch.zeros(8), CapturePolicy.DETACH_CPU)  # 32 字节
        self.assertIsNone(second.reason)
        third = store.put("c", torch.zeros(8), CapturePolicy.DETACH_CPU)   # 需要淘汰
        self.assertLessEqual(store.bytes_used, 64)
        self.assertIn("a", third.dropped, "最旧条目应先被淘汰")
        self.assertIsNone(store.get("a"))
        self.assertIsNotNone(store.get("c"))
        self.assertEqual(third.reason, "evicted")

    def test_overwrite_records_replacement(self):
        store = CaptureStore(max_bytes=64)
        store.put("a", torch.zeros(8), CapturePolicy.DETACH_CPU)
        out = store.put("a", torch.ones(8), CapturePolicy.DETACH_CPU)
        self.assertIn("overwrite:a", out.dropped)
        self.assertIsNone(out.reason, "只是覆盖，没有淘汰别的条目")
        self.assertEqual(int(store.get("a")[0]), 1)
        self.assertEqual(store.bytes_used, 32)

    def test_oversized_single_value_is_reported_not_stored(self):
        store = CaptureStore(max_bytes=16)
        captured = store.put("big", torch.zeros(64), CapturePolicy.DETACH_CPU)
        self.assertEqual(captured.reason, "oversized")
        self.assertIsNone(captured.value)
        self.assertNotIn("big", store)
        self.assertEqual(store.bytes_used, 0)

    def test_evict_until_and_summary(self):
        store = CaptureStore(max_bytes=256)
        for i in range(4):
            store.put("k%d" % i, torch.zeros(16), CapturePolicy.DETACH_CPU)
        self.assertEqual(store.bytes_used, 4 * 64)
        dropped = store.evict_until(128)
        self.assertEqual(dropped, ["k0", "k1"])
        self.assertEqual(store.bytes_used, 128)
        summary = store.summary()
        self.assertEqual(summary["keys"], 2)
        self.assertEqual(summary["dropped_total"], 2)

    def test_attachment_survives_zero_budget(self):
        model = Tiny()
        events = []
        observer = AtlasAttachment(model, {}, [NodeSpec("p", "proj")], callback=events.append)
        observer.store.max_bytes = 0  # stats_only 是摘要，不占预算 ⇒ 不应触发任何淘汰
        observer.attach()
        model(torch.randn(1, 4))
        observer.close()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].reason, None)


# ====================================================================== N7/N8
class ScheduleTests(unittest.TestCase):
    def test_every_skips_calls(self):
        model = Tiny()
        events = []
        observer = AtlasAttachment(model, {}, [NodeSpec("p", "proj", every=2)],
                                  callback=events.append).attach()
        x = torch.randn(1, 4)
        for _ in range(5):
            model(x)
        observer.close()
        self.assertEqual(len(events), 3)  # 第 0、2、4 次调用（every=2 ⇒ 每两次取一次）
        self.assertEqual([e.sequence for e in events], [1, 2, 3])

    def test_every_is_per_node_not_global(self):
        model = Tiny()
        events = []
        observer = AtlasAttachment(model, {}, [NodeSpec("a", "proj", every=2),
                                              NodeSpec("b", "proj", every=2)],
                                  callback=events.append).attach()
        x = torch.randn(1, 4)
        for _ in range(4):
            model(x)
        observer.close()
        counts = {}
        for e in events:
            counts[e.node_id] = counts.get(e.node_id, 0) + 1
        self.assertEqual(counts, {"a": 2, "b": 2})

    def test_streaming_observer_windows(self):
        flushed = []
        observer = StreamingObserver(windows={"p": 2},
                                     on_window=lambda node, snap: flushed.append((node, snap)))
        # 只给 window_begin：窗口的 end 由累加器按样本数推出（2 个样本 ⇒ begin+1）。
        for i, mean in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
            observer(ObservationEvent(node_id="p", phase=Phase.FORWARD, sequence=i + 1,
                                      stats={"mean": mean},
                                      provenance={"window": 2, "window_begin": i - i % 2}))
        self.assertEqual(len(flushed), 2)
        first = flushed[0][1]
        self.assertEqual(first["n"], 2)
        self.assertAlmostEqual(first["mean"], 1.5)
        self.assertAlmostEqual(first["variance"], 0.25)
        self.assertEqual((first["min"], first["max"]), (1.0, 2.0))
        self.assertEqual(first["index"], 1)
        self.assertEqual((first["begin"], first["end"]), (0, 1))
        snapped = observer.snapshot()["p"]
        self.assertEqual(snapped["total"]["n"], 5)
        self.assertAlmostEqual(snapped["total"]["mean"], 3.0)
        self.assertEqual(snapped["windows"][1]["mean"], 3.5)
        self.assertEqual(snapped["current"]["n_window"], 1, "第 5 个样本还开着窗口")
        observer.close_window("p")
        self.assertEqual(len(observer.flushes), 3)
        self.assertEqual(observer.flushes[-1]["n"], 1)
        self.assertEqual(observer.flushes[-1]["begin"], 4)

    def test_streaming_observer_reset(self):
        observer = StreamingObserver(default_window=1)
        observer.observe("a", 1.0)  # 窗口 1 ⇒ 立即 flush
        self.assertIn("a", observer.flush())
        self.assertEqual(len(observer.flushes), 1)
        observer.reset()
        self.assertEqual(observer.flush(), {})
        self.assertEqual(observer.flushes, [])
        self.assertEqual(observer.snapshot(), {})
        observer.observe("a", 2.0)
        self.assertEqual(observer.snapshot()["a"]["total"]["n"], 1)

    def test_streaming_flush_without_window(self):
        observer = StreamingObserver(default_window=0)  # 0 ⇒ 不切窗口，只累积总矩
        for mean in (2.0, 4.0):
            observer.observe("a", mean)
        self.assertEqual(observer.flushes, [])
        self.assertEqual(observer.snapshot()["a"]["total"]["mean"], 3.0)
        self.assertIsNone(observer.snapshot()["a"]["window"])

    def test_streaming_observe_scalar_api(self):
        observer = StreamingObserver(windows={"x": 3})
        out = [observer.observe("x", v) for v in (1.0, 2.0, 3.0, 4.0)]
        self.assertIsNone(out[0])
        self.assertEqual(out[2]["n"], 3)
        self.assertAlmostEqual(out[2]["variance"], 2.0 / 3.0)
        self.assertIsNone(out[3], "窗口已重开，第 4 个样本不 flush")

    def test_every_and_window_together(self):
        model = Tiny()
        events = []
        stream = StreamingObserver(default_window=2)
        observer = AtlasAttachment(model, {}, [NodeSpec("p", "proj", every=2, window=2)],
                                  callback=lambda event: (events.append(event), stream(event)))
        observer.attach()
        x = torch.randn(1, 4)
        for _ in range(6):
            model(x)
        observer.close()
        self.assertEqual(len(events), 3)
        self.assertEqual(len(stream.flushes), 1, "3 个样本 = 1 个整窗 + 1 个半窗")

    def test_windowed_stats_constant_memory_bounded(self):
        stats = WindowedStats(window=2, max_windows=3)
        for i in range(100):
            stats.update(float(i))
        self.assertEqual(len(stats.windows), 3, "窗口列表要有上界")
        self.assertEqual(stats.windows_overflow, 47)
        self.assertEqual(stats.total.n, 100)


# ====================================================================== N9
class TransformTests(unittest.TestCase):
    def test_transform_changes_output_but_not_weights(self):
        torch.manual_seed(5)
        model = Tiny()
        weight = model.proj.weight.detach().clone()
        x = torch.randn(2, 4)

        def double(module, args, output):
            return output * 2

        base = model(x).detach().clone()
        observer = AtlasAttachment(
            model, {},
            [NodeSpec("t", "proj", mode=ObservationMode.TRANSFORM, transform=double)],
        ).attach()
        out = model(x)
        observer.close()
        self.assertTrue(torch.allclose(out.detach(), base * 2))
        self.assertTrue(torch.equal(weight, model.proj.weight))

    def test_transform_and_observe_coexist_with_stable_order(self):
        torch.manual_seed(6)
        model = Tiny()
        events = []

        def triple(module, args, output):
            return output * 3

        x = torch.randn(2, 4)
        expected = model.proj(x).detach().clone()  # 挂载前的原始输出
        # 故意先声明 transform、后声明 observe：observe 仍应先看到变换前的值。
        observer = AtlasAttachment(
            model, {},
            [NodeSpec("t", "proj", mode=ObservationMode.TRANSFORM, transform=triple),
             NodeSpec("o", "proj", mode=ObservationMode.OBSERVE)],
            callback=events.append,
        ).attach()
        self.assertEqual([row[0].id for row in observer.plan], ["o", "t"])
        out = model(x)
        observer.close()
        self.assertTrue(torch.allclose(out.detach(), expected * 3))
        observed = [e for e in events if e.node_id == "o"]
        transformed = [e for e in events if e.node_id == "t"]
        self.assertEqual(len(observed), 1)
        self.assertEqual(len(transformed), 1)
        self.assertAlmostEqual(observed[0].stats["mean"], float(expected.mean()), places=5)
        self.assertAlmostEqual(transformed[0].stats["mean"],
                               float((expected * 3).mean()), places=5)
        self.assertLess(observed[0].sequence, transformed[0].sequence)

    def test_transform_is_paused_with_everything_else(self):
        torch.manual_seed(7)
        model = Tiny()
        x = torch.randn(1, 4)
        base = model(x).detach().clone()
        observer = AtlasAttachment(
            model, {},
            [NodeSpec("t", "proj", mode=ObservationMode.TRANSFORM,
                      transform=lambda m, a, o: o * 2)],
        ).attach()
        observer.pause()
        self.assertTrue(torch.equal(model(x).detach(), base))
        observer.resume()
        self.assertTrue(torch.allclose(model(x).detach(), base * 2))
        observer.close()


# ====================================================================== N10
class HookCleanupTests(unittest.TestCase):
    def test_exception_in_model_removes_all_hooks(self):
        model = TinyWithBoom()
        events = []
        observer = AtlasAttachment(
            model, {},
            [NodeSpec("p", "proj"), NodeSpec("e", "explode")],
            callback=events.append,
        ).attach()
        self.assertEqual(observer.hook_count, 2)
        with self.assertRaises(RuntimeError):
            model(torch.randn(1, 4))
        observer.close()
        self.assertEqual(observer.hook_count, 0)
        self.assertEqual(len(model.proj._forward_hooks), 0)
        self.assertEqual(len(model.explode._forward_hooks), 0)
        self.assertEqual(len(events), 1, "proj 在看 explode 炸之前应产生一次事件")
        model.explode = nn.Identity()
        model(torch.randn(1, 4))  # 移除干净后不应再产生任何事件
        self.assertEqual(len(events), 1)

    def test_close_after_backward_only_hooks_are_removed(self):
        """会话层能挂的钩子类型（forward / pre / backward）都在这里登记后一并移除。"""
        from atlas_runtime.nodes.hooks import HookSession

        model = Tiny()
        session = HookSession()
        session.forward(model.proj, lambda m, a, o: None)
        session.pre(model.proj, lambda m, a: None)
        session.backward(model.proj, lambda m, gi, go: None)
        self.assertEqual(observer_hooks(model.proj), 3)
        session.remove()
        self.assertEqual(observer_hooks(model.proj), 0)
        session.remove()  # 可重入


def observer_hooks(module: nn.Module) -> int:
    return (len(module._forward_hooks) + len(module._forward_pre_hooks)
            + len(module._backward_hooks))


# ====================================================================== N11
class GradientTests(unittest.TestCase):
    def test_gradient_moments_matches_manual(self):
        gm = GradientMoments()
        values = [1.0, 2.0, 3.0, 4.0]
        for i, v in enumerate(values):
            gm.add_group("lora" if i % 2 else "base", v, elements=2)
        total = gm.total()
        self.assertAlmostEqual(total["norm_sq"], 30.0)   # 1+4+9+16
        self.assertAlmostEqual(total["norm"], math.sqrt(30.0))
        self.assertAlmostEqual(total["rms"], math.sqrt(30.0 / 8))
        snap = gm.snapshot()["groups"]
        self.assertAlmostEqual(snap["base"]["norm_sq"], 1.0 + 9.0)
        self.assertAlmostEqual(snap["lora"]["norm_sq"], 4.0 + 16.0)
        self.assertEqual(snap["base"]["n"], 2)
        self.assertAlmostEqual(snap["lora"]["moments"]["mean"], 3.0)
        gm.reset()
        self.assertIsNone(gm.total()["norm"])
        self.assertEqual(gm.snapshot()["groups"], {})

    def test_kahan_sum_beats_naive_addition(self):
        kahan = KahanSum()
        naive = 0.0
        # 1e16 上加 1.0 会因浮点间距（2.0）全部丢失：朴素加法得 0，Kahan 得 2。
        for value in (1e16, 1.0, 1.0, -1e16):
            kahan.add(value)
            naive += value
        self.assertAlmostEqual(kahan.value(), 2.0, places=9)
        self.assertEqual(naive, 0.0)
        self.assertLess(abs(kahan.value() - 2.0), abs(naive - 2.0))

    def test_gradient_moments_ignores_non_finite(self):
        gm = GradientMoments()
        gm.add("p", float("nan"))
        gm.add("p", float("inf"))
        self.assertEqual(gm.total()["n"], 0)

    def test_online_moments_constant_state(self):
        moments = OnlineMoments()
        for value in (1, 2, 3, 4):
            moments.update(value)
        self.assertEqual(moments.n, 4)
        self.assertEqual(moments.mean, 2.5)
        self.assertEqual(moments.variance, 1.25)
        self.assertEqual(moments.min, 1.0)
        self.assertEqual(moments.max, 4.0)
        moments.update(float("nan"))
        self.assertEqual(moments.n, 4, "非有限值不应污染统计")
        self.assertIsNone(OnlineMoments().variance)
        self.assertEqual(OnlineMoments().snapshot(),
                         {"n": 0, "mean": None, "variance": None, "min": None, "max": None})


if __name__ == "__main__":
    unittest.main(verbosity=2)
