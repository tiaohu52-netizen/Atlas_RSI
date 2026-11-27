#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""词表覆盖、聚类与 logit lens 的 CPU 测试。

覆盖：
  T1 numpy 复算与 Rust `atlas tokens` 的覆盖计数在合成流上**逐项一致**（含文件边界）
  T2 k-means 固定 seed 的确定性（labels/centroids/迭代数完全一致）
  T3 logit lens 的形状 / 一致率范围 / 最终层自洽
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("ATLAS_ROOT") or os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from atlas_runtime.tests import tokenview_oracle as TV  # noqa: E402

CARGO = shutil.which("cargo")


def _rust_binary() -> str:
    from atlas_runtime.paths import native_executable
    bin_path = native_executable()
    if not os.path.isfile(bin_path):
        build = subprocess.run(["cargo", "build", "-p", "atlas-cli", "--bin", "atlas", "--offline"],
                               cwd=ROOT, capture_output=True, text=True)
        if build.returncode != 0:
            raise unittest.SkipTest("cargo build 失败：%s" % build.stderr[-500:])
    return bin_path


class TestCoverageCrossCheck(unittest.TestCase):
    """T1：numpy vs Rust 计数一致。"""

    @unittest.skipUnless(CARGO, "没有 cargo")
    def test_numpy_matches_rust_on_synthetic_streams(self):
        train = [[1, 2, 2, 3], [2, 3, 4]]
        holdout = [[2, 3, 3], [1, 5, 5, 6]]
        vocab = 8
        with tempfile.TemporaryDirectory() as td:
            train_files, hold_files = [], []
            for i, s in enumerate(train):
                p = os.path.join(td, "train_%d.bin" % i)
                TV.write_u32_stream(p, s)
                train_files.append(p)
            for i, s in enumerate(holdout):
                p = os.path.join(td, "hold_%d.bin" % i)
                TV.write_u32_stream(p, s)
                hold_files.append(p)
            out = os.path.join(td, "coverage.json")
            run = subprocess.run(
                [_rust_binary(), "tokens", "--vocab-size", str(vocab), "--top", "10",
                 "--train", *train_files, "--holdout", *hold_files, "--out", out],
                capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            with open(out, encoding="utf-8") as fh:
                rust = json.load(fh)

            train_streams = [TV.read_u32_stream(p) for p in train_files]
            hold_streams = [TV.read_u32_stream(p) for p in hold_files]
            py = {
                "train": TV.numpy_split_stats(train_streams, vocab, top_k=10),
                "holdout": TV.numpy_split_stats(hold_streams, vocab, top_k=10),
            }
            TV.cross_check_coverage(py, rust)          # 不一致会抛 ValueError

            # 手算锚点：训练流 7 token / 4 unique / hapax 2；边界 (3,2) 不算
            self.assertEqual(py["train"]["n_tokens"], 7)
            self.assertEqual(py["train"]["n_unique"], 4)
            self.assertEqual(py["train"]["n_bigrams"], 5)
            self.assertEqual(rust["train"]["top_tokens"][0], {"id": 2, "count": 3})
            # 留出：unique={1,2,3,5,6}=5，训练未见的 {5,6}=2 ⇒ 0.4
            self.assertEqual(rust["comparison"]["holdout_unseen_in_train"], 2)
            self.assertAlmostEqual(rust["comparison"]["holdout_unseen_rate"], 0.4, places=12)

    def test_cross_check_fails_loudly(self):
        py = {"train": {"n_tokens": 7, "n_unique": 4, "hapax_count": 2,
                        "n_bigrams": 5, "hapax_ratio": 0.5, "top_bigram_share": 0.4,
                        "top_tokens": [], "top_bigrams": []},
              "holdout": {"n_tokens": 7, "n_unique": 5, "hapax_count": 2,
                          "n_bigrams": 5, "hapax_ratio": 0.4, "top_bigram_share": 0.4,
                          "top_tokens": [], "top_bigrams": []}}
        rust = {"schema": TV.SCHEMA_COVERAGE,
                "train": dict(py["train"]), "holdout": dict(py["holdout"]),
                "comparison": {}}
        TV.cross_check_coverage(py, rust)               # 一致时不抛
        rust["train"]["n_tokens"] = 6
        with self.assertRaises(ValueError):
            TV.cross_check_coverage(py, rust)


class TestKmeans(unittest.TestCase):
    """T2：固定 seed 的 k-means 完全确定。"""

    def test_determinism(self):
        rng = np.random.RandomState(7)
        x = rng.randn(240, 12).astype(np.float32)
        a = TV.kmeans_numpy(x, k=5, seed=20261021, iters=20)
        b = TV.kmeans_numpy(x, k=5, seed=20261021, iters=20)
        self.assertTrue(np.array_equal(a["labels"], b["labels"]))
        self.assertTrue(np.array_equal(a["centroids"], b["centroids"]))
        self.assertEqual(a["n_iter"], b["n_iter"])
        self.assertEqual(sum(a["sizes"]), x.shape[0])
        self.assertEqual(len(a["sizes"]), 5)
        self.assertTrue(np.isfinite(a["inertia"]))


class TestLogitLens(unittest.TestCase):
    """T3：logit lens 形状与一致率范围。"""

    def setUp(self):
        from transformers import GPT2Config, GPT2LMHeadModel

        torch.manual_seed(0)
        cfg = GPT2Config(vocab_size=64, n_positions=32, n_embd=16, n_layer=2,
                         n_head=2, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
        self.model = GPT2LMHeadModel(cfg).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.batches = [[list(range(4, 20)), list(range(5, 21))]]

    def test_shapes_and_ranges(self):
        lens = TV.logit_lens(self.model, self.batches, "cpu", seed=20261021)
        n = self.model.config.n_layer + 1
        self.assertEqual(len(lens["depths"]), n)
        self.assertEqual(len(lens["agreement"]), n)
        self.assertEqual(len(lens["shuffled"]["agreement"]), n)
        for v in lens["agreement"]:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)
        for v in lens["target_agreement"]:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)
        # 最终层与自身比较 ⇒ 一致率必为 1
        self.assertAlmostEqual(lens["agreement"][-1], 1.0, places=12)
        self.assertEqual(lens["n_positions"], 2 * (20 - 4 - 1))
        self.assertIn(lens["first_depth_ge_0.5"], [None] + list(range(n)))
        self.assertEqual(sorted(lens["shuffled"]["perm"]), list(range(n)))

    def test_token_loss_matches_hf_mean(self):
        stats = TV.token_loss_stats(self.model, self.batches, "cpu",
                                    self.model.config.vocab_size)
        self.assertEqual(stats["n_positions"], 2 * (20 - 4 - 1))
        self.assertAlmostEqual(stats["mean_loss"], stats["hf_mean_loss"], places=5)


class NumpyOracleIndependence(unittest.TestCase):
    """PY-1 的 A 类例外：`numpy_split_stats` 是 Rust 覆盖计数的**独立参照**，不是待修违例。

    把它改成走 IR 公式，`cross_check_coverage` 就变成 Rust 与 Rust 比——永远通过，
    Rust 的 `atlas tokens` 统计从此没有第二个引擎作证（依据 work/py1_triage_20261102.md
    A 类与 2026-11-01 ResearchReviewer 对 05-E1 的纠正：参照与本体必须是两个引擎）。

    2026-11-06：这些夹具本来就只被本测试消费（生产调用方 `probe_tokens.py` 从未落地），
    已移出生产模块 `atlas_runtime/tokenview.py`，住在本文件同目录的 `tokenview_oracle.py`。
    PY 闸扫生产代码，不住在生产模块里的验证夹具不是债——但**移位置不等于可以改成
    走 IR**：本类测试是这条登记的护栏，谁把它“优化”掉，这里先红。
    """

    def test_oracle_does_not_delegate_to_the_rust_evaluation_channel(self):
        import ast
        import inspect

        banned = {"evaluate", "batch_values", "ir_eval", "subprocess", "ATLAS_BIN"}
        for fn in (TV.numpy_split_stats, TV.numpy_token_counts):
            tree = ast.parse(inspect.getsource(fn))
            names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
            self.assertFalse(names & banned,
                             "%s 必须留在 numpy 侧独立复算，不能调用求值通道：%s"
                             % (fn.__name__, sorted(names & banned)))
        self.assertTrue(hasattr(TV, "numpy_split_stats"), "独立参照被删除会让交叉校验失去对照引擎")
        # 夹具必须住在 tests/：移回生产模块会让 PY-1 重新把它记成待修债。
        self.assertIn("tests", inspect.getsourcefile(TV),
                      "独立参照应住在 atlas_runtime/tests/，不应回到生产模块")

    def test_oracle_matches_hand_computed_values(self):
        """期望值由人算（第三来源），既不来自 numpy 也不来自 Rust。"""
        streams = [[1, 2, 2, 3], [2, 3, 3]]      # id1×1、id2×3、id3×3 ⇒ 共 7 个 token
        stats = TV.numpy_split_stats(streams, vocab_size=5, top_k=3)
        self.assertEqual(stats["files"], 2)
        self.assertEqual(stats["n_tokens"], 7)
        self.assertEqual(stats["n_unique"], 3)
        self.assertEqual(stats["hapax_count"], 1)                 # 只有 id1 出现一次
        self.assertAlmostEqual(stats["hapax_ratio"], 1 / 3, places=12)
        self.assertEqual(stats["n_bigrams"], 5)                   # 3 + 2，跨文件不接续
        self.assertAlmostEqual(stats["top_bigram_share"], 2 / 5, places=12)
        # 计数同为 3 的 id 按 id 升序排（lexsort 的次序是口径的一部分，钉住它防止漂）
        self.assertEqual([(t["id"], t["count"]) for t in stats["top_tokens"]],
                         [(2, 3), (3, 3), (1, 1)])
        self.assertEqual([(b["a"], b["b"], b["count"]) for b in stats["top_bigrams"]][0],
                         (2, 3, 2))

    def test_cross_check_compares_python_against_rust_not_against_itself(self):
        """`cross_check_coverage` 的两侧必须来自不同引擎，且改坏一侧必须大声失败。"""
        py_split = {"n_tokens": 6, "n_unique": 3, "hapax_count": 1, "n_bigrams": 5,
                    "hapax_ratio": 1 / 3, "top_bigram_share": 2 / 5,
                    "top_tokens": [{"id": 2, "count": 3}],
                    "top_bigrams": [{"a": 2, "b": 3, "count": 2}]}
        py = {"train": dict(py_split), "holdout": dict(py_split)}
        rust = {"schema": TV.SCHEMA_COVERAGE,
                "train": dict(py_split), "holdout": dict(py_split)}
        TV.cross_check_coverage(py, rust)                     # 一致 ⇒ 不抛
        broken = json.loads(json.dumps(rust))
        broken["train"]["n_unique"] = 4
        with self.assertRaises(ValueError):
            TV.cross_check_coverage(py, broken)


if __name__ == "__main__":
    unittest.main(verbosity=2)
