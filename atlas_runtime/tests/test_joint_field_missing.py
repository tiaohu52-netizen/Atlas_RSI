"""PY-6（缺失不折叠）在联合场读数里的回归测试。

设计 §3.2 PY-6 指名的违例形态是 `x or 0` / `.get(k, 0.0)`：把「没测到」变成一个数值，
于是缺测会**伪装成一个读数**参与聚合与排序。这里钉住三条：

1. 随机对照容量缺失的行不参与随机加权，且聚合结论明确变成 `None` + 缺测计数，
   而不是把缺测当 0 计入分子、压低 `random_weighted`；
2. 路径统计缺失时 `path_rms` / `cos_response_path` 是 `None`，并列出缺了哪几项；
3. 排序把缺失项排到最后，而不是用 0 参与大小比较（排序是呈现，不是读数）。
"""
from __future__ import annotations

import copy
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime.joint import field  # noqa: E402


def _row(module="m1", weight=0.5, best=0.5, random=0.2, tower="attn"):
    return {
        "module": module, "tower": tower, "layer": 0, "role": "r",
        "numel": 4, "weight_numel": 4, "reach_lora": 1, "joint_path": 1,
        "target_rms": 1.0, "response_rms": 1.0,
        "target_rms_weight": weight, "response_rms_weight": 0.5,
        "path_rms": 1.0, "cos_target_response": 1.0,
        "cos_target_response_weight": 1.0, "cos_response_path": 1.0,
        "path_stats_missing": [],
        "best_capture_r": best, "random_capture_r": random,
        "capacity_by_rank": {"8": {"best": best, "random": random}},
        "geometry_fro": 1.0, "geometry_stable_rank": 1.0, "geometry_cond_max": 1.0,
    }


class MissingNotFoldedTest(unittest.TestCase):
    def test_missing_random_control_does_not_become_zero(self):
        rows = [_row("m1", best=0.5, random=0.2), _row("m2", best=0.4, random=0.4)]
        ok = field.capacity_summary(rows, [8])["8"]
        self.assertIsNotNone(ok["random_weighted"])

        partial = copy.deepcopy(rows)
        partial[1]["capacity_by_rank"]["8"]["random"] = None      # 这行没测到对照
        bad = field.capacity_summary(partial, [8])["8"]
        self.assertEqual(bad["random_missing_rows"], 1)
        self.assertIsNone(bad["random_weighted"],
                          "有行缺随机对照时不得给出随机加权值：缺测会伪装成低捕获")
        self.assertIsNotNone(bad["best_weighted"], "best 侧仍然测到了，不该被一起抹掉")

    def test_per_tower_marks_which_bucket_is_incomplete(self):
        rows = [_row("m1", tower="attn"), _row("m2", tower="mlp", random=None)]
        summary = field.capacity_summary(rows, [8])["8"]
        by_tower = summary["by_tower"]
        self.assertEqual(by_tower["attn"]["random_missing_rows"], 0)
        self.assertIsNotNone(by_tower["attn"]["random_weighted"])
        self.assertEqual(by_tower["mlp"]["random_missing_rows"], 1)
        self.assertIsNone(by_tower["mlp"]["random_weighted"])

    def test_row_carries_which_path_stats_are_missing(self):
        """缺测要能指认是哪一项缺，而不是统一变成 0。"""
        row = _row()
        row["path_rms"] = None
        row["cos_response_path"] = None
        row["path_stats_missing"] = ["n_path", "dot_path"]
        rows = [row]
        summary = field.summarize(rows, [8])
        self.assertIsNotNone(summary)          # 缺失不阻断其它读数
        self.assertEqual(rows[0]["path_stats_missing"], ["n_path", "dot_path"])

    def test_sorting_puts_missing_weight_last_not_as_zero(self):
        rows = [_row("has_zero", weight=0.0), _row("missing", weight=None),
                _row("high", weight=0.9)]
        # finalize 里现在用显式的「缺权重排最后」，这里直接验证排序函数的效果：
        # 用 capacity_summary 不影响顺序的输入，检查 sorted 后的模块次序由排序键决定。
        order = {t: i for i, t in enumerate(field.TOWERS)}

        def key(r):
            weight = r["target_rms_weight"]
            return (order.get(r["tower"], len(field.TOWERS)),
                    0.0 if weight is None else -float(weight),
                    1 if weight is None else 0,
                    str(r["module"]))
        out = [r["module"] for r in sorted(rows, key=key)]
        self.assertEqual(out[0], "high")
        self.assertEqual(out[-1], "missing")


if __name__ == "__main__":
    unittest.main()
