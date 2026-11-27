"""可识别性证书的可证伪性：秩必须从矩阵的数值谱算出来。

设计命题：`measured_rank + gauge_dim = ambient_dim` 只有在秩是**测出来的**时候
才是证据。以前 `measured_rank = min(m, n)` 是形状假设，秩亏的种植矩阵也会被
写成满秩；这里用同形状、不同秩的两个矩阵证明证书会如实降级。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    import numpy as np

    HAVE_NUMPY = True
except Exception:  # pragma: no cover - 没有 numpy 就跳过（不是降级通过）
    HAVE_NUMPY = False


def _certificate(matrix) -> dict:
    from external.producers import model_foundry

    spec = {
        "meta": {"id": "ident.test", "tolerances": {}},
        "planted": {
            "structures": [{
                "kind": "planted_buffer",
                "location": "planted.buffer",
                "params": {"matrix": matrix},
            }]
        },
    }
    with tempfile.TemporaryDirectory() as work:
        spec_path = Path(work) / "spec.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        return model_foundry.make_identifiability(spec, spec_path)


@unittest.skipUnless(HAVE_NUMPY, "需要 numpy")
class IdentifiabilityRankTest(unittest.TestCase):
    def test_full_rank_square_is_identifiable(self):
        matrix = np.diag([1.0, 2.0, 3.0, 4.0]).tolist()
        structure = _certificate(matrix)["structures"][0]
        self.assertEqual(structure["measured_rank"], 4)
        self.assertEqual(structure["gauge_dim"], 12)
        self.assertEqual(structure["status"], "identifiable")
        self.assertEqual(structure["rank_source"], "numerical_svd")
        self.assertGreater(structure["rank_tolerance"], 0.0)

    def test_rank_deficient_matrix_degrades_the_certificate(self):
        # 同是 4×4，但秩只有 1：证书必须如实降级，不能沿用形状假设的满秩。
        matrix = (np.array([[1.0], [2.0], [3.0], [4.0]])
                  @ np.array([[1.0, 1.0, 1.0, 1.0]])).tolist()
        structure = _certificate(matrix)["structures"][0]
        self.assertEqual(structure["measured_rank"], 1)
        # 秩 1 的稳定子：两个零空间里的旋转 O(3)×O(3)。
        self.assertEqual(structure["gauge_dim"], 6)
        self.assertEqual(structure["status"], "gauge_only")

    def test_zero_matrix_has_rank_zero(self):
        structure = _certificate([[0.0, 0.0], [0.0, 0.0]])["structures"][0]
        self.assertEqual(structure["measured_rank"], 0)
        self.assertEqual(structure["gauge_dim"], 0)
        self.assertEqual(structure["status"], "gauge_only")


if __name__ == "__main__":
    unittest.main()
