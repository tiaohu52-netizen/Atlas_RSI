"""清单里的参数/层数计数：没声明就是没声明，不许折成一个看起来像数的 0。

`atlas_runtime/weights.py::structure_to_declaration` 与
`atlas_runtime/declaration.py::upgrade_declaration` 一起把扫描出来的事实铸成
`atlas.model_manifest/1`。原来三处写着 `structure.get("n_params", 0)` 这类缺省，两处写着
`blk["params"] += int(t.get("params") or 0)` —— 后果不是数字难看：清单会**声称**
「这个模型 0 个参数」或「这一层参数量就是这些」，而那其实是「有 N 个张量没报参数量」。
本轮新加的清单契约（`model_manifest.roles_and_counts_consistent`）只能看出账面自相矛盾，
看不出「0 是缺省造出来的」这一层。
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atlas_runtime import declaration as DECL                    # noqa: E402
from atlas_runtime.weights import structure_to_declaration       # noqa: E402


def _structure(**over):
    base = {
        "origin": "/models/unit.gguf", "kind": "gguf", "architecture": "unknown",
        "n_params": 12, "n_layers": 1, "n_unmapped": 0, "unmapped": [],
        "layers": [{"index": 0, "params": 12,
                    "blocks": {"norm-like": {"role": "norm-like", "params": 12,
                                             "tensors": ["blk.0.norm.weight"]}}}],
        "root_blocks": {}, "is_moe": False, "weight_hash": "sha256:deadbeef",
    }
    base.update(over)
    return base


class ManifestCountsMustBeDeclared(unittest.TestCase):
    def test_missing_counts_fail_loudly_instead_of_claiming_zero(self):
        """Rust 的 `WeightStructure` 总是声明这三个字段；哪个不声明就是上游出了问题。"""
        for key in ("n_params", "n_layers", "n_unmapped"):
            with self.subTest(missing=key):
                broken = {name: value for name, value in _structure().items() if name != key}
                with self.assertRaises(KeyError):
                    structure_to_declaration(broken)

    def test_declared_counts_are_carried_and_roles_summed(self):
        decl = structure_to_declaration(_structure())
        self.assertEqual(decl["n_params"], 12)
        self.assertEqual(decl["n_layers"], 1)
        self.assertEqual(decl["role_params"], {"norm-like": 12})
        self.assertEqual(decl["structure"]["n_unmapped"], 0)

    def test_repeated_roles_accumulate_rather_than_overwrite(self):
        """`defaultdict` 那条加法：同一角色出现在两块与两层都只累加一次，不覆盖。"""
        structure = _structure(layers=[
            {"index": 0, "params": 6,
             "blocks": {"norm-like": {"role": "norm-like", "params": 6,
                                      "tensors": ["blk.0.norm.weight"]}}},
            {"index": 1, "params": 6,
             "blocks": {"norm-like": {"role": "norm-like", "params": 6,
                                      "tensors": ["blk.1.norm.weight"]}}},
        ], n_params=12)
        decl = structure_to_declaration(structure)
        self.assertEqual(decl["role_params"]["norm-like"], 12)
        self.assertEqual(len(decl["roles"]["norm-like"]), 2)


class UndeclaredTensorParamsStayVisible(unittest.TestCase):
    def _manifest(self, tree):
        return {"schema": "atlas.declaration/1", "name": "old-v1", "tree": tree}

    def test_undeclared_params_are_counted_as_a_gap_not_as_zero(self):
        tree = [{"name": "model.layers.0.q_proj", "role": "attention-like", "params": 8},
                {"name": "model.layers.0.k_proj", "role": "attention-like"}]
        upgraded = DECL.upgrade_declaration(self._manifest(tree))
        layer = upgraded["structure"]["layers"][0]
        block = layer["blocks"]["attention-like"]
        self.assertEqual(block["n_tensors"], 2)
        self.assertEqual(block["params"], 8, "只有声明过的那张张量参与求和")
        self.assertEqual(block["params_missing"], 1)
        self.assertEqual(layer["params_missing"], 1)
        self.assertEqual(layer["params"], 8, "层合计也不得把缺失当成 0 后再声称它是全量")

    def test_all_declared_leaves_no_phantom_gap(self):
        upgraded = DECL.upgrade_declaration(self._manifest(
            [{"name": "model.layers.0.q_proj", "role": "attention-like", "params": 8}]))
        layer = upgraded["structure"]["layers"][0]
        self.assertEqual(layer["params_missing"], 0)
        self.assertEqual(layer["blocks"]["attention-like"]["params"], 8)

    def test_role_table_prints_a_missing_total_as_unknown(self):
        """`role_table` 以前把没声明的总数印成 `0` —— 与「真的 0 参数」不可分辨。"""
        self.assertIn("total params: ?", DECL.role_table({"roles": {}}))
        self.assertIn("total params: 12", DECL.role_table({"n_params": 12, "roles": {}}))


if __name__ == "__main__":
    unittest.main()
