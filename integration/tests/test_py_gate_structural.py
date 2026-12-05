"""PY-5 判据的结构自测：证明「精确化」不是「缩窄」。

真违规形态必须仍被抓到；数据契约字段名必须不再被误报。
"""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import py_standard_gate as gate  # noqa: E402

# 词表必须取自**真实基线**：用一句合成词表的自测只能证明「扫描器会响」，
# 证明不了基线里那 46 个 token 还能响。名字迁到数据表后生产代码基线长期为 0，
# 正需要下面这条逐 token 的活性测试兜住「词表已死但无人发现」。
VOCAB = gate.json.loads(
    (ROOT / "integration" / "python_standard_baseline.json").read_text(encoding="utf-8")
)["py5_literals"]


def hits(source: str) -> list:
    return gate.scan_py_5(ast.parse(source), "probe.py", VOCAB)


class Py5StructuralTest(unittest.TestCase):
    def test_real_recognition_is_still_reported(self) -> None:
        self.assertTrue(hits('f = getattr(model, "layers.0", None)'))
        self.assertTrue(hits('if re.search(r"model\\.layers\\.(\\d+)", name): pass'))
        self.assertTrue(hits('if name.endswith("self_attn.o_proj"): pass'))

    def test_module_level_name_table_used_in_comparison_is_reported(self) -> None:
        self.assertTrue(hits(
            'ROLES = ["attn", "mlp"]\n'
            'def pick(name):\n'
            '    return name in ROLES\n'))

    def test_contract_field_names_are_not_reported(self) -> None:
        self.assertEqual(hits('doc = {"n_layers": 3, "attn_frame": 1}'), [])
        self.assertEqual(hits('KINDS = ("atlas.plan/1", "atlas.query/1")\nprint(KINDS)'), [])

    def test_data_table_exports_are_not_reported(self) -> None:
        self.assertEqual(hits(
            'from atlas_runtime.py_discipline import recognition\n'
            'f = getattr(m, recognition("conv_update_fn"), None)\n'), [])

    def test_spec_prefix_table_is_reported(self) -> None:
        """以 `:` 结尾的 spec 前缀也是词表条目：拿它去认类名就是按名字判能力。"""
        self.assertTrue(hits('KINDS = ("hf:", "hfcfg:")\nprint(KINDS)'))

    def test_every_vocabulary_token_can_still_fire(self) -> None:
        """词表活性：基线里每个 token 都必须仍能被识别上下文命中。

        名字迁到 `data/py_discipline.json` 之后，生产代码里已无字面量，
        PY-5 的扫描基线长期为 0。若某个 token 的边界判据被改坏（例如
        `_py5_token_hit` 收紧成整词匹配），基线仍是 0，没有人会发现。
        这里逐个 token 证明它仍然命中，把「词表已死」变成一条会失败的断言。
        """
        dead = [tok for tok in VOCAB
                if not hits('f = getattr(m, "%s")' % tok)]
        self.assertEqual(dead, [], "这些词表 token 已无法命中：%r" % (dead,))


class Py1ScopeTest(unittest.TestCase):
    def test_nested_functions_have_their_own_scope(self) -> None:
        source = (
            "def outer():\n"
            "    def inner(x):\n"
            "        return x.mean()\n"
            "    return inner\n")
        hits = gate.scan_py_1(ast.parse(source), "probe.py")
        # inner 自己算了派生量并 return，必须报在 inner 名下；
        # outer 只是把 inner 返回出去，不算 outer 的派生量。
        self.assertTrue(hits, "inner 的 direct return 必须报")
        self.assertTrue(all("inner()" in h.evidence for h in hits),
                        [h.evidence for h in hits])
        self.assertFalse(any("outer()" in h.evidence for h in hits),
                         [h.evidence for h in hits])

    def test_direct_derived_value_is_still_reported(self) -> None:
        source = (
            "def measure(xs):\n"
            "    total = sum(xs) / len(xs)\n"
            "    return total\n")
        self.assertTrue(gate.scan_py_1(ast.parse(source), "probe.py"),
                        "本函数里直接算的派生量仍必须报")

    def test_direct_return_is_reported_even_without_assignment(self) -> None:
        """零赋值函数里的 direct return 也必须报。

        旧实现把 direct-return 检查放在 `if not tainted: continue` 之后，
        于是 `return x.mean()` 这种函数永远不被检查，而闸文档声称会抓。
        """
        for source in ("def measure(x):\n    return x.mean()\n",
                       "def measure(x):\n    return np.mean(x)\n",
                       "def measure(x):\n    return x.sum()\n"):
            hits = gate.scan_py_1(ast.parse(source), "probe.py")
            self.assertTrue(hits, "direct return 派生量必须报：%r" % source)
            self.assertIn("return expression", hits[0].evidence)

    def test_direct_return_of_display_text_is_not_reported(self) -> None:
        """整条 return 产出文本时，里面那点算术是展示换算，不是 L2 读数。"""
        self.assertEqual(
            gate.scan_py_1(ast.parse('def f(x):\n    return f"{x.mean()}"\n'), "probe.py"),
            [])


class Py9ScopeTest(unittest.TestCase):
    def _required(self):
        return {"op_measure": {"model_digest": ["model_digest", "model_sha256"]}}

    def test_missing_receipt_fields_are_reported_for_op_modules(self) -> None:
        """缺回执字段的 op_* 必须被 PY-9 抓到（不论它在哪个模块）。"""
        required = self._required()
        src = "def op_measure(session, req):\n    return [{'done': {'n_rows': 1}}]\n"
        hits = gate.scan_py_9(ast.parse(src), "python/worker_op_measure.py", required)
        self.assertTrue(hits, "缺回执字段的 op_* 必须被 PY-9 抓到")
        self.assertTrue(any("ir_digest" in h.evidence or "model_digest" in h.evidence
                            for h in hits), [h.evidence for h in hits])

    def test_ping_and_non_measurement_ops_are_exempt(self) -> None:
        src = "def op_ping(session):\n    return [{'done': {}}]\n"
        self.assertEqual(gate.scan_py_9(ast.parse(src), "python/worker_op_ping.py", {}), [])

    def test_scan_file_applies_py9_outside_the_dispatch_entry(self) -> None:
        """Only the method's explicitly selected receipt fields apply."""
        import tempfile
        baseline = gate.load_baseline(ROOT / "integration" / "python_standard_baseline.json")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "worker_op_probe.py"
            p.write_text("def op_probe(session, req):\n"
                         "    return [{'done': {'n_rows': 1}}]\n", encoding="utf-8")
            self.assertFalse(any(v.rule == "PY-9" for v in gate.scan_file(
                p, "python/worker_op_probe.py", Path(td), baseline)))
            baseline["py9_contracts"] = {"python/worker_op_probe.py": {"op_probe": {"model": ["model_digest"]}}}
            hits = gate.scan_file(p, "python/worker_op_probe.py", Path(td), baseline)
        self.assertTrue(any(v.rule == "PY-9" for v in hits),
                        "非总入口的 op 模块也必须过 PY-9；得到 %r" % [v._asdict() for v in hits])


class Py4StructuralTest(unittest.TestCase):
    # 收窄后的契约（2026-11-14）：PY-4 只对「命中能力词表的表 / 分派链」触发。
    # 词表本身是数据（baseline `py5_literals`）；这里用词表里的真词做真阳性夹具。
    VOCAB = ("q_proj", "k_proj", "v_proj", "mlp", "router")

    def args(self):
        return ("probe.py", 24, 3, [], list(self.VOCAB))

    def test_real_name_dispatch_is_reported(self) -> None:
        source = (
            "def run(op, x):\n"
            "    if op == \"q_proj\": return fa(x)\n"
            "    elif op == \"k_proj\": return fb(x)\n"
            "    elif op == \"v_proj\": return fc(x)\n"
            "    return x\n")
        self.assertTrue(gate.scan_py_4(ast.parse(source), *self.args()),
                        "不同分支调用不同函数就是按名字分派，必须报")

    def test_data_selection_is_not_reported(self) -> None:
        source = (
            "def pick(scope, rows):\n"
            "    if scope == \"train\": out = rows\n"
            "    elif scope == \"test\": out = rows[:1]\n"
            "    elif scope == \"all\": out = rows\n"
            "    return out\n")
        self.assertEqual(gate.scan_py_4(ast.parse(source), *self.args()), [],
                         "只选择数据子集不是第二门语言")

    def test_operator_table_and_in_dispatch_still_reported(self) -> None:
        self.assertTrue(
            gate.scan_py_4(ast.parse('OPS = ("q_proj", "k_proj", "v_proj", "mlp")\n'),
                           *self.args()),
            "模块级能力名名单仍必须报")
        source = (
            "def run(op, x):\n"
            "    if op in {\"q_proj\", \"k_proj\"}: return fa(x)\n"
            "    elif op in {\"v_proj\", \"mlp\"}: return fb(x)\n"
            "    elif op in {\"router\", \"other\"}: return fc(x)\n"
            "    return x\n")
        self.assertTrue(gate.scan_py_4(ast.parse(source), *self.args()),
                        "名单比较分派也必须报")

    def test_api_modes_and_protocol_vocabularies_are_not_reported(self) -> None:
        """收窄的反向锁：op 自己的 API 模式 / 协议词表合法放行。

        约束这类只产生成本（激励「把词表搬进 JSON 躲闸」），不产生防护——
        真实失败类（selfexpr 式第二语言 / 按模型名判能力）以词表命中为判据。
        """
        for source in ("MODES = ('vector', 'hvp', 'norm')\n",
                       "STATUSES = ('done', 'failed', 'skipped')\n"):
            self.assertFalse(gate.scan_py_4(ast.parse(source), *self.args()),
                             "API/协议词表不是能力名表：%s" % source)
        source = (
            "def bind(policy):\n"
            "    if policy == \"refresh\": return bind_refresh()\n"
            "    elif policy == \"first_kv\": return bind_first()\n"
            "    elif policy == \"first_output\": return bind_output()\n")
        self.assertFalse(gate.scan_py_4(ast.parse(source), *self.args()),
                         "op 本地策略选择链不是按模型名分派")


class PyRuleCoverageTest(unittest.TestCase):
    """每条 PY 规则都要有「真违规必须被抓」的自测。

    没有自测的规则可能空转：PY-9 曾只扫总入口（atlas_worker.py 里没有 op_*），
    基线为零却无人发现。纪律规则 `gate_rules_have_self_tests` 会强制这条覆盖。
    """

    def test_py3_training_step_is_reported(self) -> None:
        for source in ("def f(opt):\n    opt.zero_grad()\n",
                       "def f(x):\n    x.backward()\n",
                       "def f(optimizer):\n    optimizer.step()\n"):
            self.assertTrue(gate.scan_py_3(ast.parse(source), "probe.py"), source)

    def test_py6_missing_fold_is_reported(self) -> None:
        for source in ("def f(x):\n    return x or 0\n",
                       "def f(d):\n    return d.get('k', 0.0)\n",
                       "def f(x):\n    return np.nan_to_num(x)\n"):
            self.assertTrue(gate.scan_py_6(ast.parse(source), "probe.py"), source)

    def test_py7_handwritten_schema_id_is_reported(self) -> None:
        src = 'X = "atlas.bundle/2"\n'
        hits = gate.scan_py_7_py(ast.parse(src), "probe.py", [src], [], [])
        self.assertTrue(hits, "手写 schema id 必须报")

    def test_py8_second_entry_is_reported(self) -> None:
        src = "if __name__ == '__main__':\n    pass\n"
        hits = gate.scan_py_8(ast.parse(src), "probe.py", "python/atlas_worker.py")
        self.assertTrue(hits, "非 worker 入口的第二进程入口必须报")

    def test_py10_mega_module_and_heavy_dep_are_reported(self) -> None:
        text = "\n".join(["# pad"] * 900)
        hits = gate.scan_py_10(ast.parse("x = 1\n"), "probe.py", text,
                               {"max_lines": 800})
        self.assertTrue(hits, "超过 max_lines 的巨石必须报")
        heavy = "import torch\n"
        hits = gate.scan_py_10(ast.parse(heavy), "probe.py", heavy,
                               {"max_lines": 800, "py10_heavy_deps": ["torch"]})
        self.assertTrue(hits, "模块级重依赖必须报")

class Py6ChannelGuardTest(unittest.TestCase):
    """W162：入参不是无条件豁免——只有同函数内的显式非 None 守卫才成立调用方通道。

    Python 入参可以是 None；`x or 0` 正是把缺失折成 0。收紧后三条基本形态全报，
    同时给守卫形态留出可执行、可审查的豁免，并用 break-it 锁住「守卫必须支配折叠点」。
    """

    def _reported(self, source: str) -> bool:
        return bool(gate.scan_py_6(ast.parse(source), "probe.py"))

    def test_bare_parameter_folds_are_reported(self) -> None:
        for source in ("def f(x):\n    return x or 0\n",
                       "def f(d):\n    return d.get('k', 0.0)\n",
                       "def f(d):\n    return d['k'] or 0\n"):
            self.assertTrue(self._reported(source), source)

    def test_explicit_non_none_guard_is_a_channel(self) -> None:
        for source in ("def f(x):\n    assert x is not None\n    return x or 0\n",
                       "def f(x):\n    if x is None:\n        raise ValueError('x')\n"
                       "    return x or 0\n",
                       "def f(x):\n    if x is not None:\n        return x or 0\n"
                       "    return None\n",
                       "def f(d):\n    assert d is not None\n    return d['k'] or 0\n"):
            self.assertFalse(self._reported(source), source)

    def test_guard_must_dominate_the_fold(self) -> None:
        """break-it：不支配折叠点的守卫不得豁免（收紧判据不是开后门）。"""
        for source in ("def f(x, flag):\n    if flag:\n        assert x is not None\n"
                       "    return x or 0\n",
                       "def f(x):\n    assert other is not None\n    return x or 0\n",
                       "def f(x):\n    r = x or 0\n    assert x is not None\n    return r\n",
                       "def f(x):\n    if x is None:\n        print('none')\n"
                       "    return x or 0\n"):
            self.assertTrue(self._reported(source), source)

    def test_closure_parameter_is_not_exempted_by_the_outer_guard(self) -> None:
        source = ("def outer(x):\n"
                  "    assert x is not None\n"
                  "    def inner():\n"
                  "        return x or 0\n"
                  "    return inner\n")
        self.assertTrue(self._reported(source), source)


class UnparseableSourceTest(unittest.TestCase):
    """语法错误不是「零违例」：闸门必须点名无法解析的文件并失败。"""

    BROKEN = "def f(:\n    return 1\n"
    CLEAN = "def f():\n    return 1\n"

    def _root(self, source: str) -> Path:
        import tempfile
        root = Path(tempfile.mkdtemp(prefix="py-gate-unparseable-"))
        (root / "atlas_runtime").mkdir()
        (root / "atlas_runtime" / "broken.py").write_text(source, encoding="utf-8")
        return root

    def _baseline(self, root: Path) -> Path:
        baseline = root / "baseline.json"
        baseline.write_text(gate.json.dumps(
            {"roots": ["atlas_runtime"], "known_violations": [], "enforced_rules": []}),
            encoding="utf-8")
        return baseline

    def test_scan_all_reports_unparseable_files(self) -> None:
        root = self._root(self.BROKEN)
        report = gate.scan_all(root, {"roots": ["atlas_runtime"], "known_violations": []})
        self.assertTrue(report["unparseable"], "无法解析的文件必须被点名")
        self.assertEqual(report["unparseable"][0]["path"], "atlas_runtime/broken.py")

    def test_main_fails_when_a_source_file_cannot_be_parsed(self) -> None:
        root = self._root(self.BROKEN)
        self.assertEqual(gate.main(["--root", str(root), "--baseline", str(self._baseline(root))]), 1)

    def test_parseable_tree_still_passes(self) -> None:
        root = self._root(self.CLEAN)
        self.assertEqual(gate.main(["--root", str(root), "--baseline", str(self._baseline(root))]), 0)


if __name__ == "__main__":
    unittest.main()
