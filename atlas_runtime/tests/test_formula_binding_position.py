"""绑定位置判定自测：注释、note、映射键不是绑定；求值实参与 formula_bindings 值才是。

纪律规则 formula_execution_has_single_source 曾经把「模块文本里任意子串出现」当成
绑定，把 id 写进注释或映射键就能机械变绿。这里的用例把判定钉在**位置**上：
真实台账的 87 条必须全绿，R12 取证里的声明型引用必须红。
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from atlas_runtime import discipline as engine
from atlas_runtime import formula_binding

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "integration" / "formula_single_source_manifest.json"
EXCLUDE = ["tests", "tests.rs"]
SUFFIXES = [".rs"]


def _bound(source: str, marker: str = "atlas_compute::eval_scalar") -> set:
    return formula_binding.binding_ids([source], [marker])


def _module_bound(declared: str, marker: str = "atlas_compute::eval_scalar") -> set:
    files = engine._module_files(declared, EXCLUDE, SUFFIXES)
    return formula_binding.binding_ids([engine._text(path) for _rel, path in files], [marker])


class SyntheticBindingPositionTest(unittest.TestCase):
    def test_comment_only_id_is_not_a_binding(self) -> None:
        source = (
            "/// 公式 demo_rate 的数学定义在登记处，本函数只做端口换算。\n"
            "// 这里提到 demo_rate 也不算绑定。\n"
            "fn scale(r: f64) -> f64 { r * 2.0 }\n"
        )
        self.assertNotIn("demo_rate", _bound(source))

    def test_note_string_mention_is_not_a_binding(self) -> None:
        source = 'fn f() { let _ = json!({"note": "demo_rate 只是说明文字"}); }\n'
        self.assertNotIn("demo_rate", _bound(source))

    def test_mapping_key_is_not_a_binding(self) -> None:
        source = (
            'fn f() { let _ = json!({"formula_bindings": {'
            '"demo_rate": "mc_demo_rate"}}); }\n'
        )
        bound = _bound(source)
        self.assertNotIn("demo_rate", bound)
        self.assertIn("mc_demo_rate", bound)

    def test_eval_first_argument_is_a_binding(self) -> None:
        source = 'fn f(r: f64) { let _ = eval_scalar("demo_rate", &[r]); }\n'
        self.assertIn("demo_rate", _bound(source))

    def test_library_eval_first_argument_is_a_binding(self) -> None:
        source = (
            'fn f(r: f64) { let _ = atlas_formula::library()'
            '.eval("demo_rate", &[atlas_formula::Value::Scalar(r)]); }\n'
        )
        self.assertIn("demo_rate", _bound(source))

    def test_declared_binding_value_is_a_binding(self) -> None:
        source = (
            'fn f() -> serde_json::Value { json!({"formula_bindings": {'
            '"rate": "demo_rate"}}) }\n'
        )
        self.assertIn("demo_rate", _bound(source))

    def test_inserted_declared_binding_value_is_a_binding(self) -> None:
        source = (
            "fn f() { let mut formula_bindings = serde_json::Map::new();\n"
            '    formula_bindings.insert("rate".into(), json!("demo_rate")); }\n'
        )
        self.assertIn("demo_rate", _bound(source))

    def test_constant_reached_from_eval_is_a_binding(self) -> None:
        source = (
            'const DEMO_RATE: &str = "demo_rate";\n'
            "fn f(r: f64) { let _ = eval_scalar(DEMO_RATE, &[r]); }\n"
        )
        self.assertIn("demo_rate", _bound(source))

    def test_constant_without_eval_is_not_a_binding(self) -> None:
        source = 'const DEMO_RATE: &str = "demo_rate";\n'
        self.assertNotIn("demo_rate", _bound(source))

    def test_wrapper_argument_position_is_a_binding(self) -> None:
        source = (
            "fn measure(output: &mut f64, formula: &str, value: f64) {\n"
            "    let result = atlas_compute::eval_finite_scalar("
            "formula, &[atlas_formula::Value::Scalar(value)]);\n"
            "    *output = result.unwrap();\n"
            "}\n"
            'fn run() { let mut out = 0.0; measure(&mut out, "demo_rate", 1.0); }\n'
        )
        self.assertIn("demo_rate", _bound(source))

    def test_local_shadow_of_evaluator_name_is_not_a_binding(self) -> None:
        source = (
            'fn eval_scalar(name: &str) -> f64 { name.len() as f64 }\n'
            'fn f() { let _ = eval_scalar("demo_rate"); }\n'
        )
        self.assertNotIn("demo_rate", _bound(source))

    def test_inline_test_module_is_not_a_production_binding(self) -> None:
        source = (
            "fn f(r: f64) -> f64 { r }\n"
            "#[cfg(test)]\n"
            "mod tests {\n"
            "    #[test]\n"
            '    fn checks() { let _ = eval_scalar("demo_rate", &[]); }\n'
            "}\n"
        )
        self.assertNotIn("demo_rate", _bound(source))

    def test_chained_wrapper_fixpoint_is_a_binding(self) -> None:
        source = (
            "fn scalar(name: &str) -> f64 { "
            "atlas_compute::eval_scalar(name, &[]).unwrap() }\n"
            "fn scalars(name: &str) -> f64 { scalar(name) }\n"
            'fn f() { let _ = scalars("demo_rate"); }\n'
        )
        self.assertIn("demo_rate", _bound(source))


class RepositoryManifestBindingTest(unittest.TestCase):
    def test_every_registered_formula_id_resolves_to_a_binding_position(self) -> None:
        entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertTrue(entries, "公式单一实现清单为空")
        for entry in entries:
            bound = _module_bound(entry["source"], entry.get("binding_marker", "library().eval"))
            missing = [fid for fid in entry["formula_ids"] if fid not in bound]
            self.assertEqual(
                missing, [],
                "%s 的 formula_id 不在绑定位置：%s" % (entry["source"], missing))

    def test_precision_counts_declared_only_in_cost_are_not_bindings(self) -> None:
        bound = _module_bound("crates/atlas-cost/src/cost")
        for fid in ("cost_matmul_flops", "cost_matmul_bytes",
                    "io_naive_matmul_q", "io_blocked_matmul_q"):
            self.assertNotIn(fid, bound)

    def test_spectral_gap_mapping_key_is_not_a_binding(self) -> None:
        cases = (("crates/atlas-mixing/src/mixing", "mc_spectral_gap"),
                 ("crates/atlas-rwalk/src/rwalk", "rwalk_spectral_gap"))
        for declared, value in cases:
            bound = _module_bound(declared)
            self.assertNotIn("spectral_gap", bound)
            self.assertIn(value, bound)


class RuleLevelBindingPositionTest(unittest.TestCase):
    """规则层自测：注释/映射键冒充绑定在 check_formula_single_source 上必须红。

    判定内核（formula_binding）的自测在上面的类里；这里驱动纪律规则本身，
    防止「解析器收紧了、规则仍用旧子串」的接线回退。
    """

    def _rule(self, tmp: Path) -> dict:
        manifest = tmp / "manifest.json"
        manifest.write_text(json.dumps([{
            "crate": "fixture",
            "source": (tmp / "fixture.rs").relative_to(ROOT).as_posix(),
            "formula_ids": ["demo_rate"],
            "binding_marker": "atlas_compute::eval_scalar",
            "shadow_patterns": [],
        }], ensure_ascii=False), encoding="utf-8")
        return {"id": "binding_position_self_test", "kind": "formula_single_source",
                "manifest": manifest.relative_to(ROOT).as_posix()}

    def test_rule_rejects_comment_only_reference(self) -> None:
        import shutil

        tmp = ROOT / "atlas_runtime" / "tests" / "_binding_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            (tmp / "fixture.rs").write_text(
                "/// 公式 demo_rate 只写在注释里；求值器标记 atlas_compute::eval_scalar。\n"
                "fn f(r: f64) -> f64 { r }\n", encoding="utf-8")
            violations = engine.check_formula_single_source(self._rule(tmp))
            self.assertTrue([v for v in violations if "demo_rate" in v["detail"]],
                            "注释里的 formula_id 不得算作绑定")
            (tmp / "fixture.rs").write_text(
                'fn f(r: f64) { let _ = atlas_compute::eval_scalar("demo_rate", &[r]); }\n',
                encoding="utf-8")
            self.assertEqual(engine.check_formula_single_source(self._rule(tmp)), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_rule_rejects_mapping_key_only_reference(self) -> None:
        import shutil

        tmp = ROOT / "atlas_runtime" / "tests" / "_binding_key_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            (tmp / "fixture.rs").write_text(
                "// 求值器标记 atlas_compute::eval_scalar。\n"
                'fn f() -> serde_json::Value { json!({"formula_bindings": '
                '{"demo_rate": "mc_demo_rate"}}) }\n', encoding="utf-8")
            violations = engine.check_formula_single_source(self._rule(tmp))
            self.assertTrue([v for v in violations if "demo_rate" in v["detail"]],
                            "formula_bindings 的键是读数名，不是绑定")
            self.assertFalse([v for v in violations if "mc_demo_rate" in v["detail"]])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
