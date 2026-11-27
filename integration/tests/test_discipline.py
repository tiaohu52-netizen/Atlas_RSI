"""纪律反向检查闸：唯一入口是 `discipline/rules.json` + `atlas_runtime.discipline`。

这里还做一条元检查：**纪律本身不得抄词表**。规则文件里不许出现
事实源声明的协议常量值、适配器声明的 scheme；检查对象必须从声明推导。
新增纪律只改规则文件，新增协议常量只改事实源声明，不需要改闸。
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any, List

from atlas_runtime import discipline as engine

ROOT = Path(__file__).resolve().parents[2]
RULES_FILE = ROOT / "discipline" / "rules.json"
CONTRACT_FILE = ROOT / "atlas_runtime" / "data" / "worker_protocol.json"


def _strings(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [item for sub in value.values() for item in _strings(sub)]
    if isinstance(value, list):
        return [item for sub in value for item in _strings(sub)]
    return []


class DisciplineReverseCheckTest(unittest.TestCase):
    def test_reverse_check_reports_no_violations(self) -> None:
        result = engine.run()
        self.assertTrue(result["ok"], "纪律反向检查发现违规：\n" + "\n".join(
            "[%s] %s: %s" % (item["rule"], item["file"], item["detail"])
            for item in result["violations"]))

    def test_every_declared_rule_has_a_checker(self) -> None:
        rules = json.loads(RULES_FILE.read_text(encoding="utf-8"))["rules"]
        result = engine.run()
        self.assertEqual(len(result["rules"]), len(rules))
        for rule in rules:
            self.assertIsNotNone(engine.checker_for(rule["kind"]),
                                 "规则 %r 的类型 %r 没有检查器" % (rule["id"], rule["kind"]))

    def test_rules_do_not_hardcode_protocol_values_or_schemes(self) -> None:
        text = RULES_FILE.read_text(encoding="utf-8")
        fact = json.loads(CONTRACT_FILE.read_text(encoding="utf-8"))
        for dotted in fact["discipline"]["single_source_values"]:
            cur = fact
            for key in dotted.split("."):
                cur = cur[key]
            for value in _strings(cur):
                if len(value) >= 4:
                    self.assertNotIn(value, text,
                                     "规则文件抄了协议常量值 %r（应从事实源推导）" % value)
        from atlas_runtime import adapters
        for row in adapters.self_index():
            declared = (row.get("extensions") or {}).get("adapter") or {}
            for scheme in declared.get("kinds") or ():
                self.assertNotIn(str(scheme), text,
                                 "规则文件抄了适配器 scheme %r" % scheme)


class FormulaExecutionBindingsTest(unittest.TestCase):
    def test_resolves_literal_aliases_and_conditional_formula_ids(self) -> None:
        from scripts.gen_formula_execution_manifest import bindings_of

        source = '''
        let first_formula = "formula_one";
        let second_formula = "formula_two";
        let (probability, exponent, probability_formula, exponent_formula) = match enabled {
            true => (value, other, "formula_probability_a", "formula_exponent_a"),
            false => (value, other, "formula_probability_b", "formula_exponent_b"),
        };
        let mut formula_bindings = json!({"initial": "formula_initial"});
        formula_bindings["appended"] = json!("formula_appended");
        formula_bindings["nested.key"] = json!("formula_nested");
        provenance: json!({
            "formula_bindings": {
                "direct": "formula_direct",
                "alias": first_formula,
                "conditional": if enabled { first_formula } else { second_formula },
                "probability": probability_formula,
                "exponent": exponent_formula,
            }
        });
        provenance_map: json!({"formula_bindings": formula_bindings})
        '''
        registered = {
            "formula_direct", "formula_one", "formula_two",
            "formula_probability_a", "formula_probability_b",
            "formula_exponent_a", "formula_exponent_b",
            "formula_initial", "formula_appended", "formula_nested",
        }
        self.assertEqual(bindings_of(source, registered), {
            "direct": "formula_direct",
            "alias": "formula_one",
            "conditional": ["formula_one", "formula_two"],
            "probability": ["formula_probability_a", "formula_probability_b"],
            "exponent": ["formula_exponent_a", "formula_exponent_b"],
            "initial": "formula_initial",
            "appended": "formula_appended",
            "nested.key": "formula_nested",
        })


class FormulaExecutionCoverageTest(unittest.TestCase):
    """§5.2 覆盖闸自测：漏项 / 空绑定 / 派生未决 / 私有求值形态都必须红。"""

    def setUp(self) -> None:
        import shutil

        self.tmp = ROOT / "integration" / "tests" / "_execution_tmp"
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.fixture = self.tmp / "fixture.rs"
        self.fixture.write_text("pub fn f() -> f64 { 1.0 }\n", encoding="utf-8")
        self.source = self.fixture.relative_to(ROOT).as_posix()
        self.migration = self.tmp / "migration.json"
        self.migration.write_text(json.dumps([{
            "crate": "fixture",
            "source": self.source,
            "formula_ids": ["demo_rate"],
            "binding_marker": "atlas_compute::eval_scalar",
        }]), encoding="utf-8")
        self.execution = self.tmp / "execution.json"

    def tearDown(self) -> None:
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)

    def _rule(self) -> dict:
        return {
            "id": "execution_coverage_self_test",
            "kind": "execution_manifest_covers_migration",
            "migration_manifest": self.migration.relative_to(ROOT).as_posix(),
            "execution_manifest": self.execution.relative_to(ROOT).as_posix(),
        }

    def _write(self, entries) -> None:
        self.execution.write_text(json.dumps({"entries": entries}), encoding="utf-8")

    def test_missing_entry_red_and_complete_entry_green(self) -> None:
        self._write([])
        self.assertTrue(engine.check_execution_manifest_covers_migration(self._rule()))
        self._write([{
            "crate": "fixture",
            "source": self.source,
            "binding_marker": "atlas_compute::eval_scalar",
            "operation_ids": ["demo.op"],
            "port_bindings": {"value": "demo_rate"},
            "unresolved": [],
        }])
        self.assertEqual(engine.check_execution_manifest_covers_migration(self._rule()), [])

    def test_empty_bindings_marker_drift_and_unresolved_are_red(self) -> None:
        good = {
            "crate": "fixture",
            "source": self.source,
            "binding_marker": "atlas_compute::eval_scalar",
            "operation_ids": ["demo.op"],
            "port_bindings": {"value": "demo_rate"},
            "unresolved": [],
        }
        for patch, needle in (
            ({"port_bindings": {}}, "缺端口绑定"),
            ({"binding_marker": "library().eval"}, "绑定标记"),
            ({"unresolved": ["formula_id demo_rate: 公式库里没有登记行"]}, "派生未决"),
            ({"operation_ids": []}, "缺 operation_id"),
        ):
            self._write([dict(good, **patch)])
            violations = engine.check_execution_manifest_covers_migration(self._rule())
            self.assertTrue(violations, patch)
            self.assertTrue(any(needle in v["detail"] for v in violations), violations)

    def test_private_executor_in_migrated_source_is_red(self) -> None:
        rule = {
            "id": "public_executor_self_test",
            "kind": "migrated_source_uses_public_executor",
            "migration_manifest": self.migration.relative_to(ROOT).as_posix(),
            "forbidden_patterns": [
                "library\\(\\)\\.eval",
                "formula_\\{name\\}_unregistered",
            ],
        }
        self.assertEqual(engine.check_migrated_source_uses_public_executor(rule), [])
        self.fixture.write_text(
            'fn f() -> Option<f64> { library().eval("demo_rate", &[]) }\n',
            encoding="utf-8",
        )
        self.assertTrue(engine.check_migrated_source_uses_public_executor(rule))


class NoSilentFallbackRatchetTest(unittest.TestCase):
    """P0-C 债务棘轮自测：冻结存量放行、新增违例必须红（闸不能空转）。"""

    def test_ratchet_freezes_existing_and_catches_new(self) -> None:
        import shutil

        tmp = ROOT / "integration" / "tests" / "_ratchet_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            fixture = tmp / "fixture.rs"
            fixture.write_text("fn a() -> f64 { x.unwrap_or(0.0) }\n", encoding="utf-8")
            rel = fixture.relative_to(ROOT).as_posix()
            rule = {
                "id": "ratchet_self_test",
                "kind": "no_silent_fallback",
                "patterns": [r"unwrap_or\(\s*0(\.0)?\s*\)"],
                "scope": [tmp.relative_to(ROOT).as_posix()],
                "exclude": [],
            }
            # 无基线：报出违例（闸能红）。
            self.assertTrue(engine.check_no_silent_fallback(rule))
            # 基线冻结存量：放行。
            baseline = tmp / "baseline.json"
            baseline.write_text(json.dumps({rel: 1}), encoding="utf-8")
            rule["baseline"] = baseline.relative_to(ROOT).as_posix()
            self.assertEqual(engine.check_no_silent_fallback(rule), [])
            # 新增违例（计数升超出基线）：必须红，不得洗成存量。
            fixture.write_text(
                "fn a() -> f64 { x.unwrap_or(0.0) }\nfn b() -> f64 { y.unwrap_or(0.0) }\n",
                encoding="utf-8",
            )
            grown = engine.check_no_silent_fallback(rule)
            self.assertTrue(grown)
            self.assertIn("超出冻结基线", grown[0]["detail"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class FormulaSingleSourceTest(unittest.TestCase):
    """P0-B §5.4 防回归闸自测：绑定缺失 / formula_id 不可解析 / 影子算式复现都必须红。"""

    def test_binding_required_and_shadow_forbidden(self) -> None:
        import shutil

        tmp = ROOT / "integration" / "tests" / "_formula_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            fixture = tmp / "fixture.rs"
            rel = fixture.relative_to(ROOT).as_posix()
            manifest = tmp / "manifest.json"
            rule = {
                "id": "formula_self_test",
                "kind": "formula_single_source",
                "manifest": manifest.relative_to(ROOT).as_posix(),
            }

            def write_manifest(shadow):
                manifest.write_text(json.dumps([{
                    "crate": "fixture",
                    "source": rel,
                    "formula_ids": ["demo_rate"],
                    "binding_marker": "library().eval",
                    "shadow_patterns": shadow,
                }]), encoding="utf-8")

            # 干净：有绑定、引用 formula_id、无影子 ⇒ 放行。
            fixture.write_text(
                'fn f(r: f64) { eval_scalar("demo_rate", &[ library().eval("demo_rate", r) ]); }\n',
                encoding="utf-8",
            )
            write_manifest(["1.0 - r"])
            self.assertEqual(engine.check_formula_single_source(rule), [])

            # 影子算式复现 ⇒ 必须红。
            fixture.write_text(
                'fn f(r: f64) { let _ = 1.0 - r; eval_scalar("demo_rate", &[ library().eval("demo_rate", r) ]); }\n',
                encoding="utf-8",
            )
            shadow_hit = engine.check_formula_single_source(rule)
            self.assertTrue(shadow_hit)
            self.assertIn("影子算式", shadow_hit[0]["detail"])

            # 缺求值器绑定 ⇒ 必须红。
            fixture.write_text('fn f(r: f64) { eval_scalar("demo_rate", &[r]); }\n', encoding="utf-8")
            no_binding = engine.check_formula_single_source(rule)
            self.assertTrue(any("缺公式求值器绑定" in v["detail"] for v in no_binding))

            # formula_id 未被生产源引用 ⇒ 绑定不可解析，必须红。
            fixture.write_text('fn f(r: f64) { library().eval("other", r); }\n', encoding="utf-8")
            unresolved = engine.check_formula_single_source(rule)
            self.assertTrue(any("不可解析" in v["detail"] for v in unresolved))

            # 空清单 ⇒ 如实报红（不空转）。
            manifest.write_text("[]", encoding="utf-8")
            self.assertTrue(engine.check_formula_single_source(rule))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()


class RefusalInventoryTest(unittest.TestCase):
    """误拒率仪表·声明半环自测（2026-11-16）：实现债拒绝显式入账、修掉即摘牌、
    未登记的新实现债必须红。"""

    def test_refusal_codes_are_classified_with_ratchet(self) -> None:
        import shutil

        tmp = ROOT / "integration" / "tests" / "_refusal_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            fixture = tmp / "fixture.rs"
            rule = {
                "id": "refusal_self_test",
                "kind": "refusal_inventory",
                "scan": [tmp.relative_to(ROOT).as_posix()],
                "exclude": [],
                "declared_implementation_debt": [],
                "declared_non_implementation": [],
            }
            # 干净放行：missing_fact 类 code（无后缀）不需要入账。
            fixture.write_text(
                'fn a() -> f64 { undetermined("n_zero: 没有样本") }\n', encoding="utf-8")
            self.assertEqual(engine.check_refusal_inventory(rule), [])

            # 新的实现债拒绝（*_not_registered）没入账 ⇒ 红。
            fixture.write_text(
                'fn a() -> f64 { undetermined("n_zero: 没有样本") }\n'
                'fn b() -> f64 { "new_feature_not_registered: 没实现".into() }\n',
                encoding="utf-8")
            undisclosed = engine.check_refusal_inventory(rule)
            self.assertTrue(undisclosed)
            self.assertIn("未登记的实现债拒绝", undisclosed[0]["detail"])
            self.assertIn("new_feature_not_registered", undisclosed[0]["detail"])

            # 入账后放行。
            rule["declared_implementation_debt"].append("new_feature_not_registered")
            self.assertEqual(engine.check_refusal_inventory(rule), [])

            # 死条目：账里的 code 在源里修掉后必须摘牌，不许留死条目。
            fixture.write_text(
                'fn a() -> f64 { undetermined("n_zero: 没有样本") }\n',
                encoding="utf-8")
            stale = engine.check_refusal_inventory(rule)
            self.assertTrue(stale)
            self.assertIn("已不存在的 code", stale[0]["detail"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
