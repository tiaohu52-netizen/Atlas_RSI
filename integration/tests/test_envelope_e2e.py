"""`envelope.assess` 经唯一入口的端到端回归。

链路只走公开接口：`atlas component invoke` 出判定产物，`atlas check` 过三层闸。
断言的不只是结论标签，还有**结论为什么是这个标签**——判定清单与谓词迹必须点名
具体要求或统计量，缺东西时保持延迟状态而不是折叠成通过。

载荷与 `scripts/probe/envelope_component_probe.py` 共用同一构造函数，不在这里抄第二份。
"""
from __future__ import annotations
import os

import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")

spec = importlib.util.spec_from_file_location(
    "envelope_probe_payloads", ROOT / "scripts" / "probe" / "envelope_component_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def invoke(operation: str, ports: dict, out_dir: Path, name: str) -> dict:
    request = {"operation": operation,
               "inputs": {key: {"kind": "inline", "value": value}
                          for key, value in ports.items()}}
    invoke_path = out_dir / f"invoke_{name}.json"
    result_path = out_dir / f"result_{name}.json"
    invoke_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run([str(BIN), "component", "invoke", str(invoke_path),
                           "--out", str(result_path)], capture_output=True, text=True)
    if not result_path.exists():
        raise AssertionError(f"{name} 没有产出结果文件：{proc.stderr.strip()[:300]}")
    return json.loads(result_path.read_text(encoding="utf-8"))


def check(path: Path) -> dict:
    proc = subprocess.run([str(BIN), "check", str(path), "--json"],
                          capture_output=True, text=True)
    if not proc.stdout.strip():
        raise AssertionError(f"atlas check 无输出：{proc.stderr.strip()[:300]}")
    return json.loads(proc.stdout)


class EnvelopeAssessEndToEnd(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def assess(self, name: str, envelope: dict, statistics: list) -> dict:
        result = invoke("envelope.assess", {"request": {
            "schema": "atlas.answerable_request/1",
            "value": probe.request(envelope, statistics),
        }}, self.tmp, name)
        self.assertEqual(result["status"], "ready",
                         f"{name} 未产出 ready：{result.get('issues')}")
        return result

    def test_answerable_names_the_satisfied_requirement(self):
        result = self.assess("ok", probe.envelope(probe.PREDICATE), [probe.READING])
        value = result["output"]["value"]
        self.assertEqual(value["status"], "answerable")
        self.assertEqual(value["satisfied"], ["r1"])
        self.assertEqual(value["missing"], [])
        self.assertEqual(result["output"]["schema"], "atlas.evidence_assessment/1")

    def test_missing_evidence_is_insufficient_with_a_named_gap(self):
        value = self.assess("gap", probe.envelope({"has": {"statistic": "ppl"}}), [])["output"]["value"]
        self.assertEqual(value["status"], "insufficient")
        self.assertEqual(value["missing"], ["r1"])
        self.assertIn("ppl", value["predicate_trace"][0]["detail"])

    def test_precision_unit_mismatch_blocks_instead_of_passing(self):
        envelope = {"schema": "atlas.answerable_envelope/1", "id": "env_ppl",
                    "problem_family": "language_modelling",
                    "target_question": {"id": "q1", "statement": "留出集困惑度是否低于 3 nats/token？"},
                    "requirements": [{
                        "id": "r1", "role": "measurement", "required": True,
                        "identity": probe.IDENTITY, "accepted_statuses": ["measured"],
                        "min_precision": {"value": 0.01, "unit": "bits_per_token"}}],
                    "predicate": probe.PREDICATE}
        value = self.assess("blocked", envelope, [probe.READING])["output"]["value"]
        self.assertEqual(value["status"], "insufficient")
        self.assertEqual(value["blocked"], ["r1"])
        self.assertEqual(value["satisfied"], [])

    def test_absent_reading_stays_undetermined_not_zero(self):
        empty = dict(probe.READING, value=None, uncertainty=None)
        value = self.assess("nodata", probe.envelope(probe.PREDICATE), [empty])["output"]["value"]
        self.assertEqual(value["status"], "undetermined")
        self.assertTrue(any("不能用于比较" in trace["detail"]
                            for trace in value["predicate_trace"]))

    def test_predicate_on_undeclared_statistic_is_invalid(self):
        value = self.assess(
            "invalid", probe.envelope({"has": {"statistic": "not_declared"}}),
            [probe.READING])["output"]["value"]
        self.assertEqual(value["status"], "invalid")

    def test_every_assessment_passes_the_three_layer_gate(self):
        for name, expected, envelope, statistics in probe.cases():
            result = invoke("envelope.assess", {"request": {
                "schema": "atlas.answerable_request/1",
                "value": probe.request(envelope, statistics)}}, self.tmp, name)
            path = self.tmp / f"result_{name}.json"
            report = check(path)
            self.assertTrue(report["ok"], f"{name} 未过闸：{[c for c in report['checks'] if not c['ok']]}")
            self.assertEqual(result["output"]["value"]["status"], expected)

    def test_recorded_verdict_can_be_re_derived_standalone(self):
        result = self.assess("standalone", probe.envelope(probe.PREDICATE), [probe.READING])
        bare = self.tmp / "bare_assessment.json"
        bare.write_text(json.dumps(result["output"]["value"], ensure_ascii=False),
                        encoding="utf-8")
        report = check(bare)
        ran = {c["name"] for c in report["checks"]}
        self.assertIn("lint:envelope.assessment_consistency", ran,
                      "反推闸门没有执行，通过与否都无意义")
        self.assertTrue(report["ok"], f"独立产物不可复算：{report['checks']}")

    def test_port_schema_mismatch_is_a_structured_error(self):
        request = {"operation": "envelope.assess", "inputs": {"request": {"kind": "inline", "value": {
            "schema": "atlas.answerable_request/2",
            "value": probe.request(probe.envelope(probe.PREDICATE), [probe.READING])}}}}
        path = self.tmp / "invoke_bad_schema.json"
        path.write_text(json.dumps(request), encoding="utf-8")
        out = self.tmp / "result_bad_schema.json"
        subprocess.run([str(BIN), "component", "invoke", str(path), "--out", str(out)],
                       capture_output=True, text=True)
        result = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "error")
        codes = {issue["code"] for issue in result["issues"]}
        self.assertIn("schema_mismatch", codes)


if __name__ == "__main__":
    unittest.main()
