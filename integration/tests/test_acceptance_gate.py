#!/usr/bin/env python3
"""Negative regression tests for scripts/acceptance_gate.py bypasses."""
import os
import json
import subprocess
import sys
import tempfile
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / "scripts" / "acceptance_gate.py"
ATLAS_BIN = Path(os.environ.get("ATLAS_BIN") or ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas"))
BASELINE = ROOT / "acceptance_debt_baseline.json"
SPEC = importlib.util.spec_from_file_location("acceptance_gate", GATE)
ACCEPTANCE_GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ACCEPTANCE_GATE)


class AcceptanceGateNegativeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmpdir = Path(self.tmp.name)
        self.baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

    def run_gate(self, ledger, before=None):
        after = self.tmpdir / "after.json"
        after.write_text(json.dumps(ledger), encoding="utf-8")
        cmd = [str(ATLAS_BIN), "tool", "acceptance_gate", "--after", str(after)]
        if before is not None:
            before_path = self.tmpdir / "before.json"
            before_path.write_text(json.dumps(before), encoding="utf-8")
            cmd += ["--before", str(before_path)]
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)

    def resolved_candidate(self):
        candidate = json.loads(json.dumps(self.baseline))
        entry = candidate["entries"][0]
        entry["status"] = "resolved"
        entry["evidence"] = "atlas_runtime/tests/test_gguf_adapter.py"
        entry["resolved_by"] = "atlas_runtime/tests/test_gguf_adapter.py"
        return candidate

    def test_forged_evidence_paths_fail(self):
        candidate = self.resolved_candidate()
        candidate["entries"][0]["evidence"] = "does/not/exist.py"
        candidate["entries"][0]["resolved_by"] = "does/not/exist.py"
        result = self.run_gate(candidate)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("evidence file does not exist", result.stdout)

    def test_empty_ledger_fails(self):
        result = self.run_gate({"schema": "atlas.acceptance_debt/1", "entries": []})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("non-empty array", result.stdout)

    def test_caller_cannot_supply_favorable_before(self):
        candidate = self.resolved_candidate()
        favorable = json.loads(json.dumps(candidate))
        result = self.run_gate(candidate, before=favorable)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("differs from canonical", result.stdout)

    def test_ledger_only_resolution_does_not_establish_project(self):
        candidate = json.loads(json.dumps(self.baseline))
        for entry in candidate["entries"]:
            entry["status"] = "resolved"
            entry["evidence"] = "atlas_runtime/tests/test_gguf_adapter.py"
            entry["resolved_by"] = "atlas_runtime/tests/test_gguf_adapter.py"
        result = self.run_gate(candidate)
        self.assertNotEqual(result.returncode, 0)
        report = json.loads(result.stdout)
        self.assertFalse(report["ok"])
        self.assertEqual(report["project_status"], "not_established")
        self.assertTrue(report["repository_unresolved"]["obligations"])

    def test_a_measurement_must_match_the_checkpoint_named_by_the_claim(self):
        candidate = self.resolved_candidate()
        entry = candidate["entries"][3]
        entry["status"] = "resolved"
        entry["evidence"] = "fixtures/specimen_lab/evidence/four_axis_response.json"
        entry["resolved_by"] = "fixtures/specimen_lab/evidence/four_axis_response.json"
        entry["evidence_match"] = {"/identity/checkpoint": "another-model-checkpoint"}
        result = self.run_gate(candidate)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not bound to the declared observations", result.stdout)

    def test_constructed_models_can_establish_measurements_on_the_declared_object(self):
        path = "fixtures/specimen_lab/evidence/four_axis_response.json"
        record = json.loads((ROOT/path).read_bytes())
        entry = dict(evidence=path, resolved_by=path, status="resolved", gate="G3",
                     claim="实际模型的四轴响应", evidence_match={"/identity/checkpoint":record["identity"]["checkpoint"],
                     "/context/estimator":record["context"]["estimator"]})
        errors = []
        ACCEPTANCE_GATE.verify_references(entry, "study", errors)
        self.assertEqual(errors, [])

    def test_canonical_baseline_is_comparison_only(self):
        scanned = ACCEPTANCE_GATE.unresolved_workspace()
        self.assertFalse(any(item["source"] == "acceptance_debt_baseline.json" for item in scanned["acceptance_debt"]))

    def test_superseded_historical_ledger_is_not_current_debt(self):
        path = self.tmpdir / "historical" / "old.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"schema": "atlas.obligation_ledger/1", "obligations": [{"id": "old", "status": "open", "unresolved": ["old"]}]}), encoding="utf-8")
        active = self.tmpdir / "active.json"
        active.write_text(json.dumps({"schema": "atlas.obligation_ledger/1", "lifecycle": "superseded", "obligations": [{"id": "old", "status": "open", "unresolved": ["old"]}]}), encoding="utf-8")
        self.assertEqual(ACCEPTANCE_GATE.unresolved_workspace(self.tmpdir), {"acceptance_debt": [], "obligations": []})

    def test_active_ledger_remains_current_debt(self):
        path = self.tmpdir / "active.json"
        path.write_text(json.dumps({"schema": "atlas.obligation_ledger/1", "obligations": [{"id": "open", "status": "open", "unresolved": ["replication"]}]}), encoding="utf-8")
        result = ACCEPTANCE_GATE.unresolved_workspace(self.tmpdir)
        self.assertEqual(result["obligations"][0]["id"], "open")


    def _new_entry(self, debt_id, status, evidence):
        return {"debt_id": debt_id, "gate": "G1", "status": status,
                "claim": "GGUF adapter reads tensor bytes for the declared surface",
                "evidence": evidence, "resolved_by": evidence if status == "resolved" else "",
                "resolution": "close it", "owner": "model-adapters",
                "introduced_by": "review-2026-12-04", "parent_debt": None}

    def test_new_unresolved_debt_id_is_forbidden(self):
        candidate = json.loads(json.dumps(self.baseline))
        candidate["entries"].append(self._new_entry("G1.brand_new_gap", "needs_backend",
                                                  "atlas_runtime/tests/test_gguf_adapter.py"))
        result = self.run_gate(candidate)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("new unresolved debt ids are forbidden: G1.brand_new_gap", result.stdout)

    def test_new_resolved_debt_id_must_still_bind_its_evidence(self):
        candidate = json.loads(json.dumps(self.baseline))
        candidate["entries"].append(self._new_entry("G1.found_and_fixed", "resolved",
                                                  "does/not/exist.py"))
        result = self.run_gate(candidate)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("evidence file does not exist", result.stdout)
        self.assertNotIn("new unresolved debt ids are forbidden", result.stdout)

    def test_new_resolved_debt_id_with_bound_evidence_passes_the_new_id_rule(self):
        candidate = json.loads(json.dumps(self.baseline))
        candidate["entries"].append(self._new_entry("G1.found_and_fixed", "resolved",
                                                  "atlas_runtime/tests/test_gguf_adapter.py"))
        result = self.run_gate(candidate)
        report = json.loads(result.stdout)
        self.assertNotIn("new unresolved debt ids are forbidden", result.stdout)
        self.assertFalse([e for e in report["errors"] if "G1.found_and_fixed" in e],
                         report["errors"])

    def test_unreadable_ledger_is_current_debt(self):
        """读不出来的账本不是「没有债务」：截断的 JSON 必须记成未解决记录。"""
        path = self.tmpdir / "broken.json"
        path.write_text('{"schema": "atlas.obligation_ledger/1", "obligations": [{"id": "real.debt",'
                        ' "status": "unresolved"}]', encoding="utf-8")
        result = ACCEPTANCE_GATE.unresolved_workspace(self.tmpdir)
        self.assertTrue(result["obligations"], "读不出来的账本必须算未解决债务")
        self.assertEqual(result["obligations"][0]["source"], "broken.json")
        self.assertEqual(result["obligations"][0]["status"], "unreadable")

    def test_non_object_json_is_not_a_ledger(self):
        """合法 JSON 但不是对象：账本必须是带 schema 的对象，这是正面判定而非读取失败。"""
        path = self.tmpdir / "array.json"
        path.write_text('[1, 2, 3]', encoding="utf-8")
        self.assertEqual(ACCEPTANCE_GATE.unresolved_workspace(self.tmpdir),
                         {"acceptance_debt": [], "obligations": []})

if __name__ == "__main__":
    unittest.main()
