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


if __name__ == "__main__":
    unittest.main()
