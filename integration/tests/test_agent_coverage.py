"""Check Agent discovery and scientific calls through the real CLI and MCP."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
ATLAS = Path(os.environ.get("ATLAS_BIN") or
             ROOT / "target/debug" / ("atlas.exe" if os.name == "nt" else "atlas"))


@unittest.skipUnless(ATLAS.is_file(), "build the Atlas CLI first")
class AgentCoverageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="atlas-coverage-")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.env = dict(os.environ, ATLAS_ROOT=str(ROOT), ATLAS_WORK=str(self.tmp / "work"),
                        ATLAS_STORE=str(self.tmp / "store"))

    def cli(self, *args, data=None):
        proc = subprocess.run([str(ATLAS), *map(str, args)], cwd=ROOT, env=self.env,
                              input=json.dumps(data) if data is not None else None,
                              capture_output=True, text=True, encoding="utf-8", timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def tool(self, name, **args):
        call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": name, "arguments": args}}
        result = self.cli("agent", "serve", data=call)["result"]
        self.assertFalse(result["isError"], result["structuredContent"])
        return result["structuredContent"]

    def test_coverage_uses_the_same_catalog_planner_and_worker(self):
        inventory = self.tool("atlas_catalog", coverage=True)
        self.assertEqual(inventory, self.cli("agent", "coverage", "--json"))
        operations = self.tool("atlas_catalog")["operations"]
        ids = {op["id"] for op in operations}
        declared = inventory["catalog"]["operations"]
        self.assertCountEqual(declared, ids)
        eligible = set(inventory["planner"]["eligible"])
        self.assertIn("model.inspect", eligible)
        self.assertNotIn("model.edit", eligible)
        self.assertNotIn("capability.cooperate", eligible)
        self.assertEqual(eligible | set(inventory["planner"]["explicit_only"]), ids)
        self.assertEqual(inventory["worker"]["status"], "observed")
        self.assertCountEqual(inventory["worker"]["operations"],
                              [path.stem.removeprefix("worker_op_") for path in (ROOT / "python").glob("worker_op_*.py")])
        self.assertIn("machine", inventory["cli"]["groups"])
        dispatch = (ROOT / "crates/atlas-cli/src/main.rs").read_text(encoding="utf-8").split("match cmd {", 1)[1]
        groups = {group for branch in re.findall(r'^ {8}("[^\n]+?)\s*=>', dispatch, re.M)
                  for group in re.findall(r'"([a-z][a-z_-]*)"', branch) if group != "help"}
        self.assertEqual(set(inventory["cli"]["groups"]), groups)
        schemas = inventory["schemas"]
        self.assertEqual(sum(len(schemas[key]) for key in
                             ("input_only", "output_only", "input_and_output", "no_assembly_port")),
                         schemas["registered_count"])
        self.assertNotIn("rsi.exhaustive", eligible)
        self.env["ATLAS_WORKER"] = str(self.tmp / "missing.py")
        partial = self.tool("atlas_catalog", coverage=True)
        self.assertEqual(partial["worker"]["status"], "needs_backend")
        self.assertIsNone(partial["worker"]["operations"])
        # 没有 Worker 就没有 worker 操作条目：清单退回基础操作集合，不留假条目。
        base_ids = {op for op in ids if not op.startswith("worker.")}
        self.assertCountEqual(partial["catalog"]["operations"], base_ids)

    def test_saved_research_and_checker_use_the_same_immutable_model_store(self):
        task = json.loads((ROOT / "fixtures/model_program/bf16-task.json").read_text(encoding="utf-8"))
        created = self.tool("atlas_invoke", invocation=task["steps"][0]["invocation"])
        seed = created["output"]
        request = {"schema": "atlas.cooperation_request/1", "mode": "evaluate",
                   "inputs": {"model": seed}, "targets": ["atlas.model_version/1"],
                   "max_solves": 12, "max_routes": 4}
        task_id = "coverage:inspect"
        self.tool("atlas_task", action="create", request={
            "schema": "atlas.agent_task_request/1", "id": task_id, "goal": "Inspect stored tensor addresses",
            "budget": 1, "solve": request,
        })
        self.cli("agent", "run", task_id, "--json")
        report = self.cli("agent", "result", task_id, "capability.cooperate", "--value")
        self.assertTrue(any((route.get("output") or {}).get("schema") == "atlas.model_version/1"
                            for route in report["routes"]), report["routes"])
        self.assertTrue(self.tool("atlas_check", artifact=report)["ok"])
        other = self.tmp / "unrelated-store"
        other.mkdir()
        self.assertFalse(self.tool("atlas_check", artifact=report, store=str(other))["ok"])

    def test_projection_matches_the_scientific_cli(self):
        path = ROOT / "fixtures/cooperation/trajectory-projection.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        operation = self.tool("atlas_invoke", invocation={
            "operation": "rsi.project", "inputs": {
                "request": {"kind": "inline", "value": {"schema": value["schema"], "value": value}},
            },
        })
        self.assertEqual(operation["status"], "ready", operation)
        self.assertEqual(operation["output"]["value"], self.cli("rsi", "project", path))
