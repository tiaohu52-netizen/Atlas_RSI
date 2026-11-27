"""The public task runner must preserve native stdout and require real typed Worker receipts."""

import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("ATLAS_BIN", "missing"))


@unittest.skipUnless(BIN.is_file(), "requires native Atlas")
class DataflowTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.env = dict(
            os.environ, ATLAS_ROOT=str(ROOT), ATLAS_WORK=str(self.tmp / "work")
        )

    def cli(self, *args):
        return subprocess.run(
            [
                str(BIN),
                "agent",
                *map(str, args),
                "--root",
                str(self.tmp / "tasks"),
                "--json",
            ],
            cwd=ROOT,
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf8",
            check=False,
            timeout=120,
        )

    def task(self, *steps):
        path = self.tmp / "request.json"
        path.write_text(
            json.dumps(
                {
                    "schema": "atlas.agent_task_request/1",
                    "id": "review",
                    "goal": "audit native data flow",
                    "budget": len(steps),
                    "steps": list(steps),
                }
            ),
            encoding="utf8",
        )
        return path

    def test_native_file_command_and_fail_closed_output(self):
        p = self.task(
            {
                "id": "signatures",
                "kind": "native",
                "group": "formula",
                "args": ["list", "--json"],
            },
            {
                "id": "wrong",
                "kind": "worker",
                "request": {"op": "ping"},
                "output_schema": "atlas.rsi_jump/1",
            },
        )
        valid = self.cli("validate", p)
        self.assertTrue(json.loads(valid.stdout)["valid"], valid.stderr)
        created = self.cli("create", p)
        self.assertEqual(created.returncode, 0, created.stderr)
        self.cli("run", "review")
        returned = self.cli("result", "review", "signatures", "--value")
        self.assertEqual(returned.returncode, 0, returned.stderr)
        self.assertIn("formula", returned.stdout)
        info = json.loads(self.cli("show", "review").stdout)
        self.assertEqual(info["steps"][-1]["attempts"][-1]["status"], "error")

    def test_collision_forward_reference_and_host_are_rejected(self):
        future = {
            "kind": "step",
            "step": "later",
            "pointer": "",
            "schema": "atlas.rsi_jump/1",
        }
        path = self.task(
            {
                "id": "collision",
                "kind": "worker",
                "request": {"op": "ping", "x": 1},
                "bindings": {"x": future},
            },
            {"id": "host", "kind": "native", "group": "workspace", "args": []},
        )
        out = self.cli("validate", path)
        parsed = json.loads(out.stdout)
        self.assertFalse(parsed["valid"])
        codes = {i["code"] for i in parsed["issues"]}
        self.assertTrue(
            {"invalid_worker_request", "unknown_step_reference", "invalid_native_group"}
            <= codes
        )

    def test_research_runs_installed_method_and_passes_its_original_value(self):
        extension = self.tmp / "lab_method.py"
        extension.write_text(
            "def echo(worker, request):\n    return request['input']\n"
            "def op_lab_rows(worker, request):\n"
            "    return [{'done': {'n_rows': 1}}, {'done': {'output': "
            "{'schema': 'application/json', 'value': request['input']}}}]\n",
            encoding="utf8",
        )
        package = self.tmp / "local_lab-1.dist-info"
        package.mkdir()
        (package / "METADATA").write_text(
            "Name: local-lab\nVersion: 1\n", encoding="utf8"
        )
        (package / "entry_points.txt").write_text(
            "[atlas.worker_ops]\nlab.echo = lab_method:echo\nlab_rows = lab_method\n",
            encoding="utf8",
        )
        self.env["PYTHONPATH"] = os.pathsep.join(
            [str(self.tmp), self.env.get("PYTHONPATH", "")]
        )
        value = {"schema": "a property in the data", "samples": [3, None, "自由"]}
        path = self.task(
            {
                "id": "read",
                "kind": "worker",
                "request": {"op": "lab_rows", "input": value},
            },
            {
                "id": "reuse",
                "kind": "worker",
                "request": {"op": "lab.echo"},
                "bindings": {
                    "input": {
                        "kind": "step",
                        "step": "read",
                        "schema": "application/json",
                        "pointer": "",
                    }
                },
            },
        )
        request = json.loads(path.read_text(encoding="utf8"))
        del request["schema"]
        path.write_text(json.dumps(request), encoding="utf8")
        started = self.cli("research", path)
        self.assertEqual(started.returncode, 0, started.stderr)
        until = time.monotonic() + 80
        while time.monotonic() < until:
            steps = json.loads(self.cli("show", "review").stdout)["steps"]
            attempts = [step["attempts"][-1] for step in steps if step["attempts"]]
            if any(a["status"] not in ("ready", "running") for a in attempts):
                self.fail(str(attempts))
            if len(attempts) == 2 and attempts[-1]["status"] == "ready":
                break
            time.sleep(0.1)
        result = self.cli("result", "review", "reuse", "--value")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), value)
