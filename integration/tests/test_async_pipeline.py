import json
import os
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("ATLAS_BIN") or str(ROOT / ".atlas-bin" / ("atlas.exe" if os.name == "nt" else "atlas")))


def compare_step(step_id, depends_on=()):
    step = {
        "id": step_id,
        "kind": "worker",
        "request": {
            "op": "distribution_compare",
            "repetitions": [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
        },
    }
    if depends_on:
        step["depends_on"] = list(depends_on)
    return step


@unittest.skipUnless(BIN.is_file(), "requires native Atlas")
class AsyncPipelineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.env = dict(
            os.environ, ATLAS_ROOT=str(ROOT), ATLAS_WORK=str(self.tmp / "work")
        )

    def cli(self, *args, timeout=180):
        return subprocess.run(
            [str(BIN), "agent", *map(str, args), "--root", str(self.tmp / "tasks"), "--json"],
            cwd=ROOT,
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf8",
            check=False,
            timeout=timeout,
        )

    def create(self, task_id, steps):
        path = self.tmp / f"{task_id}.json"
        path.write_text(
            json.dumps(
                {
                    "schema": "atlas.agent_task_request/1",
                    "id": task_id,
                    "goal": "async pipeline verification",
                    "budget": len(steps) + 2,
                    "steps": steps,
                }
            ),
            encoding="utf8",
        )
        created = self.cli("create", path)
        self.assertEqual(created.returncode, 0, created.stderr)

    def values(self, task_id, step_ids):
        out = {}
        for step_id in step_ids:
            result = self.cli("result", task_id, step_id, "--value")
            self.assertEqual(result.returncode, 0, result.stderr)
            out[step_id] = json.loads(result.stdout)
        return out

    def test_parallel_batch_matches_serial_outputs(self):
        steps = [
            compare_step("a"),
            compare_step("b"),
            compare_step("c"),
            compare_step("d", depends_on=["a"]),
        ]
        self.create("serial", steps)
        self.create("parallel", steps)
        serial = self.cli("run", "serial")
        self.assertEqual(serial.returncode, 0, serial.stderr)
        parallel = self.cli("run", "parallel", "--parallel", "3")
        self.assertEqual(parallel.returncode, 0, parallel.stderr)
        self.assertEqual(json.loads(parallel.stdout)["status"], "completed")
        ids = ["a", "b", "c", "d"]
        self.assertEqual(self.values("serial", ids), self.values("parallel", ids))

    def test_kill_then_resume_reproduces_outputs(self):
        slow = {
            "id": "slow",
            "kind": "worker",
            "request": {
                "op": "distribution_compare",
                "repetitions": [
                    [[float((i * 7 + r * 13) % 11) for i in range(12)] for r in range(6000)]
                    for _ in range(6)
                ],
            },
        }
        fast = compare_step("fast")
        self.create("control", [slow, fast])
        self.create("victim", [slow, fast])
        control = self.cli("run", "control", timeout=600)
        self.assertEqual(control.returncode, 0, control.stderr)

        runner = subprocess.Popen(
            [str(BIN), "agent", "run", "victim", "--root", str(self.tmp / "tasks"), "--json"],
            cwd=ROOT,
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            # taskkill /T 杀的是进程树；POSIX 上要有自己的进程组才能整棵树杀掉，
            # 否则 killpg 会把测试自己一起带走。
            start_new_session=(os.name != "nt"),
        )
        try:
            deadline = time.monotonic() + 120
            running = False
            while time.monotonic() < deadline:
                shown = self.cli("show", "victim")
                info = json.loads(shown.stdout)
                attempts = [
                    step["attempts"][-1]
                    for step in info["steps"]
                    if step["attempts"]
                ]
                if any(a["status"] == "running" for a in attempts):
                    running = True
                    break
                if info["status"] == "completed":
                    break
                time.sleep(0.05)
            if running:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(runner.pid)],
                        capture_output=True,
                        check=False,
                    )
                else:
                    # /F = SIGKILL，/T = 进程树（runner 已在自己的进程组里）。
                    os.killpg(os.getpgid(runner.pid), signal.SIGKILL)
            runner.wait(timeout=30)
        finally:
            if runner.poll() is None:
                runner.kill()
                runner.wait(timeout=30)
        shown = json.loads(self.cli("show", "victim").stdout)
        if running:
            self.assertIn(
                shown["status"], ("needs_attention", "ready", "interrupted", "running")
            )
        resumed = self.cli("run", "victim", "--resume", timeout=600)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertEqual(json.loads(resumed.stdout)["status"], "completed")
        self.assertEqual(
            self.values("control", ["slow", "fast"]),
            self.values("victim", ["slow", "fast"]),
        )

    def test_watch_cursor_drains_without_duplicates(self):
        self.create("watched", [compare_step("a"), compare_step("b")])
        started = self.cli("run", "watched", "--background")
        self.assertEqual(started.returncode, 0, started.stderr)
        cursor = self.tmp / "cursor.json"
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            info = json.loads(self.cli("show", "watched").stdout)
            if info["status"] == "completed":
                break
            time.sleep(0.1)
        first = self.cli("watch", "watched", "--cursor-file", cursor)
        self.assertEqual(first.returncode, 0, first.stderr)
        events = [json.loads(line) for line in first.stdout.splitlines() if line.strip()]
        self.assertTrue(any(event["kind"] == "task" for event in events))
        second = self.cli("watch", "watched", "--cursor-file", cursor)
        self.assertEqual(second.returncode, 0, second.stderr)
        again = [json.loads(line) for line in second.stdout.splitlines() if line.strip()]
        self.assertEqual(again, [])
        self.assertTrue(cursor.is_file())

    def test_mcp_exposes_watch_tool(self):
        self.create("mcp", [compare_step("a")])
        self.cli("run", "mcp")
        server = subprocess.Popen(
            [str(BIN), "agent", "serve", "--root", str(self.tmp / "tasks")],
            cwd=ROOT,
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf8",
        )
        try:
            def send(payload):
                server.stdin.write(json.dumps(payload) + "\n")
                server.stdin.flush()

            def receive(request_id):
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    line = server.stdout.readline()
                    if not line:
                        self.fail("MCP server closed stdout")
                    message = json.loads(line)
                    if message.get("id") == request_id:
                        return message
                self.fail("MCP response timeout")

            send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "0"},
                    },
                }
            )
            receive(1)
            send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            tools = receive(2)["result"]["tools"]
            names = {tool["name"] for tool in tools}
            self.assertIn("atlas_watch", names)
            self.assertEqual(len(names), 8)
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "atlas_watch", "arguments": {"id": "mcp"}},
                }
            )
            reply = receive(3)
            payload = json.loads(reply["result"]["content"][0]["text"])
            self.assertEqual(payload["status"], "completed")
            self.assertTrue(any(event["kind"] == "task" for event in payload["events"]))
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "atlas_watch",
                        "arguments": {"id": "mcp", "cursor": payload["next_cursor"]},
                    },
                }
            )
            again = json.loads(receive(4)["result"]["content"][0]["text"])
            self.assertEqual(again["events"], [])
        finally:
            server.kill()
            server.wait(timeout=30)


if __name__ == "__main__":
    unittest.main()