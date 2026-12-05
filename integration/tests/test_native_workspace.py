"""The desktop observation feed, native CLI and MCP share one research host and live model."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_runtime.adapters import registry

ATLAS = Path(os.environ.get("ATLAS_BIN") or
             ROOT / "target/debug" / ("atlas.exe" if os.name == "nt" else "atlas"))


@unittest.skipUnless(ATLAS.is_file(), "build the Atlas CLI first")
class NativeWorkspaceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="atlas-workspace-test-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = dict(
            os.environ, ATLAS_ROOT=str(ROOT), ATLAS_WORK=str(self.root),
            ATLAS_STORE=str(self.root / "store"), ATLAS_PYTHON=sys.executable,
            HF_HUB_OFFLINE="1", PYTHONUTF8="1",
        )
        self.server = self.process("workspace", "--headless", "--port", "0")
        self.url = self.server.stdout.readline().strip()
        self.assertTrue(self.url.startswith("http://127.0.0.1:"), self.url)

    def process(self, *args):
        proc = subprocess.Popen(
            [str(ATLAS), *args], cwd=ROOT, env=self.env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8",
        )

        def stop():
            proc.stdin.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=15)
            proc.stdout.close()

        self.addCleanup(stop)
        return proc

    def api(self, path, body=None, origin=None):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Origin": origin or self.url, "Content-Type": "application/json"}
        with urlopen(Request(self.url + path, data=data, headers=headers), timeout=180) as reply:
            return json.load(reply)

    def tool(self, name, **arguments):
        return self.api("/api/tool", {"name": name, "arguments": arguments})

    def live(self, action, **params):
        return self.api("/api/live", {"action": action, **params})

    def cli(self, *args, data=None):
        result = subprocess.run(
            [str(ATLAS), *args], input=None if data is None else json.dumps(data),
            cwd=ROOT, env=self.env, capture_output=True, text=True, encoding="utf-8", timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def await_completion(self, task_id):
        deadline = time.monotonic() + 45
        while True:
            task = self.api("/api/task?" + task_id)
            if task["status"] not in ("ready", "running") or time.monotonic() >= deadline:
                self.assertEqual(task["status"], "completed", task)
                return
            time.sleep(0.05)

    def test_agent_selects_and_runs_a_catalog_operation_in_the_native_workspace(self):
        tools = self.api("/api/tools")
        manifest = self.api("/api/environment")
        names = manifest["interfaces"]["mcp"]["tools"]
        self.assertEqual({tool["name"] for tool in tools}, set(names))
        self.assertIn("atlas_live", names)
        self.assertEqual(manifest["interfaces"]["workspace"]["url"], self.url)
        again = subprocess.run([str(ATLAS), "workspace", "--headless"], env=self.env, cwd=ROOT,
                               text=True, capture_output=True, timeout=15)
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(again.stdout.strip(), self.url)
        self.assertEqual(self.api("/")["desktop"], "atlas workspace")

        def readout(values):
            value = {
                "key": "d", "kind": "vector", "unit": "count", "shape": [2], "values": values,
                "caliber": {"estimator": "e", "rowset": "r", "n": 1, "aggregation": "mean",
                            "scope": "test", "extra": {}},
            }
            return {"kind": "inline", "value": {"schema": "atlas.explore_readout/1", "value": value}}

        typed = self.tool("atlas_invoke", invocation={
            "operation": "explore.delta", "inputs": {"a": readout([1, 2]), "b": readout([3, 5])},
        })["output"]
        self.tool("atlas_task", action="research", id="native:test", goal="求差值的符号一致性",
                  budget=1, solve={
                      "schema": "atlas.cooperation_request/1", "mode": "evaluate",
                      "inputs": {"difference": typed}, "targets": ["atlas.explore_sign_consistency/1"],
                      "max_solves": 8, "max_routes": 2,
                  })
        self.await_completion("native:test")
        report = self.tool("atlas_task", action="result", id="native:test",
                           step="capability.cooperate", part="value")["output"]
        self.assertTrue(any(route["output"] for route in report["routes"]), report)
        self.assertIn('"explore.sign"', json.dumps(report))
        self.assertTrue(self.tool("atlas_check", artifact=report)["ok"])
        with self.assertRaises(HTTPError) as denied:
            self.api("/api/tool", {"name": "atlas_environment", "arguments": {}}, "https://elsewhere.test")
        self.assertEqual(denied.exception.code, 403)

    def test_one_session_survives_browser_cli_and_mcp_handoffs(self):
        try:
            import torch
            import transformers
        except ImportError:
            self.skipTest("this test needs the Torch and Transformers model backend")
        model = os.environ.get("ATLAS_LIVE_TEST_MODEL")
        if not model:
            sample = self.root / "llama"
            torch.manual_seed(7)
            config = transformers.LlamaConfig(
                vocab_size=23, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
            )
            transformers.LlamaForCausalLM(config).save_pretrained(sample)
            model = "hf:" + str(sample)
        initial_view = self.api("/api/dynamics", {})
        opened = self.live("open", model=model, input_ids=[1, 4, 5], device="cpu",
                           observe={"modules": ["model.layers.0", "model.layers.1"], "top_k": 3})
        session = opened["session"]
        self.addCleanup(self.close_session, session)
        step = self.cli("agent", "live", "-", data={
            "action": "step", "session": session, "expected_position": 0, "expected_revision": 0,
        })
        self.assertEqual(step["position"], 1)
        anchor = self.cli("agent", "live", "-", data={
            "action": "peek", "session": session, "expected_position": 1, "expected_revision": 0,
            "distribution_reference": "capture", "include_logits": True,
        })
        self.assertEqual(anchor["tokens"], step["tokens"])

        mcp = self.process("agent", "serve")
        edit = {
            "action": "edit", "session": session, "expected_position": 1, "expected_revision": 0,
            "metric_inline_limit": 1, "journal_chunk_bytes": 12,
            "edits": [{"parameter": "model.layers.0.self_attn.v_proj.weight",
                                                 "op": "zero"}],
        }
        message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                   "params": {"name": "atlas_live", "arguments": edit}}
        mcp.stdin.write(json.dumps(message) + "\n")
        mcp.stdin.flush()
        response = json.loads(mcp.stdout.readline())["result"]
        self.assertFalse(response["isError"], response)
        self.assertEqual(response["structuredContent"]["revision"], 1)
        self.assertEqual(response["structuredContent"]["edits"][0]["rollback_storage"]["largest_transfer_bytes"], 12)
        with self.assertRaises(HTTPError):
            self.live("step", session=session, expected_position=1, expected_revision=0)
        observation = self.live("peek", session=session, expected_position=1, expected_revision=1,
                                distribution_reference="compare", include_logits=True)
        self.assertEqual(observation["tokens"], anchor["tokens"])
        a,b = (torch.tensor(x["logits"],dtype=torch.float64).log_softmax(0) for x in (anchor,observation))
        self.assertAlmostEqual(observation["distribution"]["kl_reference_to_current_nats"],
                               (a.exp()*(a-b)).sum().item(), places=12)
        after = self.live("step", session=session, expected_position=1, expected_revision=1,
                          include_logits=True)
        self.assertTrue(after["prediction_reused"])
        self.assertEqual(after["logits"], observation["logits"])
        self.assertEqual((after["revision"], after["position"]), (1, 2))
        self.assertEqual(after["tokens"][:-1], step["tokens"])

        # Independent checkpoint; the reference does not call the Atlas editor or decoder.
        checkpoint = Path(registry.declared_location("hf", model))
        oracle = transformers.AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True).float().eval()
        measured_layers = {}
        def tap(name):
            def capture(module, inputs, output):
                value = output[0] if isinstance(output, tuple) else output
                measured_layers[name] = value[0, -1].float().square().mean().sqrt().item()
            return capture
        hooks = [module.register_forward_hook(tap(name)) for name, module in oracle.named_modules()
                 if name in ("model.layers.0", "model.layers.1")]
        prefix = torch.tensor([step["tokens"]])
        with torch.inference_mode():
            original = oracle(prefix, use_cache=False).logits[0, -1]
            oracle.model.layers[0].self_attn.v_proj.weight.zero_()
            expected = oracle(prefix, use_cache=False).logits[0, -1]
        for hook in hooks:
            hook.remove()
        timeline = self.api("/api/dynamics", {"stream": initial_view["stream"],
                                             "after": initial_view["cursor"], "wait_ms": 0})
        frames = timeline["events"]
        self.assertFalse(timeline["lost"])
        self.assertEqual([f["action"] for f in frames], ["open", "step", "edit", "step"])
        self.assertEqual(frames[2]["edits"], [{"parameter": edit["edits"][0]["parameter"], "op": "zero"}])
        frame = frames[-1]
        self.assertEqual((frame["position"], frame["revision"], frame["token"]), (2, 1, after["token"]))
        self.assertIsNotNone(frame["elapsed_ms"])
        self.assertEqual(len(frame["layers"]), 2)
        for layer in frame["layers"]:
            self.assertAlmostEqual(layer["rms"], measured_layers[layer["name"]], places=6)
        for item in frame["top_logits"]:
            self.assertAlmostEqual(item["logit"], expected[item["token"]].item(), places=5)
        quiet = self.api("/api/dynamics", {"stream": timeline["stream"], "after": timeline["cursor"]})
        self.assertEqual(quiet["events"], [])
        self.assertFalse(torch.allclose(expected, original), "the edited layer must affect the logits")
        measured_first = torch.tensor(after["logits"])
        torch.testing.assert_close(measured_first, expected, atol=1e-6, rtol=1e-5)

        task_id = "session-handoff"
        self.tool("atlas_task", action="create", request={
            "schema": "atlas.agent_task_request/1", "id": task_id, "goal": "继续同一模型", "budget": 3,
            "steps": [
                {"id": "at", "kind": "live", "request": {"action": "status", "session": session}},
                {"id": "peek", "kind": "live", "after": "at", "request": {"action": "peek"}},
                {"id": "advance", "kind": "live", "after": "peek",
                 "request": {"action": "step", "include_logits": True, "reference_token": 0,
                             "hash_logits": True}},
            ],
        })
        self.tool("atlas_task", action="run", id=task_id)
        self.await_completion(task_id)
        saved = self.tool("atlas_task", action="result", id=task_id, step="advance", part="value")["output"]
        self.assertEqual((saved["session"], saved["revision"], saved["position"]), (session, 1, 3))
        self.assertTrue(saved["prediction_reused"])
        self.assertEqual(saved, self.cli("agent", "result", task_id, "advance", "--value"))
        with torch.inference_mode():
            following = oracle(torch.tensor([after["tokens"]]), use_cache=False).logits[0, -1]
        measured_following = torch.tensor(saved["logits"])
        torch.testing.assert_close(measured_following, following, atol=1e-6, rtol=1e-5)
        self.assertEqual((saved["token"], saved["reference_positions"], saved["emitted_tokens"]), (0, 1, 2))
        self.assertAlmostEqual(saved["reference_nll_nats"], -following.log_softmax(0)[0].item(), places=5)
        self.assertEqual(len(saved["full_logits_sha256"]), 64)
        observed = self.api("/api/dynamics", {"stream": timeline["stream"], "after": timeline["cursor"]})["events"][-1]
        self.assertEqual((observed["action"], observed["token_source"]), ("reference", "external_reference"))
        self.assertEqual(observed["reference_nll_nats"], saved["reference_nll_nats"])
        print(json.dumps({
            "device": "cpu", "revision": saved["revision"],
            "edit_max_abs_effect": (expected - original).abs().max().item(),
            "first_step_max_abs_error": (expected - measured_first).abs().max().item(),
            "following_step_max_abs_error": (following - measured_following).abs().max().item(),
        }))

        def competing_step(_):
            try:
                state = self.live("step", session=session, expected_position=3, expected_revision=1)
                return state["position"]
            except HTTPError as rejected:
                self.assertIn("position", rejected.read().decode())
                return None

        with ThreadPoolExecutor(2) as clients:
            self.assertCountEqual(clients.map(competing_step, range(2)), [4, None])

    def close_session(self, session):
        state = self.live("status", session=session)
        self.live("close", session=session, expected_position=state["position"],
                  expected_revision=state["revision"])

    def test_resident_research_commit_and_rejection_at_one_boundary(self):
        from atlas_runtime.cooperative_patch import next_chain
        from examples.resident_learning import known_model

        # The final normalizer bias x yields alternating +x and -x logits for every prefix.
        checkpoint = self.root / "analytic"
        known_model(checkpoint)
        opened = self.live("open", model=str(checkpoint), input_ids=[2, 4], device="cpu",
                           observe={"vocab_chunk_size": 5}, fingerprint_chunk_bytes=128)
        session = opened["session"]
        self.addCleanup(self.close_session, session)

        def boundary(state):
            return dict(session=session, expected_position=state["position"], expected_revision=state["revision"])

        step = self.live("step", **boundary(opened))
        base = self.live("peek", distribution_reference="capture", hash_logits=True, **boundary(step))
        study = dict(method="recursive_edit",
                     axes=[dict(parameter="transformer.ln_f.bias", start=0, stop=1, scale=.5)],
                     fit=[dict(prefix=[3,4],target=2)], validation=[dict(prefix=[7,9],target=8)],
                     points=[[1.]], recursion={"trials":1}, commit=True,
                     journal="disk", tile_elements=1, vocab_chunk=5)
        accepted = self.cli("agent", "live", "-", data=dict(action="research", study=study, **boundary(base)))
        self.assertEqual(accepted["tokens"], base["tokens"])
        self.assertEqual(accepted["revision"], base["revision"] + 1)
        self.assertTrue(accepted["research"]["committed"] and accepted["research"]["prediction_invalidated"])
        self.assertEqual(accepted["weight_chain"], next_chain(base["weight_chain"], accepted["research"]["edits"]))
        changed = self.live("peek", distribution_reference="compare", hash_logits=True, **boundary(accepted))
        self.assertFalse(changed["prediction_reused"])
        self.assertGreater(changed["distribution"]["kl_reference_to_current_nats"], 0.)
        self.assertNotEqual(changed["full_logits_sha256"], base["full_logits_sha256"])
        with self.assertRaises(HTTPError):
            self.live("research", study=study, **boundary(base))

        # Another +0.5 helps the even fit token and harms the odd validation token.
        protected = dict(study, validation=[dict(prefix=[7,9],target=9)])
        rejected = self.live("research", study=protected, **boundary(changed))
        self.assertFalse(rejected["research"]["committed"] or rejected["research"]["prediction_invalidated"])
        self.assertGreater(rejected["research"]["validation_candidate"], rejected["research"]["validation_before"])
        self.assertEqual(rejected["weight_chain"], changed["weight_chain"])
        self.assertEqual(rejected["revision"], changed["revision"])
        again = self.live("peek", hash_logits=True, **boundary(rejected))
        self.assertTrue(again["prediction_reused"])
        self.assertEqual(again["full_logits_sha256"], changed["full_logits_sha256"])
        advanced = self.live("step", hash_logits=True, **boundary(again))
        self.assertTrue(advanced["prediction_reused"])
        self.assertEqual(advanced["full_logits_sha256"], changed["full_logits_sha256"])
        self.assertEqual((advanced["revision"], advanced["position"]), (1, 2))

    def test_one_shot_generation_is_visible_without_converting_it_to_a_resident_session(self):
        try:
            import torch
            import transformers
        except ImportError:
            self.skipTest("this test needs the model backend")
        payload = {"op": "generate", "model": "hfcfg:llama:2:16:4",
                   "input_ids": [1, 4, 5], "max_new_tokens": 2, "use_cache": True}
        run = subprocess.run([str(ATLAS), "worker", "--device", "cpu", "--request", json.dumps(payload)],
                             cwd=ROOT, env=self.env, text=True, capture_output=True, encoding="utf-8", timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        rows = [json.loads(line) for line in run.stdout.splitlines()]
        tokens = [row["observe"]["token"] for row in rows if row.get("observe", {}).get("event") == "token"]
        self.assertEqual(len(tokens), 2)
        frames = self.api("/api/dynamics", {})["events"]
        self.assertEqual([f["token"] for f in frames if f["action"] == "step"], tokens)
        self.assertTrue(all(f["source"] == "worker.generate" for f in frames))
        self.assertEqual((frames[-1]["action"], frames[-1]["position"]), ("close", 2))
        self.assertEqual(self.live("list")["sessions"], [])
