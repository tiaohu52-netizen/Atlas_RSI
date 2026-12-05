"""Exercise the registered reference graph, resident program, bounded Agent and portable patches."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
module = importlib.util.spec_from_file_location(
    "cooperative_example", ROOT / "examples/cooperative_edit.py"
)
example = importlib.util.module_from_spec(module)
module.loader.exec_module(example)
BIN = Path(os.environ.get("ATLAS_BIN") or ROOT / "target/debug" / ("atlas.exe" if os.name == "nt" else "atlas"))


def fixture():
    rows = []

    def row(ident, split, role, tokens, target, round_num=None):
        r = {
            "id": ident,
            "split": split,
            "role": role,
            "group": role,
            "weight": 1.0,
            "tokens": tokens,
            "position": len(tokens) - 2,
            "target": target,
        }
        if round_num:
            r["round"] = round_num
        rows.append(r)

    observed = {"kind": "observed", "length": 1}
    for n, first in enumerate([3, 4, 5]):
        row("fit-goal" + str(n), "fit", "goal", [first, 1, 2], observed)
    row("fit-retain", "fit", "retain", [3, 7, 6], observed)
    row("validation-goal", "validation", "goal", [8, 1, 2], {"kind": "ideal_distribution"})
    row("validation-retain", "validation", "retain", [8, 7, 6], {"kind": "ideal_trajectory"})
    for n in (1, 2):
        row(f"audit-g{n}", "audit", "goal", [8 + n, 1, 2], observed, n)
        row(f"audit-r{n}", "audit", "retain", [8 + n, 7, 6], observed, n)
    return {
        "id": "typed-fixture",
        "goal": "increase held-out target likelihood",
        "source": "native integration test",
        "created_at": "2026-11-20",
        "tokenizer_id": "fixture-token-frame",
        "declaration_hash": "fixture-config",
        "vocab_size": 16,
        "fingerprint_chunk_bytes": 128,
        "prompt": [3, 1],
        "regions": [
            {"id": "left", "parameter": "lm_head.weight", "rows": [2, 3], "cols": [0, 4]},
            {"id": "right", "parameter": "lm_head.weight", "rows": [2, 3], "cols": [4, 8]},
        ],
        "cases": rows,
        "search": {"scales": [0.05, 0.1], "rank": 1, "max_order": 2, "relative_cutoff": 1e-6},
        "policy": {
            "min_gain": 1e-5,
            "numeric_tolerance": 1e-6,
            "max_case_regression": 0.30,
            "max_group_regression": 0.30,
            "max_global_regression": 0.30,
        },
        "budget": {"max_forwards": 80, "max_backwards": 8, "max_elements": 8, "max_candidates": 6},
        "reference": {
            "model_order": 2,
            "trajectory_order": 1,
            "cap": 2,
            "threshold": 0.25,
            "bootstrap_resamples": 4,
            "min_separation": 0.1,
        },
    }


@unittest.skipUnless(BIN.is_file(), "build Atlas first")
class CooperativeAgentTest(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        temp = tempfile.TemporaryDirectory(prefix="atlas-cooperative-test-")
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.root = self.out / "agent"
        self.path = self.out / "checkpoint"
        torch.manual_seed(19)
        LlamaForCausalLM(
            LlamaConfig(
                vocab_size=16,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=40,
                tie_word_embeddings=False,
            )
        ).eval().save_pretrained(self.path)
        self.model = "hf:" + str(self.path)
        env = dict(
            os.environ,
            ATLAS_ROOT=str(ROOT),
            ATLAS_PYTHON=sys.executable,
            HF_HUB_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        self.host = subprocess.Popen(
            [str(BIN), "workspace", "--headless", "--root", str(self.root)],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
        )

        def stop():
            self.host.terminate()
            self.host.wait(timeout=20)
            self.host.stdout.close()

        self.addCleanup(stop)
        self.assertTrue(self.host.stdout.readline().strip().startswith("http://127.0.0.1:"))
        self.agent = example.Agent(BIN, self.root)

    def test_two_rounds_from_typed_reference_outputs_and_byte_exact_restart(self):
        spec = fixture()
        summary, expected, patches = example.run(
            BIN, self.root, self.model, spec, self.out / "study", include_logits=True
        )
        self.assertEqual(summary["evolution"]["adopted"], 2, summary)
        self.assertEqual(summary["evolution"]["stopped"], "round_limit")
        self.assertEqual(
            [p["parent_chain"] for p in patches], [summary["base_model_digest"], patches[0]["child_chain"]]
        )
        for num in (1, 2):
            trial = self.agent.command("result", summary["task"], f"trial-{num}", "--value")["cooperation"]
            self.assertEqual(trial["origin_revision"], 0)
            self.assertTrue(trial["audit"]["selected"])
            self.assertTrue(trial["validation"]["interactions"])
            self.assertEqual(trial["counters"]["candidates"], 6)
        fresh = self.agent.live(
            "open", model=self.model, input_ids=spec["prompt"], fingerprint_chunk_bytes=64, device="cpu"
        )
        fresh = self.agent.live("step", **example.boundary(fresh))
        try:
            with self.assertRaises(RuntimeError):
                self.agent.live("restore", **example.boundary(fresh), patch=patches[1], max_bytes=64)
            for patch in patches:
                fresh = self.agent.live("restore", **example.boundary(fresh), patch=patch, max_bytes=64)
            replay = self.agent.live("step", **example.boundary(fresh), include_logits=True)
            self.assertEqual(replay["weight_chain"], summary["weight_chain"])
            self.assertEqual(replay["logits"], expected["logits"])
            self.assertEqual(replay["token"], expected["token"])
        finally:
            self.agent.live(
                "close", **example.boundary(self.agent.live("status", session=fresh["session"]))
            )

    def test_rejection_is_a_completed_no_write_and_stops_the_cycle(self):
        spec = fixture()
        spec["policy"]["min_gain"] = 1e5
        summary, _, patches = example.run(BIN, self.root, self.model, spec, self.out / "negative")
        self.assertEqual(summary["next_revision"], 0)
        self.assertEqual(patches, [])
        self.assertEqual(summary["evolution"]["stopped"], "rejected")
        task = self.agent.command("show", summary["task"])
        self.assertEqual(task["used"], 2)
        trial = self.agent.command("result", summary["task"], "trial-1", "--value")["cooperation"]
        self.assertIsNone(trial["proposal"])
        self.assertIsNone(trial["audit"])

    def test_typed_task_round_trip_and_native_mcp_evolution(self):
        spec = fixture()
        live = self.agent.live(
            "open", model=self.model, input_ids=spec["prompt"], device="cpu", fingerprint_chunk_bytes=128
        )
        try:
            live = self.agent.live("step", **example.boundary(live))
            steps, _ = example.reference_steps(spec, live, "typed-graph")
            steps.extend(
                [
                    {
                        "kind": "live",
                        "id": "trial",
                        "request": {
                            "action": "cooperate",
                            **example.boundary(live),
                            "study": example.previous("study-1", "atlas.cooperative_edit_study/1"),
                        },
                    },
                    {
                        "kind": "invoke",
                        "id": "replay",
                        "invocation": {
                            "operation": "recursion.edit_decision",
                            "inputs": {
                                "request": {
                                    "kind": "step",
                                    "step": "trial",
                                    "pointer": "/measurements/validation",
                                    "schema": "atlas.cooperative_decision_request/1",
                                }
                            },
                        },
                    },
                ]
            )
            task_id = "typed-graph"
            self.agent.command(
                "create",
                "-",
                data={
                    "schema": "atlas.agent_task_request/1",
                    "id": task_id,
                    "goal": "recompute the live decision",
                    "budget": len(steps),
                    "steps": steps,
                },
            )
            task = self.agent.command("run", task_id)
            self.assertEqual(task["status"], "completed", task)
            results = {step["id"]: step["attempts"][-1] for step in task["steps"]}
            report = self.agent.command("result", task_id, "trial", "--value")["cooperation"]
            decision = self.agent.command("result", task_id, "replay", "--value")
            self.assertEqual(decision, report["validation"])
            cycle = {
                "schema": "atlas.cooperative_edit_cycle/1",
                "id": "mcp-cycle",
                "goal": "adopt one independently audited update",
                **example.boundary(live),
                "rounds": [results["study-1"]["binding"]],
                "save_patches": True,
                "max_forwards": spec["budget"]["max_forwards"],
                "max_backwards": spec["budget"]["max_backwards"],
            }
            request = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "atlas_task", "arguments": {"action": "evolve", **cycle}},
            }
            rpc = subprocess.run(
                [str(BIN), "agent", "serve", "--root", str(self.root)],
                cwd=ROOT,
                input=json.dumps(request),
                text=True,
                encoding="utf-8",
                capture_output=True,
                timeout=60,
                check=True,
            )
            reply = json.loads(rpc.stdout)["result"]
            self.assertFalse(reply["isError"], reply)
            finished = self.agent.wait("mcp-cycle", 120)
            self.assertEqual(finished["evolution"]["adopted"], 1, finished)
            patch = self.agent.command("result", "mcp-cycle", "adopt-1", "--value")["patch"]
            current = self.agent.live("status", session=live["session"])
            self.assertEqual(
                (current["position"], current["revision"], current["weight_chain"]),
                (live["position"], 1, patch["child_chain"]),
            )
        finally:
            self.agent.live("close", **example.boundary(self.agent.live("status", session=live["session"])))
