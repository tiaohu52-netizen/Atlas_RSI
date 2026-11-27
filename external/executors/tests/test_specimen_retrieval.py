"""Small CPU tests; no Atlas binary, network, third-party library or implicit training."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "specimen_retrieval.py"
FIXTURE = SCRIPT.parents[2] / "fixtures/specimen_lab/retrieval-trained.json"
spec = importlib.util.spec_from_file_location("specimen_retrieval", SCRIPT)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def reference(row):
    return dict(zip(row["keys"], row["values"], strict=True))[row["query"]]


class RetrievalTests(unittest.TestCase):
    def test_last_matching_write_not_first_match_or_last_value(self):
        row = {"keys": [7, 4, 7, 1], "values": [-1, -1, 1, -1], "query": 7, "hint": -1}
        self.assertEqual(r.task_value(row), 1)
        self.assertEqual(r.forward([2.0, 0.5], row, 2.0), 1.0)
        self.assertEqual(r.forward([2.0, 0.5], row, 2.0, mask_hint=True), 2.0)
        self.assertEqual(r.forward([2.0, 0.5], row, 2.0, mask_kv=True), -1.0)
        self.assertEqual(r.forward([2.0, 0.5], dict(row, hint=1), 2.0), 3.0)
        self.assertEqual(r.forward([2.0, 0.5], dict(row, query=4), 2.0), -3.0)
        self.assertEqual(r.decision(0.0), 0)  # tie, not a correct binary answer by default

    def test_sibling_checkpoints_have_real_common_parent_and_equal_exposures(self):
        c = r.make_case(seed=17, batch_examples=4)
        t, p = c["training"], c["parent"]
        self.assertEqual(c["initial"]["weights"], [0.0, 0.0])
        self.assertEqual(p["weights"], [0.125, 0.25])
        self.assertEqual(c["without_feedback"]["weights"], [0.1484375, 0.296875])
        self.assertEqual(c["with_feedback"]["weights"], [0.2109375, 0.078125])
        self.assertEqual(p["parent_state_id"], c["initial"]["state_id"])
        for name in ("initial", "parent", "without_feedback", "with_feedback"):
            w = c[name]["weights"]
            digest = hashlib.sha256(b"last-write-kv/v1\0" + struct.pack(">ddd", c["hint_scale"], *w))
            self.assertEqual(c[name]["state_id"], "sha256:" + digest.hexdigest())
        for name in ("without_feedback", "with_feedback"):
            self.assertEqual(c[name]["parent_state_id"], p["state_id"])
            indices = t[name + "_indices"]
            self.assertEqual(len(set(indices)), t["batch_examples"])
            self.assertEqual(len(indices), c[name]["examples_seen"])
        self.assertEqual(len(t["warmup"]), p["examples_seen"])
        self.assertEqual([c[arm]["examples_seen"] for arm in ("without_feedback", "with_feedback")], [4, 4])

    def test_actual_old_model_errors_change_selection_not_just_a_policy_label(self):
        c = r.make_case(seed=17, batch_examples=4)
        t = c["training"]
        # Scores, not a hand-set 'use conflict' flag. The independent task oracle is
        # not the classifier. A strong KV parent on the SAME dev/pool goes back to FIFO.
        scores = [r.forward(c["parent"]["weights"], e, c["hint_scale"]) for e in t["development"]]
        self.assertEqual(scores, t["parent_dev_scores"])
        self.assertEqual(sum(r.decision(z) != reference(e) for z, e in zip(scores, t["development"])), 2)
        select = lambda scores: r.select_batch(t["candidates"], 4, t["development"], scores)
        self.assertEqual(select(scores), t["with_feedback_indices"])
        self.assertNotEqual(select(scores), t["without_feedback_indices"])
        strong = [r.forward([1.0, 0.0], e, c["hint_scale"]) for e in t["development"]]
        self.assertEqual(select(strong), t["without_feedback_indices"])
        # If the observed failures switch strata, so must the chosen examples.
        reverse = [-v if reference(e) == e["hint"] else v for e, v in zip(t["development"], strong)]
        self.assertEqual(select(reverse), t["without_feedback_indices"])
        self.assertEqual(r.select_batch(t["candidates"], 4), list(range(4)))

    def test_training_and_selection_have_no_held_out_keys_or_eval_only_labels(self):
        c = r.make_case(seed=17, batch_examples=4)
        t = c["training"]
        partitions = [t["warmup"], t["development"], t["candidates"], c["held_out"]]
        domains = [{key for row in part for key in row["keys"]} for part in partitions]
        for i, domain in enumerate(domains):
            for other in domains[i + 1:]:
                self.assertTrue(domain.isdisjoint(other))
        for rows in partitions:
            for row in rows:
                self.assertEqual(set(row), {"keys", "values", "query", "hint"})
        held = c["held_out"]
        self.assertEqual(len(held), 8)
        for left, right in zip(held[::2], held[1::2], strict=True):
            self.assertEqual(dict(left, hint=-left["hint"]), right)
        self.assertEqual({reference(e) for e in held}, {-1, 1})
        self.assertTrue(any(e["keys"].count(e["query"]) > 1 for e in held))
        self.assertTrue(any(e["keys"].count(e["query"]) == 1 for e in held))
        conflict = [e for e in held if e["hint"] != reference(e)]
        for arm, counts in [("parent", (0, 4, 0)), ("without_feedback", (0, 4, 0)),
                            ("with_feedback", (4, 4, 0))]:
            w = c[arm]["weights"]
            def hits(rows, **mask):
                return sum(r.decision(r.forward(w, e, c["hint_scale"], **mask)) == reference(e) for e in rows)
            self.assertEqual(tuple(hits(conflict, **m) for m in ({}, {"mask_hint": True}, {"mask_kv": True})), counts)
            self.assertEqual(hits([e for e in held if e["hint"] == reference(e)]), 4)
            # The cue-only control gets no better on the full held-out set.
            self.assertEqual(hits(held, mask_kv=True), 4)

    def test_cli_emits_the_portable_case_and_import_does_not_train(self):
        cli = [sys.executable, "-I", "-B", str(SCRIPT)]
        self.assertNotEqual(subprocess.run(cli, capture_output=True, check=False).returncode, 0)
        out = subprocess.check_output(cli + ["--seed", "17", "--batch-examples", "4", "--out", "-"])
        self.assertEqual(json.loads(out), json.loads(FIXTURE.read_text(encoding="utf-8")))
        self.assertEqual(json.loads(out), r.make_case(seed=17, batch_examples=4))
        other = r.make_case(seed=18, batch_examples=2)
        self.assertNotEqual(other["held_out"], json.loads(out)["held_out"])
        self.assertEqual(other["with_feedback"]["examples_seen"], 2)


def digest(words):
    payload = json.dumps(words, separators=(",", ":"), ensure_ascii=False).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def bits(x):
    return int.from_bytes(struct.pack(">d", x), "big")


def operation_result(req):
    """Independent wire-vector reference for seed 17, not a catalog execution."""
    def rows(prompts):
        return [[p["keys"], p["values"], p["query"], p["hint"]] for p in prompts]
    rd = digest([req["schema"], req["parent_state_id"], bits(req["hint_scale"]),
                 list(map(bits, req["parent_weights"])), rows(req["development"]), rows(req["candidates"]),
                 req["batch_examples"], req["provenance"]])
    observations = []
    for i, p in enumerate(req["development"]):
        y = reference(p)
        z = 0.125*y + 0.5*p["hint"]
        observations.append(dict(index=i, task_value=y, score=z, decision=p["hint"], conflict=y != p["hint"],
                                 missed=y != p["hint"]))
    v = dict(schema="atlas.retrieval_selection_proposal/1", authority="proposal", request=deepcopy(req),
             parent_state_id=req["parent_state_id"], request_digest=rd, observations=observations,
             indices=[4, 5, 6, 7], work=dict(parent_forwards=4, candidates_examined=8, proposed_examples=4))
    v["proposal_digest"] = sign_proposal(v)
    return {"schema": "atlas.operation_result/1", "operation": "recursion.retrieval_feedback", "status": "ready",
            "output": {"schema": v["schema"], "value": v}, "issues": [], "provenance": {"source": "wire-vector test"}}


def sign_proposal(v):
    return digest([v["schema"], v["authority"], v["request_digest"], v["parent_state_id"],
                   [[row["index"], row["task_value"], bits(row["score"]), row["decision"], row["conflict"], row["missed"]]
                    for row in v["observations"]], v["indices"], [v["work"][k] for k in ("parent_forwards", "candidates_examined", "proposed_examples")]])


class ProposalTests(unittest.TestCase):
    def test_prepare_emits_only_the_frozen_probe_and_never_fits_either_child(self):
        with patch.object(r, "batch_step", wraps=r.batch_step) as fits:
            inv = r.prepare_probe(17, 4)
        self.assertEqual(fits.call_count, 1)  # common parent warmup, not either child
        self.assertEqual(inv["operation"], "recursion.retrieval_feedback")
        typed = inv["inputs"]["request"]["value"]
        self.assertEqual(typed["schema"], "atlas.retrieval_probe_request/1")
        req = typed["value"]
        self.assertEqual(set(req), {"schema", "parent_weights", "parent_state_id", "hint_scale", "development", "candidates", "batch_examples", "provenance"})
        self.assertEqual(req["schema"], typed["schema"])
        case = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(req["parent_state_id"], case["parent"]["state_id"])
        self.assertEqual(req["candidates"], case["training"]["candidates"])
        self.assertEqual(req["development"], case["training"]["development"])
        cli = [sys.executable, "-I", "-B", str(SCRIPT), "--prepare-probe", "--out", "-"]
        self.assertEqual(json.loads(subprocess.check_output(cli)), inv)

    def test_proposal_is_the_consumed_input_not_a_local_replacement(self):
        req = r.prepare_probe(17, 4)["inputs"]["request"]["value"]["value"]
        result = operation_result(req)
        proposal = result["output"]["value"]
        # Feedback mode may call FIFO but must never ask the local selector to choose based on dev evidence.
        def fifo(pool, count):
            return list(range(count))
        with patch.object(r, "select_batch", side_effect=fifo):
            case = r.make_case(17, 4, feedback=result)
        self.assertEqual(case["training"]["proposal_digest"], proposal["proposal_digest"])
        self.assertEqual(case["training"]["with_feedback_indices"], proposal["indices"])
        self.assertEqual(case["training"]["without_feedback_indices"], [0, 1, 2, 3])
        old = json.loads(FIXTURE.read_text(encoding="utf-8"))
        del case["training"]["proposal_digest"]
        self.assertEqual(case, old)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "operation-result.json"
            path.write_text(json.dumps(result), encoding="utf-8")
            out = subprocess.check_output([sys.executable, "-I", "-B", str(SCRIPT), "--feedback", str(path), "--out", "-"])
            self.assertEqual(json.loads(out)["training"]["proposal_digest"], proposal["proposal_digest"])

    def test_reject_forged_rebound_or_reordered_proposal_even_if_rehashed(self):
        req = r.prepare_probe(17, 4)["inputs"]["request"]["value"]["value"]
        good = operation_result(req)
        edits = [lambda p: p["request"]["parent_weights"].reverse(),
                 lambda p: p["request"]["candidates"].reverse(), lambda p: p["request"].update(batch_examples=3),
                 lambda p: p["request"].update(held_out=[]), lambda p: p.update(authority="execute"),
                 lambda p: p["indices"].reverse(), lambda p: p.update(indices=[0, 1, 2, 3]),
                 lambda p: p.update(indices=[4, 5, 6, True]), lambda p: p["observations"][0].update(score=42.0),
                 lambda p: p["work"].update(parent_forwards=3)]
        for edit in edits:
            bad = deepcopy(good)
            p = bad["output"]["value"]
            edit(p)
            p["proposal_digest"] = sign_proposal(p)
            with self.assertRaises(ValueError):
                r.make_case(17, 4, feedback=bad)
        for bad in (dict(good, status="error"), dict(good, operation="other"), good["output"]["value"]):
            with self.assertRaises(ValueError):
                r.make_case(17, 4, feedback=bad)
        with self.assertRaises(ValueError):
            r.make_case(18, 4, feedback=good)


if __name__ == "__main__":
    unittest.main()
