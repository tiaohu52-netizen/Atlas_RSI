"""Exercise real physical multi-round replay and train/audit isolation on a tiny loop."""

import copy
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.cooperative_regions import (
    Replacement,
    resolve_rectangles,
    transaction,
)
from atlas_runtime.live_generation import LiveGeneration
from atlas_runtime.loop_campaign import optimize
from atlas_runtime.loop_campaign_state import Weights
from atlas_runtime.loop_weight_edit import validate
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.parameter_edit import _digest


def execution_plan(config):
    return [0, 1] * config["loop_settings"]["eval_count"]


class Config:
    vocab_size = 8

    def to_dict(self):
        return {"loop_settings": {"start": 0, "end": 2, "eval_count": 2}}


class Pair(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = Config()
        self._loop_plan = (0, 1, 0, 1)
        self.embed = torch.nn.Embedding(8, 2)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False) for _ in range(2)])
        self.head = torch.nn.Linear(2, 8, bias=False)
        with torch.no_grad():
            self.embed.weight.copy_(torch.tensor([[1.0, (i % 4 - 1.5) * 0.4] for i in range(8)]))
            self.layers[0].weight.copy_(torch.diag(torch.tensor([0.6, 0.72])))
            self.layers[1].weight.copy_(torch.diag(torch.tensor([0.8, 0.66])))

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, use_cache=False):
        x = self.embed(input_ids)
        for i in self._loop_plan:
            x = self.layers[i](x)
        raise AssertionError("continued beyond final loop")


def setup():
    model = Pair()
    live = LiveGeneration(
        "known",
        "toy",
        SimpleNamespace(model=model),
        "cpu",
        [0],
        None,
        False,
        fingerprint_chunk_bytes=64,
    )
    settings = {
        "rounds": 2,
        "shortlist": 2,
        "max_elements": 4,
        "relative_radius": 0.30,
        "rank": 1,
        "max_final_drift": 0.45,
        "min_gap_reduction": 1e-5,
        "fingerprint_chunk_bytes": 64,
        "campaign": {
            "max_regions": 3,
            "dual_sweeps": 10,
            "design_drift_fraction": 0.6,
            "adaptive_calibration": True,
        },
    }
    bank = Weights(live, settings)
    spec = {
        "id": "starting",
        "parameter": "layers.0.weight",
        "rows": [0, 2],
        "cols": [0, 2],
    }
    r = resolve_rectangles(model, [spec], 4)["starting"]
    bank.remember(r)
    after = r.view.detach().clone()
    after[0, 0] -= 0.005
    change = Replacement(r, bank.hashes[r.id], after, _digest(after))
    patch, _ = bank.package(
        live.base_model_digest,
        live.base_model_digest,
        {},
        {"starting": change},
        digest("seed"),
    )
    with transaction([change]):
        seed_hash = state_sha256(model, 64)
    settings["campaign"].update(initial_patch=patch, initial_model_digest=seed_hash)
    splits = (
        ["fit"] * 4
        + ["validation"] * 3
        + ["guard"] * 2
        + ["gate-1"] * 2
        + ["gate-2"] * 2
        + ["audit"] * 4
    )
    rows = [
        {
            "ids": (i % 8, (i // 8 + 2) % 8, 3),
            "id": str(i),
            "split": s,
            "group": "fixture",
        }
        for i, s in enumerate(splits)
    ]
    return live, settings, rows


@unittest.skipUnless(Path(os.getenv("ATLAS_BIN", "missing")).is_file(), "needs native Atlas")
class CampaignTests(unittest.TestCase):
    def test_continuation_reuses_only_opened_gates_as_known_protection(self):
        from examples.continue_loop_edit import continuation

        def row(name, split):
            return dict(id=name, document_sha256=digest(name), split=split, input_tokens=8)

        seed = {"id": "seed-patch", "parent_chain": "root", "base_model_digest": "root"}
        previous = [
            row("old-" + s, s) for s in ("fit", "validation", "guard", "gate-1", "gate-2", "audit")
        ]
        request = dict(
            goal="repeat",
            internal=dict(
                input_tokens=8,
                contexts=previous,
                campaign=dict(initial_patch=seed, initial_model_digest="seed"),
            ),
        )
        report = dict(
            status="audit_rejected",
            base_digest="root",
            final_model_digest="root",
            rounds=[{"round": 1, "gate": {"decision": "veto"}}, {"round": 2}],
            audit={"decision": "veto"},
            campaign={"start_digest": "seed", "start_patch_id": "seed-patch"},
        )
        fresh = [row("new-" + s, s) for s in ("fit", "validation", "gate-1", "audit")]
        result = continuation(request, report, fresh, id="next", max_regions=4)["internal"]
        self.assertEqual(
            {r["id"] for r in result["contexts"] if r["split"] == "guard"},
            {"old-validation", "old-guard", "old-gate-1", "old-audit"},
        )
        self.assertIn("old-gate-2", {r["id"] for r in result["campaign"]["history"]})
        self.assertEqual(result["campaign"]["initial_model_digest"], "seed")

    def test_gated_revisions_and_increment_replay(self):
        live, config, rows = setup()
        events = []
        report = optimize(live, rows, config, lambda _, r: events.append(r))
        self.assertEqual(report["status"], "eligible")
        self.assertEqual(report["final_model_digest"], live.base_model_digest)
        self.assertEqual(report["emitted_tokens"], 0)
        self.assertEqual(report["output_head_calls"], 0)
        self.assertTrue(report["audit"]["incremental_replay_equal"])
        self.assertEqual(len(events), 2)
        parent = config["campaign"]["initial_patch"]["child_chain"]
        for r in report["rounds"]:
            if r["selected"]:
                self.assertEqual(r["checkpoint"]["patch"]["parent_chain"], parent)
                parent = r["checkpoint"]["patch"]["child_chain"]
                self.assertTrue(r["checkpoint"]["model_digest"].startswith("sha256:"))
                self.assertEqual(
                    r["checkpoint"]["cumulative"]["parent_chain"],
                    live.base_model_digest,
                )
        self.assertEqual(
            report["campaign"]["incremental_patch"]["parent_chain"],
            config["campaign"]["initial_model_digest"],
        )
        self.assertFalse(
            set(report["rounds"][0]["fit_ids"])
            & {c["id"] for c in rows if c["split"].startswith("gate") or c["split"] == "audit"}
        )
        from atlas_runtime.loop_footprint import measure

        terminal = [r for r in rows if r["split"] == "audit"]
        audit_session = LiveGeneration(
            "trace",
            "toy",
            SimpleNamespace(model=live.model),
            "cpu",
            [0],
            None,
            False,
            fingerprint_chunk_bytes=64,
        )
        response = measure(
            audit_session,
            terminal,
            dict(
                config,
                max_regions=config["campaign"]["max_regions"],
                seed={
                    "patch": config["campaign"]["initial_patch"],
                    "digest": config["campaign"]["initial_model_digest"],
                },
                child={
                    "patch": report["patch"],
                    "digest": report["campaign"]["child_digest"],
                },
            ),
        )
        self.assertEqual(response["child"]["first_gap"], report["audit"]["candidate"]["first_gap"])
        self.assertEqual(
            response["seed"]["max_final_drift"],
            report["audit"]["parent"]["max_final_drift"],
        )
        self.assertEqual(response["forwards"], 3 * len(terminal))
        self.assertEqual(response["output_head_calls"], 0)
        self.assertEqual(
            [(v["layer"], v["visit"]) for v in response["seed_to_child"]],
            [(0, 1), (1, 1), (0, 2), (1, 2)],
        )
        self.assertGreater(response["seed_to_child"][-1]["relative_l2"], 0)
        self.assertEqual(response["decision"]["unit"], "normalized_squared_error")
        recovery = copy.deepcopy(config)
        recovery["rounds"] = 1
        recovery["campaign"]["design_drift_fraction"] = 0.4
        recovery["campaign"]["recalibrate"] = {
            "patch": report["patch"],
            "model_digest": report["campaign"]["child_digest"],
        }
        rescaled = optimize(audit_session, [r for r in rows if r["split"] != "gate-2"], recovery)
        self.assertEqual(rescaled["status"], "eligible")
        trial = next(
            t
            for t in rescaled["rounds"][0]["trials"]
            if t["id"] == rescaled["rounds"][0]["selected"]
        )
        self.assertLessEqual(trial["known_guard"]["max_final_drift"], recovery["max_final_drift"])
        self.assertEqual(
            rescaled["campaign"]["start_digest"],
            config["campaign"]["initial_model_digest"],
        )

        recovery["campaign"]["recalibrate"]["measured_scale"] = {
            "fraction": trial["scale"],
            "state_digest": trial["state"],
        }

        def fresh_session():
            return LiveGeneration(
                "repeat",
                "toy",
                SimpleNamespace(model=live.model),
                "cpu",
                [0],
                None,
                False,
                fingerprint_chunk_bytes=64,
            )

        repeat_rows = [r for r in rows if r["split"] != "gate-2"]
        reused = optimize(fresh_session(), repeat_rows, recovery)
        self.assertEqual(reused["campaign"]["child_digest"], rescaled["campaign"]["child_digest"])
        self.assertEqual(len(reused["rounds"][0]["trials"]), 1)
        recovery["campaign"]["recalibrate"]["measured_scale"]["state_digest"] = digest("wrong")
        with self.assertRaisesRegex(ValueError, "replayed scale differs"):
            optimize(fresh_session(), repeat_rows, recovery)
        source = recovery["campaign"]["recalibrate"]
        del source["measured_scale"]
        source["limiting_contexts"] = [next(r["id"] for r in rows if r["split"] == "guard")]
        recovery["rounds"] = 2
        refit = optimize(fresh_session(), rows, recovery)
        self.assertEqual([r["anchor"] for r in refit["rounds"]], ["original", "frozen_candidate"])
        self.assertEqual(refit["final_model_digest"], live.base_model_digest)
        self.assertEqual(refit["output_head_calls"], 0)
        for record in refit["rounds"]:
            if record["selected"]:
                applied = next(t for t in record["trials"] if t["id"] == record["selected"])
                self.assertTrue(applied["known_guard_complete"])
                self.assertEqual(
                    set(applied["known_guard"]["examples"]),
                    {r["id"] for r in rows if r["split"] == "guard"},
                )

    def test_repair_uses_final_gradient_in_previously_unedited_tiles(self):
        from atlas_runtime.cooperative_catalog import components
        from atlas_runtime.loop_internal import Boundary, references
        from atlas_runtime.loop_gradient_repair import repair_basis

        live, config, rows = setup()
        config["max_final_drift"] = 1e-6
        bank = Weights(live, config)
        boundary = Boundary(live.model, "cpu")
        seed = bank.seed(boundary.allowed)
        fit = references(boundary, [r for r in rows if r["split"] == "fit"])
        guard = references(boundary, [r for r in rows if r["split"] == "guard"])
        with transaction(list(seed.values())), components() as invoke:
            basis, info = repair_basis(boundary, bank, seed, fit, guard, config, invoke)
        self.assertEqual([r["layer"] for r in info["new_regions"]], [1])
        self.assertIn("final_drift_correction", [b["id"] for b in basis])
        self.assertGreater(info["protection_rank"], 0)
        self.assertLess(info["max_retained_guard_projection"], 1e-7)
        self.assertEqual(state_sha256(live.model, 64), live.base_model_digest)

    def test_wrong_seed_is_rolled_back_before_research(self):
        live, config, rows = setup()
        config["campaign"]["initial_model_digest"] = digest("other")
        with self.assertRaisesRegex(ValueError, "starting model differs"):
            optimize(live, rows, config)
        self.assertEqual(state_sha256(live.model, 64), live.base_model_digest)

    def test_prior_document_cannot_be_a_new_audit(self):
        _, raw, rows = setup()
        raw.update(
            model="fixture",
            device="cpu",
            input_tokens=4,
            contexts=[
                {
                    "id": c["id"],
                    "group": "fixture",
                    "text": "text" + c["id"],
                    "document_sha256": digest(c["id"]),
                    "character_offset": 0,
                    "split": c["split"],
                }
                for c in rows
            ],
        )
        validate(raw)
        bad = copy.deepcopy(raw)
        bad["campaign"]["history"] = [
            {
                "id": "unrelated path",
                "document_sha256": raw["contexts"][-1]["document_sha256"],
            }
        ]
        with self.assertRaisesRegex(ValueError, "reuses"):
            validate(bad)
