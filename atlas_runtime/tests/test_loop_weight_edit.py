"""Check the edit mechanism against an analytically known repeated linear map."""

import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from atlas_runtime.live_generation import LiveGeneration
from atlas_runtime.loop_internal import Boundary, references, gradients
from atlas_runtime.loop_weight_edit import study
from atlas_runtime.cooperative_regions import resolve_rectangles
from atlas_runtime.model_identity import state_sha256


def execution_plan(config):
    return [0] * config["loop_settings"]["eval_count"]


class Config:
    vocab_size = 8

    def to_dict(self):
        return {"loop_settings": {"start": 0, "end": 1, "eval_count": 2}}


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = Config()
        self._loop_plan = (0, 0)
        self.emb = torch.nn.Embedding(8, 2)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)])
        self.head = torch.nn.Linear(2, 8, bias=False)
        with torch.no_grad():
            self.emb.weight.copy_(torch.tensor([[1.0, i * 0.03] for i in range(8)]))
            self.layers[0].weight.copy_(torch.eye(2) * 0.5)

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, use_cache=False):
        hidden = self.emb(input_ids)
        for i in self._loop_plan:
            hidden = self.layers[i](hidden)
        raise AssertionError("forward continued beyond the loop boundary")


def fixture():
    model = Toy()
    live = LiveGeneration(
        "known-linear-map",
        "toy",
        SimpleNamespace(model=model),
        "cpu",
        [0],
        None,
        False,
        fingerprint_chunk_bytes=32,
    )
    rows = [
        {"ids": (i,), "id": str(i), "split": s}
        for i, s in enumerate(["fit", "fit", "validation", "validation", "audit", "audit"])
    ]
    return live, rows


class HiddenWeightsTest(unittest.TestCase):
    def test_local_vjp_is_the_derivative_of_the_hidden_objective(self):
        live, rows = fixture()
        b = Boundary(live.model, "cpu")
        ref = references(b, rows[:1])
        regions = resolve_rectangles(
            live.model,
            [{"id": "a", "parameter": "layers.0.weight", "rows": [0, 1], "cols": [0, 1]}],
            1,
        )
        # On x=(1,0), h1=.5, frozen h2=.25, and J=(w-.25)^2/.25^2.
        self.assertAlmostEqual(gradients(b, ref, regions)["a"].item(), 8.0)
        self.assertEqual(b.backwards, 1)

    @unittest.skipUnless(Path(os.getenv("ATLAS_BIN", "missing")).is_file(), "needs native Atlas")
    def test_apply_replay_reverse_without_output_head(self):
        live, rows = fixture()
        original = state_sha256(live.model, 32)
        conf = {
            "max_elements": 2,
            "shortlist": 1,
            "rounds": 2,
            "rank": 1,
            "relative_radius": 0.1,
            "max_final_drift": 1.0,
            "min_gap_reduction": 0.001,
            "fingerprint_chunk_bytes": 32,
        }
        result = study(live, rows, conf)
        self.assertEqual(result["status"], "eligible")
        self.assertEqual((live.position, live.revision, result["output_head_calls"]), (0, 2, 0))
        self.assertLess(result["audit"]["candidate"]["first_gap"], 1.0)
        self.assertGreater(result["audit"]["opposite_direction"]["first_gap"], 1.0)
        self.assertEqual(result["final_model_digest"], original)
        self.assertTrue(result["audit"]["replay_equal"] and result["audit"]["rollback_equal"])
        conf["min_gap_reduction"] = 20.0
        rejected = study(live, rows, conf)
        self.assertIsNone(rejected["patch"])
        self.assertEqual(state_sha256(live.model, 32), original)
