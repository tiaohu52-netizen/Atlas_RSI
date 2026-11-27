"""Reference distributions, frozen calibration, official fallback and real head counters."""

from types import SimpleNamespace
import math
import unittest

import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.cooperative_regions import Replacement, resolve_rectangles, transaction
from atlas_runtime.live_generation import LiveGeneration
from atlas_runtime.loop_campaign_state import Weights
from atlas_runtime.loop_distribution import measure
from atlas_runtime.loop_distribution_readout import distributions, hidden_metrics
from atlas_runtime.loop_distribution_stats import check_bound, fit_bounds
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.parameter_edit import _digest


def execution_plan(config):
    return (0,) + (1,) * config["loop_settings"]["eval_count"] + (2,)


class Config:
    layer_types = ["full_attention"] * 3
    vocab_size = 4

    def to_dict(self):
        return {"loop_settings": {"start": 1, "end": 2, "eval_count": 2, "counts": [2]}}


class Text(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = Config()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False) for _ in range(3)])
        self.emb = torch.nn.Embedding(4, 2)
        with torch.no_grad():
            self.emb.weight.copy_(torch.tensor([[1.0, 2.0], [2.0, -1.0], [1.0, -1.0], [2.0, 1.0]]))
            for layer, scale in zip(self.layers, (1.0, 0.5, 2.0), strict=True):
                layer.weight.copy_(torch.eye(2) * scale)
        self._loop_plan = execution_plan(self.config.to_dict())
        self._loop_cache_config = self.config

    def forward(self, input_ids, use_cache=False, return_dict=True):
        if use_cache:
            raise AssertionError("a readout must not create a KV cache")
        h = self.emb(input_ids)
        for i in self._loop_plan:
            h = self.layers[i](h)
        return SimpleNamespace(last_hidden_state=h + 0.25)


class Model(torch.nn.Module):
    def __init__(self, post=0.0):
        super().__init__()
        self.config = Config()
        self.text = Text()
        self.head = torch.nn.Linear(2, 4, bias=False)
        self.post = post
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0], [0.5, 1.0]]))

    @property
    def base_model(self):
        return self.text

    def get_output_embeddings(self):
        return self.head

    def generate(self, *args, **kwargs):
        raise AssertionError("unexpected generation")

    def forward(self, input_ids, **kwargs):
        z = self.head(self.text(input_ids, **kwargs).last_hidden_state)
        return SimpleNamespace(logits=z + self.post)


def fixture(post=0.0):
    model = Model(post)
    live = LiveGeneration(
        "readout",
        "toy",
        SimpleNamespace(model=model),
        "cpu",
        [0],
        None,
        False,
        fingerprint_chunk_bytes=256,
    )
    bank = Weights(
        live, {"campaign": {"max_regions": 1}, "max_elements": 4, "fingerprint_chunk_bytes": 256}
    )
    desc = dict(id="r", parameter="text.layers.1.weight", rows=[0, 2], cols=[0, 2])
    region = resolve_rectangles(model, [desc], 4)["r"]
    bank.remember(region)
    after = region.view.detach().clone()
    after[0, 0] += 0.125
    change = Replacement(region, bank.hashes["r"], after, _digest(after))
    patch, _ = bank.package(
        live.base_model_digest, live.base_model_digest, {}, {"r": change}, digest("known")
    )
    with transaction([change]):
        child = state_sha256(model, 256)
    raw = dict(
        root_digest=live.base_model_digest,
        max_regions=1,
        max_elements=4,
        fingerprint_chunk_bytes=256,
        versions=[dict(name="edited", digest=child, patch=patch)],
        position_chunk=1,
        protocol={"drift_threshold": 0.01},
    )
    rows = [
        dict(id=k, split=k, group="toy", character_offset=0, document_sha256=digest(k), ids=ids)
        for k, ids in (("audit", (1, 0, 2)), ("fit", (2, 1, 0)))
    ]
    return live, rows, raw


class DistributionTests(unittest.TestCase):
    def test_zero_hidden_denominator_preserves_the_output_observation(self):
        h = torch.ones(2, 3)
        a = hidden_metrics([h, h], [h, h])
        self.assertEqual(a["hidden_status"], "undetermined")
        self.assertIsNone(a["final_drift"])
        a.update(loop_shortening={"mean_kl_nats": 0.2}, final_preservation={"mean_kl_nats": 0.1})
        rows = [{"id": "a", "split": "fit", "versions": {"s": a}}]
        fit = fit_bounds(rows, ["s"], 0.01)["bounds"]["s"]["loop_shortening"]
        checked = check_bound(rows, "s", "loop_shortening", fit, 0.01)
        self.assertEqual(
            (checked["status"], checked["hidden_undetermined_windows"]), ("undetermined", 1)
        )

    def test_asymmetric_kl_full_vocabulary_and_position_mean(self):
        p = torch.tensor([[0.5, 0.5], [0.2, 0.8]], dtype=torch.float64)
        q = torch.tensor([[0.25, 0.75], [0.2, 0.8]], dtype=torch.float64)
        arms = {
            ("root", 2): p.log(),
            ("root", 1): q.log(),
            ("shifted", 1): q.log() + 2,
            ("shifted", 2): p.log() + 2,
        }
        r = distributions(arms, 1)
        expected = 0.5 * math.log(2) + 0.5 * math.log(2 / 3)
        self.assertAlmostEqual(r["root"]["loop_shortening"]["mean_kl_nats"], expected / 2)
        self.assertAlmostEqual(r["root"]["loop_shortening"]["max_position_kl_nats"], expected)
        self.assertAlmostEqual(r["shifted"]["final_preservation"]["mean_kl_nats"], 0.0)
        self.assertAlmostEqual(r["shifted"]["final_preservation"]["max_abs_logit_delta"], 2.0)

    def test_two_paths_and_one_projection_per_weight_state(self):
        live, rows, raw = fixture()
        events = []
        r = measure(live, rows, raw, lambda kind, i, data: events.append((kind, i)))
        self.assertEqual(events, [("window", 1), ("fit_frozen", 1), ("window", 2)])
        self.assertEqual(r["provenance"]["restored_root_digest"], live.base_model_digest)
        self.assertEqual(live.model.text._loop_plan, (0, 1, 1, 2))
        c = r["resources"]
        self.assertEqual(
            (
                c["decoder_forwards"] - c["control_decoder_forwards"],
                c["output_head_calls"] - c["control_head_calls"],
                c["emitted_tokens"],
            ),
            (8, 4, 0),
        )
        self.assertEqual(r["matched_logits"]["edited"]["3"]["max_calibration_logit_error"], 0.0)
        root = r["rows"][0]["versions"]["root"]
        self.assertEqual(
            (root["first_gap"], root["final_drift"], root["final_preservation"]["mean_kl_nats"]),
            (1.0, 0.0, 0.0),
        )
        self.assertGreater(root["loop_shortening"]["mean_kl_nats"], 0.0)
        # Independent explicit suffix/head reference for both plans.
        x = live.model.text.emb(torch.tensor([[2, 1, 0]]))
        a = live.model.head(x + 0.25).double().log_softmax(-1)
        b = live.model.head(x * 0.5 + 0.25).double().log_softmax(-1)
        self.assertAlmostEqual(
            root["loop_shortening"]["mean_kl_nats"], (b.exp() * (b - a)).sum(-1).mean().item()
        )

    def test_output_transform_falls_back_to_complete_official_forward(self):
        live, rows, raw = fixture(post=0.25)
        r = measure(live, rows, raw)
        self.assertEqual(r["matched_logits"]["edited"]["3"]["mode"], "official")
        self.assertEqual(r["matched_logits"]["root"]["3"]["max_calibration_logit_error"], 0.25)
        c = r["resources"]
        self.assertEqual(c["output_head_calls"] - c["control_head_calls"], 8)

    def test_absent_condition_and_held_out_counterexample(self):
        def row(name, split, drift, kl):
            a = dict(
                final_drift=drift,
                final_preservation={"mean_kl_nats": kl},
                loop_shortening={"mean_kl_nats": kl},
            )
            return dict(id=name, split=split, versions={"s": a})

        f = fit_bounds([row("x", "fit", 0.01, 0.1)], ["s"], 0.01)["bounds"]["s"][
            "final_preservation"
        ]
        a = check_bound(
            [row("y", "audit", 0.008, 0.3), row("z", "audit", 0.03, 2.0)],
            "s",
            "final_preservation",
            f,
            0.01,
        )
        self.assertEqual((a["status"], a["in_band"], a["out_of_band"]), ("violated_on_panel", 1, 1))
        self.assertEqual([v["id"] for v in a["violations"]], ["y"])
        f = fit_bounds([row("x", "fit", 0.02, 0.1)], ["s"], 0.01)["bounds"]["s"][
            "final_preservation"
        ]
        self.assertEqual(
            check_bound([row("y", "audit", 0.003, 0.5)], "s", "final_preservation", f, 0.01)[
                "status"
            ],
            "undetermined",
        )
