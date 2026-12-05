"""External targets, causal alignment, fixed loop count and paired-unit uncertainty."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.cooperative_regions import Replacement, resolve_rectangles, transaction
from atlas_runtime.loop_campaign_state import Weights
from atlas_runtime.loop_reference import check_tokenizer, load_cases, measure, score
from atlas_runtime.loop_reference_stats import summarize
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.parameter_edit import _digest
from atlas_runtime.tests.test_loop_distribution import fixture


def study():
    live, _, raw = fixture()
    raw["versions"][0]["name"] = "published"
    bank = Weights(live, dict(raw, campaign={"max_regions": 1}))
    region = resolve_rectangles(
        live.model, [dict(id="v", parameter="text.layers.1.weight", rows=[0, 2], cols=[0, 2])], 4
    )["v"]
    bank.remember(region)
    after = region.view.detach().clone()
    after[1, 1] -= 0.125
    patch = Replacement(region, bank.hashes["v"], after, _digest(after))
    program, _ = bank.package(
        live.base_model_digest, live.base_model_digest, {}, {"v": patch}, digest("external")
    )
    with transaction([patch]):
        identity = state_sha256(live.model, 256)
    raw["versions"].append(dict(name="candidate", digest=identity, patch=program))
    raw.update(
        loop_count=1,
        position_chunk=2,
        sources={"known": {}},
        tokenizer={"known": "analytic"},
        protocol=dict(
            loop_count=1,
            reference_version="published",
            candidate_version="candidate",
            bootstrap_draws=128,
            confidence=0.95,
            bootstrap_seed=12,
        ),
    )
    rows = [
        dict(
            id=f"row-{i}",
            unit=f"unit-{i}",
            file="known",
            row=i,
            panel="corpus",
            group="example",
            prefix_ids=prefix,
            target_ids=target,
        )
        for i, (prefix, target) in enumerate((([0, 1], [2, 1, 3]), ([2], [0])))
    ]
    return live, rows, raw


class TableModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.tensor(
            [[0.0, 1.0, 2.0], [1.0, -1.0, 0.5], [3.0, 0.0, -2.0]], dtype=torch.float32
        )

    def forward(self, input_ids, use_cache, return_dict, logits_to_keep=0):
        assert not use_cache
        return SimpleNamespace(logits=self.table[input_ids][:, -logits_to_keep:])


class ReferenceTests(unittest.TestCase):
    def test_tokenizer_uses_the_location_supplied_by_a_custom_adapter(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "tokenizer.json"
            path.write_bytes(b"adapter-specific tokens")
            request = {"model": "packed:fixture", "tokenizer": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}}
            with patch("atlas_runtime.adapters.adapter_for", return_value=SimpleNamespace(location=d)) as resolve:
                check_tokenizer(request)
            resolve.assert_called_once_with(request["model"])

    def test_frozen_token_ids_are_bound_to_the_checkpoint_tokenizer(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "tokenizer.json"
            p.write_bytes(b"one")
            settings = {
                "model": "hf:" + d,
                "tokenizer": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()},
            }
            check_tokenizer(settings)
            p.write_bytes(b"two")
            with self.assertRaisesRegex(ValueError, "tokenizer differs"):
                check_tokenizer(settings)

    def test_official_tail_and_full_paths_score_only_external_next_tokens(self):
        model = TableModel()
        expected = [
            -torch.log_softmax(model.table[i].double(), 0)[j].item()
            for i, j in ((1, 0), (0, 2), (2, 1))
        ]
        for keep in (False, True):
            ans, vocab = score(model, "cpu", [2, 2, 1], [0, 2, 1], 2, keep)
            self.assertEqual(vocab, 3)
            for a, b in zip(ans["position_nll_nats"], expected, strict=True):
                self.assertAlmostEqual(a, b, places=6)
            self.assertAlmostEqual(ans["mean_nll_nats"], sum(expected) / 3, places=6)

    def test_one_physical_visit_per_arm_no_base_forward_and_zero_emissions(self):
        live, rows, raw = study()
        raw["reference_corpus"] = {"sha256": "test-manifest"}
        original = tuple(live.model.text._loop_plan)
        r = measure(live, rows, raw)
        self.assertEqual(
            (
                r["resources"]["decoder_forwards"],
                r["resources"]["root_forwards"],
                r["resources"]["emitted_tokens"],
            ),
            (4, 0, 0),
        )
        self.assertEqual(r["resources"]["target_positions"], 4)
        self.assertEqual(tuple(live.model.text._loop_plan), original)
        self.assertEqual(state_sha256(live.model, 256), live.base_model_digest)
        for name in ("published", "candidate"):
            self.assertEqual(r["resources"]["by_version"][name]["loop_exit_visits"], 2)
            self.assertEqual(len(r["rows"][0]["scores"][name]["position_nll_nats"]), 3)

    def test_manifest_digest_and_unit_identity_are_checked_before_use(self):
        _, rows, raw = study()
        with TemporaryDirectory() as d:
            p = Path(d) / "refs.jsonl"

            def write(data):
                b = b"".join((json.dumps(v) + "\n").encode() for v in data)
                p.write_bytes(b)
                raw["reference_corpus"] = {"path": str(p), "sha256": hashlib.sha256(b).hexdigest()}

            write(rows)
            self.assertEqual(load_cases(raw), rows)
            raw["reference_corpus"]["sha256"] = "different"
            with self.assertRaisesRegex(ValueError, "manifest"):
                load_cases(raw)
            write([rows[0], dict(rows[1], unit=rows[0]["unit"])])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_cases(raw)

    def test_estimator_resamples_paired_units_and_weights_strata_equally(self):
        proto = dict(
            reference_version="p",
            candidate_version="c",
            bootstrap_draws=256,
            confidence=0.95,
            bootstrap_seed=17,
        )
        items = []
        for g, ls, n in (("a", [1.0, 1.0, 1.0], 2), ("b", [3.0, 3.0], 20)):
            for shift in ls:
                a = 5.0
                b = a - shift
                items.append(
                    dict(
                        group=g,
                        panel="audit",
                        target_tokens=n,
                        scores={
                            "p": dict(mean_nll_nats=a, sum_nll_nats=n * a),
                            "c": dict(mean_nll_nats=b, sum_nll_nats=n * b),
                        },
                    )
                )
        p = summarize(items, proto)["audit"]
        self.assertEqual(p["delta_nats"], -2.0)
        self.assertEqual((p["interval"]["lower"], p["interval"]["upper"]), (-2.0, -2.0))
        self.assertNotEqual(p["mean_nll_nats"]["c"], p["token_weighted_nll_nats"]["c"])
        self.assertEqual(summarize(items[:1], proto)["audit"]["interval"]["status"], "undetermined")
