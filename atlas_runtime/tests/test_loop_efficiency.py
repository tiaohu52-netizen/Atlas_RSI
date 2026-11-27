"""Regression controls for physical channel removal, cache input, paired inference and router isolation."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from atlas_runtime.adapters.base import Loaded
from atlas_runtime.loop_channels import (
    blocks,
    fit_folds,
    narrowed,
    parameter_ledger,
    readout_weights,
)
from atlas_runtime.loop_checkpoint_reference import confirm
from atlas_runtime.loop_compact_checkpoint import write_shards
from atlas_runtime.loop_compaction_study import (
    audit_contrasts,
    disjoint_audit,
    selection_key,
)
from atlas_runtime.loop_kernel import activate_profile, bind_helper
from atlas_runtime.loop_readout import choose, directions, encode, fit_gradients
from atlas_runtime.loop_reference_reuse import measure_baseline, reusable
from atlas_runtime.loop_reference_stats import position_bins
from atlas_runtime.loop_replay import cached_replay
from atlas_runtime.loop_width import subsets
from atlas_runtime.model_identity import state_sha256


def shared_router(x):
    return x + 1


class Router(torch.nn.Module):
    def forward(self, x):
        return shared_router(x)


class Gated(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(2, 3, bias=False)
        self.up_proj = torch.nn.Linear(2, 3, bias=True)
        self.down_proj = torch.nn.Linear(3, 2, bias=True)
        with torch.no_grad():
            self.gate_proj.weight.copy_(torch.tensor([[1, 0], [0, 1], [1, 0]]))
            self.up_proj.weight.copy_(self.gate_proj.weight)
            self.up_proj.bias.zero_()
            self.down_proj.weight.copy_(torch.tensor([[2, 1, 3], [1, 2, 4]]))
            self.down_proj.bias.zero_()

    def forward(self, x):
        return self.down_proj(self.gate_proj(x) * self.up_proj(x))


def channel_fixture():
    text = torch.nn.Module()
    text.layers = torch.nn.ModuleList([torch.nn.Module()])
    text.layers[0].mlp = Gated()
    layout = blocks(text, text)
    recipe = [
        dict(
            layer=0,
            path=layout[0].path,
            original_width=3,
            removed=[2],
            predictors=[[0]],
            coefficients=[[1.0]],
        )
    ]
    return text, layout, recipe


class CacheModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, input_ids, past_key_values, use_cache, return_dict):
        self.seen.append(input_ids.tolist())
        length = (past_key_values.get_seq_length() if past_key_values else 0) + input_ids.shape[1]
        return SimpleNamespace(
            logits=torch.zeros((1, input_ids.shape[1], 8)),
            past_key_values=SimpleNamespace(get_seq_length=lambda: length),
        )


class EfficiencyTests(unittest.TestCase):
    def test_checkpoint_confirmation_rejects_equal_or_unlocked_weights_before_loading(self):
        study = dict(root_digest="root", protocol=dict(locked_child_digest="child"))
        for c in ("published", "root", "another"):
            protocol = {
                "checkpoints": {
                    "published": {"model": "hf:published", "digest": "published"},
                    "compact": {"model": "hf:child", "digest": c},
                }
            }
            with self.assertRaisesRegex(ValueError, "distinct edited checkpoints"):
                confirm(None, study, [], protocol)

    def test_restored_channels_come_from_prior_program_and_preserve_dense_config_after_trial(self):
        _, layout, recipe = channel_fixture()
        p = dict(recipe[0], removed=[0, 2], predictors=[], coefficients=[])
        f = {layout[0].path: (torch.tensor([0.0, 0.0, 1.0]), None)}
        selection = subsets(layout, f, dict(layers=[p], fold=False), dict(width_divisors=[2]))
        self.assertEqual(selection[1][0]["removed"], [0])
        self.assertEqual(selection[2], [p])
        cfg = SimpleNamespace(intermediate_size=3)
        with narrowed(layout, selection[1], False, text_config=cfg):
            self.assertEqual(cfg.intermediate_size, 2)
        self.assertEqual(cfg.intermediate_size, 3)

    def test_reference_position_bins_preserve_length_and_external_loss(self):
        bins = position_bins([1.0, 2.0, 3.0, 4.0, 5.0], 3)
        self.assertEqual([(0, 1), (1, 3), (3, 5)], [(v["start"], v["end"]) for v in bins])
        self.assertEqual(sum(v["sum_nll_nats"] for v in bins), 15.0)
        self.assertEqual([None, None, 2.0], [v["mean_nll_nats"] for v in position_bins([2.0], 3)])

    def test_faster_gain_cannot_promote_a_dominated_pair_of_absolute_losses(self):
        option = lambda a, b: {"1": {"sft": a}, "2": {"sft": b}}
        arms = {"better": option(0.95, 0.72), "larger_apparent_gain": option(1.04, 0.76)}
        ref = option(1.10, 0.80)
        self.assertEqual("larger_apparent_gain", choose(arms, ref, False))
        self.assertEqual("better", choose(arms, ref, True))

    def test_joint_directions_satisfy_local_panel_ratios(self):
        eye = torch.eye(4, dtype=torch.float64)
        gs = {
            1: (eye[0], torch.ones(4), 2, {"a": eye[0], "b": eye[2]}),
            2: (eye[1], torch.ones(4), 2, {"a": eye[1], "b": eye[3]}),
        }
        ds = directions(
            gs,
            dict(
                rms_floor_fraction=0.01,
                directions=[],
                joint_panel_targets=[[-0.01, -0.04]],
                joint_gram_ridge=0.0001,
            ),
        )
        ratio = ds["joint_0"] / ds["joint_0"][0]
        torch.testing.assert_close(ratio, torch.tensor([1, 4, 1, 4], dtype=torch.float64))

    def test_score_reuse_requires_matching_weights_and_fresh_paired_values(self):
        cases = [
            dict(id=f"r{i}", unit=f"u{i}", panel="p", group="g", target_tokens=2) for i in range(3)
        ]
        scores = {"dense@1": {"mean_nll_nats": 0.5, "sum_nll_nats": 1.0}}
        indexed = {r["id"]: dict(r, scores=scores) for r in cases}
        raw = dict(
            reference_corpus={"sha256": "tokens"}, sources={}, tokenizer={}, root_digest="parent"
        )
        receipt = dict(
            action="channel_audit",
            baseline={"dense": "model"},
            provenance=dict(
                manifest_sha256="tokens",
                source_sha256={},
                tokenizer={},
                restored_root_digest="parent",
            ),
            evidence=dict(rows=list(indexed.values())),
        )
        out = {r["id"]: dict(r, scores={}) for r in cases}
        self.assertIsNone(reusable(receipt, raw, {"dense": "different"}, out))
        self.assertEqual(indexed, reusable(receipt, raw, {"dense": "model"}, out))

        def evaluate(rows, name, counts, results):
            for r in rows:
                results[r["id"]]["scores"][name + "@1"] = scores["dense@1"]

        self.assertEqual(
            (3, 1),
            measure_baseline(SimpleNamespace(measure=evaluate), cases, "dense", [1], out, indexed),
        )
        bad = {k: dict(v, scores={"dense@1": {"mean_nll_nats": 0.0}}) for k, v in indexed.items()}
        self.assertEqual(
            (0, 1),
            measure_baseline(SimpleNamespace(measure=evaluate), cases, "dense", [1], out, bad),
        )

    def test_external_readout_gradient_program_and_orthogonal_direction(self):
        norm = torch.nn.LayerNorm(2)
        head = torch.nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[1.0, 0.0], [-1.0, 2.0], [0.0, -1.0]]))
        cases = [dict(id="a", panel="sft", group="logic", target_ids=[1, 2])]
        x = {"a": torch.tensor([[2.0, 0.0], [0.0, 3.0]])}
        g, v, n = fit_gradients(cases, x, norm, head, "cpu", 8)
        gc, _, nc = fit_gradients(cases, x, norm, head, "cpu", "all", chunk=1)
        self.assertEqual(nc, n)
        torch.testing.assert_close(gc, g, rtol=2e-6, atol=1e-7)
        self.assertEqual(n, 2)
        torch.testing.assert_close(g.square(), v)
        grads = {1: (g, v, n), 2: (g.flip(0), v.flip(0), n)}
        opts = dict(rms_floor_fraction=0.05, directions=["shared", "second_orthogonal_to_first"])
        dirs = directions(grads, opts)
        self.assertAlmostEqual(float(g.dot(dirs["second_orthogonal_to_first"])), 0.0, places=9)
        old = norm.weight.detach().clone()
        least = encode("weight", old, old - 0.001 * g.float())
        labels = torch.tensor([1, 2])
        start = torch.nn.functional.cross_entropy(head(norm(x["a"])), labels)
        with readout_weights(norm, least):
            self.assertLess(torch.nn.functional.cross_entropy(head(norm(x["a"])), labels), start)
        self.assertTrue(torch.equal(old, norm.weight))

    def test_source_disjointness_includes_tree_and_normalized_prompt(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "prior.jsonl"
            orig = dict(
                id="a",
                unit="parent-a",
                file="sft",
                row=0,
                panel="sft",
                tree="shared",
                normalized_prompt_sha256="prompt",
            )
            p.write_text(json.dumps(orig) + "\n")
            ref = dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            rec = dict(id="program")
            report = dict(
                action="channel_search",
                selection=dict(recipe=rec),
                provenance=dict(manifest_sha256=ref["sha256"]),
            )
            new = dict(orig, id="b", unit="parent-b", row=1, tree="new")
            with self.assertRaisesRegex(ValueError, "shares"):
                disjoint_audit([new], ref, report, rec)
            self.assertEqual(
                0,
                disjoint_audit([dict(new, normalized_prompt_sha256="other")], ref, report, rec)[
                    "overlapping_units"
                ],
            )

    def test_bound_method_is_local_and_released_after_failure(self):
        first, second = Router(), Router()
        provider = sys.modules[__name__]
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with bind_helper(first, provider, "shared_router", lambda n: n + 5) as attached:
                self.assertEqual(1, attached)
                self.assertEqual((6, 2, 2), (first(1), second(1), shared_router(1)))
                raise RuntimeError("stop")
        self.assertNotIn("forward", first.__dict__)
        self.assertEqual(2, first(1))

    def test_no_profile_acceleration_on_cpu(self):
        loaded = Loaded(Router())
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "profile"
            p.write_text(
                json.dumps(dict(format="atlas-loop-execution-v1", certificate=dict(accepted=True)))
            )
            activate_profile(loaded, p, "cpu")
        self.assertEqual(loaded.meta["loop_execution"]["status"], "provider")
        self.assertEqual(loaded.model(2), 3)
        loaded.close()

    def test_true_cache_advances_using_only_recorded_targets(self):
        model = CacheModel()
        case = dict(prefix_ids=[5, 3], target_ids=[6, 4, 3, 7])
        metric, logits = cached_replay(model, "cpu", case, 1, 2)
        self.assertEqual(model.seen, [[[5, 3]], [[6]], [[4]], [[3]]])
        self.assertEqual((4, 8), tuple(logits.shape))
        self.assertEqual(metric["cache_length"], 5)
        self.assertEqual(len(metric["decode_seconds"]), 2)

    def test_fold_physically_removes_coupled_axes_and_restores_all_bytes(self):
        text, layout, recipe = channel_fixture()
        block = layout[0].mlp
        x = torch.tensor([[1.0, 2.0], [-3.0, 5.0], [2.0, -1.0]])
        goal = block(x).detach()
        old = state_sha256(text, 64)
        before = parameter_ledger(text, layout, [0, 0])
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with narrowed(layout, recipe, True):
                torch.testing.assert_close(block(x), goal, atol=0, rtol=0)
                self.assertEqual(tuple(block.down_proj.weight.shape), (2, 2))
                after = parameter_ledger(text, layout, [0, 0])
                self.assertEqual(7, before["resident_parameters"] - after["resident_parameters"])
                self.assertEqual(
                    12,
                    before["ffn_matmul_macs_per_input_position"]
                    - after["ffn_matmul_macs_per_input_position"],
                )
                first = state_sha256(text, 64)
                raise RuntimeError("abort")
        self.assertEqual(old, state_sha256(text, 64))
        with narrowed(layout, recipe, True):
            self.assertEqual(first, state_sha256(text, 64))
        with narrowed(layout, recipe, False):
            self.assertFalse(torch.equal(block(x), goal))

    def test_activation_fit_recovers_known_duplicate(self):
        x = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [2.0, 0.0, 2.0], [0.0, 4.0, 0.0]])
        keys, coeff, err = fit_folds(x, torch.tensor([2]), torch.tensor([0, 1]), 1, 0.000001)
        self.assertEqual(keys, [[0]])
        self.assertAlmostEqual(coeff[0][0], 1.0, places=5)
        self.assertLess(err, 1e-10)

    def test_shards_preserve_auxiliary_bytes_and_change_declared_width(self):
        text, layout, recipe = channel_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source"
            src.mkdir()
            dst = Path(tmp) / "child"
            data = dict(text.state_dict(), unloaded=torch.tensor([17.0]))
            filename = "model-1.safetensors"
            save_file(data, str(src / filename))
            (src / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": sum(t.numel() * 4 for t in data.values())},
                        "weight_map": dict.fromkeys(data, filename),
                    }
                )
            )
            (src / "config.json").write_text(json.dumps({"text_config": {"intermediate_size": 3}}))
            (src / "tokenizer.json").write_bytes(b"tokenizer")
            with narrowed(layout, recipe, True):
                changed = {k for k in text.state_dict() if not k.endswith("down_proj.bias")}
                saved = write_shards(src, dst, text, changed, 2, 3)
                self.assertEqual(28, saved["bytes_removed_from_tensors"])
                with safe_open(str(dst / filename), framework="pt") as reader:
                    for k, t in text.state_dict().items():
                        self.assertTrue(torch.equal(reader.get_tensor(k), t))
                    self.assertTrue(torch.equal(reader.get_tensor("unloaded"), data["unloaded"]))
            self.assertEqual(
                json.loads((dst / "config.json").read_text())["text_config"]["intermediate_size"], 2
            )
            self.assertEqual((dst / "tokenizer.json").read_bytes(), b"tokenizer")
            with safe_open(str(src / filename), framework="pt") as reader:
                self.assertEqual(
                    tuple(reader.get_tensor("layers.0.mlp.down_proj.weight").shape), (2, 3)
                )

    def test_selection_and_gain_estimates_have_correct_sign(self):
        ref = {"1": {"sft": 2.0}, "2": {"sft": 1.8}}
        run = lambda d, one, two: dict(drop=d, panels={"1": {"sft": one}, "2": {"sft": two}})
        candidates = [run(2, 1.8, 1.7), run(4, 1.9, 1.75), run(6, 1.8, 1.85)]
        self.assertIs(min(candidates, key=lambda r: selection_key(r, ref)), candidates[1])
        vals = {
            "published@1": 2.0,
            "published@2": 1.8,
            "dense@1": 1.9,
            "dense@2": 1.7,
            "compact@1": 1.85,
            "compact@2": 1.45,
        }
        rows = [
            dict(
                id=str(i),
                panel="sft",
                group="logic",
                target_tokens=2,
                scores={n: dict(mean_nll_nats=v, sum_nll_nats=2 * v) for n, v in vals.items()},
            )
            for i in range(3)
        ]
        out = audit_contrasts(
            rows, "published", "dense", dict(bootstrap_draws=32, confidence=0.95, bootstrap_seed=9)
        )
        gain = out["compact loop gain minus dense loop gain"]["sft"]
        self.assertAlmostEqual(gain["delta_nats"], 0.2)
        self.assertEqual(gain["interval"]["status"], "larger_second_pass_gain")
