"""Causal boundary, decorator scope and physical storage controls for loop programs."""

import functools
import sys
import tempfile
import unittest
from unittest.mock import patch
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from atlas_runtime.loop_handoff_checkpoint import copy_payload, portable_core, wrapper
from atlas_runtime.loop_handoff_core import StreamHandoff, handoff
from atlas_runtime.loop_handoff_install import CarryStreams
from atlas_runtime.loop_handoff_search import propose, stencil
from atlas_runtime.loop_handoff_speed import rotate
from atlas_runtime.loop_operator_binding import bind_helper
from atlas_runtime.loop_program import Slot, current_slot, provider_scope, replace
from atlas_runtime.loop_efficiency import checkpoint_inputs, checkpoint_study
from atlas_runtime.loop_delta_kernel import provider_delta
from types import SimpleNamespace


def enter(h, i, settings):
    return (
        h.unsqueeze(-2).expand(*h.shape[:-1], 2, h.shape[-1]).contiguous()
        if i == 0
        else h.unflatten(-1, (2, -1))
    )


def leave(h, i, settings):
    return h.mean(-2) if i == 1 else h.flatten(-2)


class Layer(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self._mhc_physical = i
        self._mhc_settings = {"start": 0, "end": 2, "streams": 2}

    def forward(self, h):
        s = enter(h, self._mhc_physical, self._mhc_settings)
        out = torch.stack((2 * s[..., 0, :] + 1, s[..., 1, :] - 1), -2)
        return leave(out, self._mhc_physical, self._mhc_settings)


class TwoVisits(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Layer(0), Layer(1)])
        self._loop_plan = [0, 1, 0, 1]
        self.abort_after = None

    def forward(self, h):
        for j, i in enumerate(self._loop_plan):
            h = self.layers[i](h)
            if j == self.abort_after:
                raise RuntimeError("interrupted")
        return h


def helper(x):
    return x + 1


def decorated(fn):
    @functools.wraps(fn)
    def call(self, x):
        self.called += 1
        return fn(self, x)

    return call


class Wrapped(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.called = 0

    @decorated
    def forward(self, x):
        return helper(x)


class HandoffTests(unittest.TestCase):
    def test_graph_only_export_retains_the_inherited_execution_profile(self):
        raw = {"reference_corpus": {}, "sources": {}}
        req = {
            "action": "handoff_export",
            "study": raw,
            "protocol": {"inherit_execution_profile": True},
            "search_report": {"action": "handoff_search"},
            "recurrence_report": {"action": "cached_recurrence"},
        }
        with (
            patch("atlas_runtime.loop_reference.read_external_rows", return_value=[]),
            patch("atlas_runtime.loop_efficiency.check_tokenizer"),
            patch("atlas_runtime.loop_handoff_checkpoint.export") as exported,
        ):
            checkpoint_study(None, req, None)
            self.assertIsNone(exported.call_args.args[-1])
            req["protocol"] = {}
            checkpoint_study(None, req, None)
            self.assertEqual(exported.call_args.args[-1], req["recurrence_report"])

    def test_suspending_one_cached_operator_restores_the_installed_instance_on_exit(self):
        test_model = Wrapped()
        provider = sys.modules[__name__]

        def fast(x):
            return x + 5

        with bind_helper(test_model, provider, "helper", fast):
            test_model._atlas_cached_delta = (provider, "helper", fast)
            self.assertEqual(test_model(1), 6)
            with provider_delta(test_model) as inherited:
                self.assertTrue(inherited)
                self.assertEqual(test_model(1), 2)
            self.assertEqual(test_model(1), 6)

    def test_next_study_inherits_the_audited_program_with_unchanged_tensor_identity(self):
        m = dict(
            destination="/models/child", child_digest="same-tensors", recipe_id="measured-program"
        )
        check = dict(model="hf:/models/child", digest=m["child_digest"], program_id=m["recipe_id"])
        audit = dict(
            action="checkpoint_reference",
            evidence={"checkpoints": {"compact": dict(check)}},
            selection={"recipe_id": m["recipe_id"]},
            resources={"target_positions": 154},
        )
        req = dict(
            action="checkpoint_reference",
            study={"model": "hf:/models/parent"},
            protocol={"checkpoints": {}},
            parent_export={
                "action": "handoff_export",
                "selection": {"verified_load": True},
                "evidence": {"manifest": m},
            },
            parent_audit=audit,
        )
        raw, protocol = checkpoint_inputs(req)
        self.assertEqual(
            (raw["model"], raw["weight_digest"], raw["program_id"]), tuple(check.values())
        )
        self.assertEqual(protocol["checkpoints"]["published"], check)
        audit["evidence"]["checkpoints"]["compact"]["program_id"] = "different"
        with self.assertRaisesRegex(ValueError, "same measured child"):
            checkpoint_inputs(req)

    def test_replacing_a_program_preserves_the_parameter_and_original_binding_on_abort(self):
        model = TwoVisits()
        plans = SimpleNamespace(text=model, first=0, last=1)
        x = torch.tensor([[[1.0, 2.0]]])
        original = model(x)
        scalar = StreamHandoff(x, [0.5, 0.25, 0.0])
        replace(plans, Slot("first", scalar))
        programmed = model(x)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with provider_scope(plans):
                self.assertTrue(torch.equal(original, model(x)))
                raise RuntimeError("interrupted")
        self.assertIs(current_slot(model).module, scalar)
        self.assertTrue(torch.equal(programmed, model(x)))
        old = replace(plans, Slot("carry", CarryStreams()))
        self.assertIs(old.module, scalar)
        self.assertEqual(list(model.parameters()), [])
        replace(plans, old)
        self.assertIs(next(model.parameters()), scalar.coefficients)
        replace(plans, None)
        self.assertTrue(torch.equal(original, model(x)))

    def test_exact_first_pass_and_retained_streams_across_repeated_forwards(self):
        m = TwoVisits()
        x = torch.tensor([[[1.0, -2.0]]], dtype=torch.bfloat16)
        official = m(x)
        with handoff(m, 0, 1, StreamHandoff(x, [0.0, 0.0, 0.0])):
            self.assertTrue(torch.equal(official, m(x)))
        with handoff(m, 0, 1, StreamHandoff(x, [1.0, 0.0, 0.0])):
            mathematical = m(x)
        m._loop_plan = [0, 1]
        short = m(x)
        with handoff(m, 0, 1, CarryStreams()) as calls:
            self.assertTrue(torch.equal(short, m(x)))
            self.assertEqual(calls["transfers"], 0)
            m._loop_plan = [0, 1, 0, 1]
            m.abort_after = 1
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                m(x)
            m.abort_after = None
            self.assertTrue(torch.equal(m(x), mathematical))
            self.assertFalse(torch.equal(official, mathematical))
            self.assertEqual(calls["transfers"], 1)
        self.assertTrue(torch.equal(official, m(x)))

    def test_portable_specialization_has_no_installed_parameters_and_reads_the_true_second_visit(
        self,
    ):
        ns = {}
        exec(compile(portable_core(), "atlas_stream_handoff.py", "exec"), ns)
        text = TwoVisits()
        x = torch.tensor([[[1.0, 2.0]]])
        with handoff(text, 0, 1, CarryStreams()):
            reference = text(x)
        cfg = dict(
            format="atlas.stream_handoff/1", mode="carry", id="fixture", first_layer=0, last_layer=1
        )
        ns["install_program"](text, cfg)
        self.assertEqual(sum(p.numel() for p in text.parameters()), 0)
        self.assertEqual(text._atlas_handoff_program_id, "fixture")
        self.assertTrue(torch.equal(text(x), reference))
        self.assertEqual(text._atlas_handoff_calls["transfers"], 1)
        config = {
            "auto_map": {
                "AutoConfig": "my_config.C",
                "AutoModel": "my_model.M",
                "AutoModelForCausalLM": "my_model.L",
            },
            "architectures": ["L"],
        }
        rendered = wrapper(config)
        compile(rendered, "modeling_atlas_handoff.py", "exec")
        self.assertEqual(config["auto_map"]["AutoConfig"], "my_config.C")
        self.assertEqual(config["architectures"], ["AtlasL"])

    def test_rebinding_keeps_decorator_and_other_instance(self):
        a, b = Wrapped(), Wrapped()
        with bind_helper(a, sys.modules[__name__], "helper", lambda x: x + 5) as count:
            self.assertEqual((count, a(1), b(1), a.called, b.called), (1, 6, 2, 1, 1))
        self.assertEqual((a(1), a.called), (2, 2))

    def test_terminal_program_curvature_matches_observed_quadratic(self):
        step = np.array([0.25, 0.25, 0.125])
        grid = stencil(step)
        center = np.array([0.35, -0.15, 0.06])
        loss = lambda v: float(np.square(np.asarray(v) - center).sum())
        measured = {n: {"sft": loss(v), "corpus": loss(v) + 0.1} for n, v in grid.items()}
        protocol = dict(
            coefficient_limits=[4, 4, 1],
            curvature_floor=0.1,
            trust_radii=[0.5, 1, 2],
            selection_candidates=8,
        )
        proposed, models = propose(measured, grid, step, protocol)
        np.testing.assert_allclose(models["sft"]["hessian"], 2 * np.diag(step**2), atol=1e-12)
        self.assertIn("parent", proposed)
        self.assertLess(min(loss(v) for v in proposed.values()), loss([0.0, 0.0, 0.0]))

    def test_only_unchanged_tensor_payloads_are_shared(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "a.safetensors"
            src.write_bytes(b"tensor")
            dst = root / "b.safetensors"
            c = Counter()
            copy_payload(src, dst, c, True)
            self.assertTrue(src.samefile(dst))
            self.assertEqual(c["shared_tensor_files"], 1)
            src = root / "config.json"
            src.write_text("{}")
            dst = root / "cfg.json"
            copy_payload(src, dst, c, True)
            self.assertFalse(src.samefile(dst))

    def test_counterbalanced_timing_order_visits_every_position(self):
        arms = ["a", "b", "c", "d", "e", "f"]
        rows = [rotate(arms, i) for i in range(12)]
        self.assertTrue(all(sorted(row) == arms for row in rows))
        for column in zip(*rows):
            self.assertEqual(Counter(column), {arm: 2 for arm in arms})
