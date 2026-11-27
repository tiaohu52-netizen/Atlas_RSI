"""Tests for paper-calibrated Live Probes, Diff-Certification, and `worker.live` action='probe'."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT, ROOT / "python"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from atlas_runtime.live_probes import diff_certify, run_live_probe
from worker_op_live import op_live
from worker_op_live_probe import op_live_probe, operation_modes
from worker_protocol import schema_id


def test_diff_certification_three_states() -> None:
    wb = [[0.6, -0.2, 0.3], [0.2, 0.5, -0.4], [-0.3, 0.4, 0.5]]
    # Tiny perturbation strictly below logit_gap -> P1 certified
    wa_small = [[wb[r][c] + (0.002 if r == c else 0.0) for c in range(3)] for r in range(3)]
    cert = diff_certify({"w_before": wb, "w_after": wa_small, "x": [0.5, -0.3, 0.4], "eps": 0.01, "logit_gap": 0.5})
    assert cert["status"] == "certified"
    assert cert["precision"] == "P1"
    assert cert["margin_to_flip_headroom"] > 0.0
    assert cert["mechanism"]["probe_kind"] == "diff_certify"

    # Large concrete change exceeding logit_gap -> P0 refuted with witness
    wa_big = [[wb[r][c] + (0.8 if r == 0 else 0.0) for c in range(3)] for r in range(3)]
    ref = diff_certify({"w_before": wb, "w_after": wa_big, "x": [1.0, 0.5, 0.5], "eps": 0.01, "logit_gap": 0.2})
    assert ref["status"] == "refuted"
    assert ref["precision"] == "P0"
    assert ref["mechanism"]["counterexample"] is not None


def test_worker_live_probe_all_five_modes() -> None:
    report_schema = schema_id("specimen_operator_report")
    assert set(operation_modes) == {
        "diff_certify",
        "leace_audit",
        "rome_propose",
        "outlier_int8_audit",
        "hybrid_margin_probe",
    }

    r_diff = op_live_probe(
        None,
        {
            "action": "diff_certify",
            "w_before": [[0.4, 0.1], [-0.2, 0.5]],
            "w_after": [[0.401, 0.1], [-0.2, 0.501]],
            "logit_gap": 0.5,
            "output_contract": report_schema,
        },
    )[0]["done"]["output"]
    assert r_diff["schema"] == report_schema
    assert r_diff["value"]["family"] == "live_probe"
    assert r_diff["value"]["status"] == "certified"

    h_rows = [[1.0, 0.5, -0.2], [1.2, 0.6, 0.3], [-1.1, -0.4, 0.1], [-0.9, -0.5, -0.2]]
    z_rows = [[1.0], [1.0], [-1.0], [-1.0]]
    r_leace = op_live_probe(
        None,
        {"action": "leace_audit", "H": h_rows, "Z": z_rows, "output_contract": report_schema},
    )[0]["done"]["output"]
    assert r_leace["value"]["status"] == "ready"
    assert r_leace["value"]["post_erasure_linear_probe_r2"] <= 1e-10

    r_rome = op_live_probe(
        None,
        {
            "action": "rome_propose",
            "W": [[0.5, -0.3, 0.2, 0.1], [0.1, 0.4, -0.5, 0.2], [-0.2, 0.1, 0.3, 0.4]],
            "K_preserve": [
                [2.0, 0.0, 0.02, 0.0],
                [0.0, 2.0, 0.0, 0.02],
                [1.2, 0.8, 0.04, 0.0],
                [0.6, -0.4, 0.0, 0.04],
            ],
            "k_star": [0.8, 0.6, 1.5, 1.2],
            "v_target": [2.2, -1.4, 1.5],
            "output_contract": report_schema,
        },
    )[0]["done"]["output"]
    assert r_rome["value"]["status"] == "ready"
    assert "delta_W" in r_rome["value"]

    r_int8 = op_live_probe(
        None,
        {
            "action": "outlier_int8_audit",
            "X": [[1.0, 0.2, 0.1], [20.0, 0.3, -0.2], [0.4, -0.5, 0.8]],
            "W": [[0.5, 0.1, 0.2], [-0.3, 0.4, 0.1]],
            "mode": "mixed_precision",
            "output_contract": report_schema,
        },
    )[0]["done"]["output"]
    assert r_int8["value"]["status"] == "ready"

    r_hyb = op_live_probe(
        None,
        {
            "action": "hybrid_margin_probe",
            "prompt_tokens": [1, 2, 4],
            "eps": 1e-5,
            "output_contract": report_schema,
        },
    )[0]["done"]["output"]
    assert r_hyb["value"]["status"] == "certified"
    assert r_hyb["value"]["precision"] == "P1"


def test_live_session_boundary_probe_on_torch_model() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class TinyCausal(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(vocab_size=8)
            self.emb = nn.Embedding(8, 6)
            self.hidden = nn.Linear(6, 6, bias=False)
            self.head = nn.Linear(6, 8, bias=False)

        def forward(self, input_ids):
            h = self.hidden(self.emb(input_ids))
            return SimpleNamespace(logits=self.head(torch.relu(h)))

    torch.manual_seed(0)
    model = TinyCausal()
    loaded = SimpleNamespace(model=model, manifest={"weight_hash": "sha256:" + "0" * 64}, meta={})
    worker = SimpleNamespace(
        device="cpu",
        load=lambda _spec: loaded,
        unload=lambda _spec: None,
    )

    op_live(worker, {"action": "open", "session": "s-probe", "model": "tiny-causal", "input_ids": [1, 2]})
    try:
        # 1) Live LEACE concept erasure audit hooking `hidden` over token prefixes
        res_leace = op_live(
            worker,
            {
                "action": "probe",
                "session": "s-probe",
                "expected_revision": 0,
                "expected_position": 0,
                "probe": {
                    "mode": "leace_audit",
                    "module_name": "hidden",
                    "input_ids_batch": [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 0]],
                    "Z": [[1.0], [1.0], [1.0], [1.0], [-1.0], [-1.0], [-1.0], [-1.0]],
                },
            },
        )[0]["done"]["live"]
        assert res_leace["revision"] == 0
        assert res_leace["position"] == 0
        assert res_leace["probe"]["status"] == "ready"
        assert res_leace["mechanism"]["probe_kind"] == "leace_audit"

        # 2) Live ROME patch proposal directly extracting `hidden.weight`
        res_rome = op_live(
            worker,
            {
                "action": "probe",
                "session": "s-probe",
                "expected_revision": 0,
                "expected_position": 0,
                "probe": {
                    "mode": "rome_propose",
                    "parameter": "hidden.weight",
                    "K_preserve": [
                        [2.0, 0.0, 0.0, 0.02, 0.0, 0.0],
                        [0.0, 2.0, 0.0, 0.0, 0.02, 0.0],
                        [0.0, 0.0, 2.0, 0.0, 0.0, 0.02],
                        [1.2, 0.9, 0.4, 0.05, 0.0, 0.0],
                        [0.5, -0.8, 0.3, 0.0, 0.05, 0.0],
                        [-0.4, 0.6, 0.9, 0.0, 0.0, 0.05],
                    ],
                    "k_star": [0.6, 0.5, 0.4, 1.5, 1.2, 0.9],
                    "v_target": [1.2, -0.8, 0.6, 0.2, -0.4, 0.5],
                    "specificity_tolerance": 0.25,
                },
            },
        )[0]["done"]["live"]
        assert res_rome["probe"]["status"] == "ready"
        assert res_rome["probe"]["proposed_edit"]["parameter"] == "hidden.weight"
    finally:
        op_live(worker, {"action": "close", "session": "s-probe", "expected_revision": 0, "expected_position": 0})
