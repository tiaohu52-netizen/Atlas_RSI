"""Check opt-in typed receipts against existing Worker computations."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.state_response_bank import save_bank
from atlas_runtime.state_study_contracts import POLICY_EXECUTION, PRIOR_FIT, RESPONSE_BANK, SEQUENTIAL_DOSE
from atlas_runtime.transfer_study_contracts import EVALUATION


@pytest.fixture
def operation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))

    def call(name, **request):
        handler = getattr(importlib.import_module("worker_op_" + name), "op_" + name)
        return handler(None, request)[-1]["done"]

    return call


def test_stored_state_banks_freeze_and_replay_with_disjoint_documents(operation, tmp_path):
    def bank(file, ids):
        parent = np.array([0.6, 0.6, 0.8, 0.8])
        doses = np.stack([parent, parent - [0.1, 0.3, 0.3, 0.5], parent + 0.1], axis=1)
        ref = save_bank(tmp_path / file, features=np.zeros((4, 1)), losses=doses,
                        offsets=np.array([0, 2, 4]), document_ids=np.array(ids),
                        feature_names=np.array(["hidden"]), amplitudes=np.array([0.0, 0.5, 1.0]),
                        parent_sha256="parent", edit_sha256="edit", panel_sha256="panel")
        return {"schema": RESPONSE_BANK, "bank": ref}

    fit = bank("fit.npz", ["a", "b"])
    selection = bank("selection.npz", ["c", "d"])
    audit = bank("audit.npz", ["e", "f"])
    spec = {"amplitudes": [0.0, 0.5, 1.0], "tree": {"action": 1.0}}
    policy = {"policy": spec, "selected": digest(spec)}
    prior = {"parent": 0.2, "reduced": 0.6, "state": 0.2}
    settings = {"policy": policy, "priors": [prior], "se_multiple": 1.96}
    legacy = operation("state_prior_fit", fit=fit["bank"], selection=selection["bank"], **settings)
    typed = operation("state_prior_fit", fit=fit, selection=selection, output_contract=PRIOR_FIT, **settings)
    assert legacy["output"]["schema"] == "application/json"
    assert typed["output"]["schema"] == PRIOR_FIT
    assert typed["n_forward"] == legacy["n_forward"] == 0
    frozen = typed["output"]["value"]
    assert {key: frozen[key] for key in legacy["output"]["value"]} == legacy["output"]["value"]
    assert frozen["prior"] == prior
    assert frozen["fit_documents"] == ["a", "b"]
    assert frozen["selection_documents"] == ["c", "d"]

    options = {"policy": policy, "frozen": frozen, "bootstrap": {"seed": 31, "level": 0.95, "draws": 16}}
    result = operation("sequential_dose", bank=audit, output_contract=SEQUENTIAL_DOSE, **options)
    legacy_replay = operation("sequential_dose", bank=audit["bank"], **options)
    assert result["n_forward"] == legacy_replay["n_forward"] == 0
    assert result["output"]["schema"] == SEQUENTIAL_DOSE
    assert legacy_replay["output"]["schema"] == "application/json"
    report = result["output"]["value"]
    assert {key: report[key] for key in legacy_replay["output"]["value"]} == legacy_replay["output"]["value"]
    assert report["document_ids"] == ["e", "f"]
    assert report["physical_document_deltas"] == pytest.approx([-0.2, -0.4])

    refiled = bank("overlap.npz", ["b", "q"])
    with pytest.raises(ValueError, match="overlaps"):
        operation("sequential_dose", bank=refiled, output_contract=SEQUENTIAL_DOSE, **options)
    with pytest.raises(ValueError, match="different controller"):
        operation("sequential_dose", bank=audit, output_contract=SEQUENTIAL_DOSE,
                  **dict(options, policy={"policy": dict(spec, tree={"action": 0.0})}))
    with pytest.raises(ValueError, match="registered digest"):
        operation("sequential_dose", bank=dict(audit, bank=dict(audit["bank"], sha256="bad")),
                  output_contract=SEQUENTIAL_DOSE, **options)


def test_typed_transfer_evaluation_reuses_existing_paired_measurement(operation):
    primary = ["a", "b"]
    reference = {
        "a": {"one": {"x": 3.0, "y": 4.0}, "two": {"x": 3.5, "y": 4.5}},
        "b": {"three": {"x": 5.0, "y": 2.0}, "four": {"x": 5.5, "y": 2.5}},
    }
    candidate = {panel: {doc: {"x": rows["x"] - 2.0, "y": rows["y"] + 2.0}
                         for doc, rows in documents.items()} for panel, documents in reference.items()}
    options = {"arms": {"baseline": reference, "candidate": candidate}, "primary": primary,
               "group_weights": {"x": 0.75, "y": 0.25}, "draws": 16, "seed": 8, "level": 0.95,
               "reference_arm": "baseline"}
    legacy = operation("transfer_evaluation", **options)
    typed = operation("transfer_evaluation", output_contract=EVALUATION, **options)
    assert legacy["output"]["schema"] == "application/json"
    assert typed["output"]["schema"] == EVALUATION
    assert typed["n_forward"] == legacy["n_forward"] == 0
    assert typed["output"]["value"] == legacy["output"]["value"]
    interval = typed["output"]["value"]["versus_reference"]["candidate"]["primary_interval"]
    mean = 0.75 * -2.0 + 0.25 * 2.0
    assert interval == pytest.approx([mean, mean])


def test_typed_state_execution_counts_existing_sensor_and_output_forwards(operation, monkeypatch):
    from atlas_runtime import state_policy_execute
    from worker_op_state_policy_execute import op_state_policy_execute

    calls = []

    def load(model):
        calls.append(model)
        return "physical-parent"

    def execute(loaded, request, device):
        assert loaded == "physical-parent" and device == "cpu"
        return {"native_output_forwards": 3, "sensor_backbone_forwards": 5, "parent_restored": True}

    monkeypatch.setattr(state_policy_execute, "execute", execute)
    worker = SimpleNamespace(device="cpu", load=load)
    with pytest.raises(ValueError, match="unsupported output_contract"):
        op_state_policy_execute(worker, {"model": "checkpoint", "output_contract": RESPONSE_BANK})
    assert calls == []
    legacy = op_state_policy_execute(worker, {"model": "checkpoint"})[0]["done"]
    typed = op_state_policy_execute(worker, {"model": "checkpoint", "output_contract": POLICY_EXECUTION})[0]["done"]
    assert calls == ["checkpoint", "checkpoint"]
    assert "n_forward" not in legacy and typed["n_forward"] == 8
    assert legacy["output"]["value"] == typed["output"]["value"]
