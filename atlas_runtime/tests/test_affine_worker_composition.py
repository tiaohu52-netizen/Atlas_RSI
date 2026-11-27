"""Feed physical affine reads into exact equivalence without reloading a model."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.linear_equivalence import AFFINE_REPRESENTATION, LINEAR_EQUIVALENCE, number
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.tests.test_affine_representation import setup_study


def test_affine_receipt_supplies_exact_pair_and_changed_weight_supplies_witness(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))
    from worker_op_affine_representation import op_affine_representation
    from worker_op_linear_equivalence import op_linear_equivalence

    loaded, settings = setup_study(tmp_path)
    calls = []

    def load(spec):
        calls.append(spec)
        return loaded

    worker = SimpleNamespace(device="cpu", load=load, resident=lambda: ["actual-projection"])
    request = dict(settings, model="actual-projection", output_contract=AFFINE_REPRESENTATION)
    with pytest.raises(ValueError, match="standalone linear definitions"):
        op_affine_representation(worker, request)
    assert not calls
    request.pop("directory")

    before = state_sha256(loaded.model, 4)
    extraction = op_affine_representation(worker, request)[0]["done"]
    assert extraction["output"]["schema"] == AFFINE_REPRESENTATION
    assert extraction["n_forward"] == 2 and state_sha256(loaded.model, 4) == before
    paired = extraction["output"]["value"]

    def prove(**operands):
        return op_linear_equivalence(None, operands)[0]["done"]

    proof = prove(representation=paired, output_contract=LINEAR_EQUIVALENCE)
    assert proof["output"]["schema"] == LINEAR_EQUIVALENCE and proof["n_forward"] == 0
    report = proof["output"]["value"]
    assert report["status"] == "equivalent"
    assert report["operands_sha256"] == {side: digest(paired[side]) for side in ("left", "right")}
    with pytest.raises(ValueError, match="measured left and right pair"):
        prove(representation=paired, left=paired["left"], output_contract=LINEAR_EQUIVALENCE)

    with torch.no_grad():
        loaded.model.coord.bias[0].add_(0.125)
    changed = state_sha256(loaded.model, 4)
    new = op_affine_representation(worker, dict(request))[0]["done"]
    assert new["n_forward"] == 2 and state_sha256(loaded.model, 4) == changed != before
    comparison = prove(left=paired["left"], right=new["output"]["value"]["right"],
                       probes=[{"start": "origin", "word": []}])
    assert comparison["output"]["schema"] == "application/json" and comparison["n_forward"] == 0
    counterexample = comparison["output"]["value"]
    assert counterexample["status"] == "different"
    witness = counterexample["witness"]
    assert witness["start"] == "origin" and witness["word"] == []
    assert number(witness["right"]["0"]) - number(witness["left"]["0"]) == number("1/8")
    assert calls == ["actual-projection", "actual-projection"]
