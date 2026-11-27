from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.model_identity import state_sha256
from atlas_runtime.parameter_edit import ParameterEditRestoreError
from atlas_runtime.weight_study import run
from examples.study_vision_weights import study_cases, vision
from python.worker_op_weight_study import op_weight_study


def test_committed_state_and_alias_invalidations_follow_physical_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR", str(tmp_path))
    model = vision()
    model.shared = torch.nn.Module()
    model.shared.register_parameter("bias", model.stem.bias)
    invalidated = []
    regions = {path: SimpleNamespace(graph=True, versions=1, counted=invalidated.append) for path in ("stem", "shared", "other")}
    engine = SimpleNamespace(suspended=False, active={"measured"}, regions=regions)
    loaded = SimpleNamespace(model=model, meta={}, graph_execution=engine)
    studies = study_cases()
    base = state_sha256(model, 8)
    with pytest.raises(ValueError, match="different physical parent"):
        run(loaded, dict(studies["dry"], expected_parent_sha256="stale"), "cpu")
    dry = run(loaded, studies["dry"], "cpu")
    assert dry["eligible"] and dry["state_sha256"] == base == state_sha256(model, 8)
    with pytest.raises(ValueError, match="frozen physical"):
        run(loaded, dict(studies["commit"], expected_candidate_sha256="other"), "cpu")
    paired = run(loaded, dict(studies["paired"], expected_candidate_sha256=dry["candidate_edits_sha256"]), "cpu")
    assert paired["state_sha256"] == base and state_sha256(model, 8) == base
    changed = run(loaded, dict(studies["commit"], expected_parent_sha256=base), "cpu")
    assert changed["committed"] and changed["state_sha256"] == state_sha256(model, 8) != base
    assert engine.suspended is False and engine.active == {"measured"}
    assert regions["shared"].graph is None and regions["stem"].graph is None and regions["other"].graph is True
    assert len(invalidated) == 2 and list(tmp_path.iterdir()) == []


def test_commit_invalidation_error_restores_weights_and_suspended_engine(tmp_path, monkeypatch):
    import atlas_runtime.weight_study as operation
    monkeypatch.setenv("ATLAS_TMPDIR", str(tmp_path))
    model = vision()
    base = state_sha256(model, 7)
    engine = SimpleNamespace(suspended=False, active={"plan"})
    loaded = SimpleNamespace(model=model, graph_execution=engine)

    def fail(*unused):
        assert engine.suspended
        raise ArithmeticError("failed graph update")

    monkeypatch.setattr(operation, "_invalidate_aliases", fail)
    with pytest.raises(ArithmeticError, match="failed graph"):
        run(loaded, study_cases()["commit"], "cpu")
    assert state_sha256(model, 3) == base and not engine.suspended and engine.active == {"plan"}
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("persistent", [False, True])
def test_mutated_buffer_cannot_leave_a_contaminated_model_in_the_worker(persistent):
    model = vision()
    model.register_buffer("offset", torch.zeros(1), persistent=persistent)
    def mutate(module, args):
        module.offset.add_(1)
    model.register_forward_pre_hook(mutate)
    removed = []
    loaded = SimpleNamespace(model=model, meta={})
    worker = SimpleNamespace(device="cpu", resident=lambda: ["vision"], load=lambda _: loaded, unload=removed.append)
    with pytest.raises(ParameterEditRestoreError, match="differs after research"):
        op_weight_study(worker, dict(model="vision", study=study_cases()["before"]))
    assert removed == ["vision"]
