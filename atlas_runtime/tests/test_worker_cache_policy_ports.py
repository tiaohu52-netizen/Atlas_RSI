from types import SimpleNamespace
from pathlib import Path

from atlas_runtime.cache_policy_assessment import CACHE_POLICY_ASSESSMENT_SCHEMA, CACHE_POLICY_MEASUREMENTS_SCHEMA
from atlas_runtime.derivation_program import catalog_operations, compile_program
from atlas_runtime.finite_policy_confirmation import FINITE_POLICY_CONFIRMATION_SCHEMA
from examples.cache_query_model import specimen


def test_catalog_connects_measured_cache_candidates_to_model_free_reassessment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))
    from atlas_worker import Worker, parse_args
    from worker_protocol import operation_index

    index = operation_index(discovery=True)
    ops = catalog_operations([], set(), index)
    assert ops["worker:finite_policy_confirmation"]["schema"] == FINITE_POLICY_CONFIRMATION_SCHEMA
    assert ops["worker:finite_policy_confirmation"]["ports"]["report"]["schema"] == CACHE_POLICY_MEASUREMENTS_SCHEMA
    study = {"space": {"where": {"kind": ["value"]}, "partition": ["kind"], "choices": [None, {"bits": 4, "axis": -1}],
                       "trials": 2}, "max_control_logit_error": 1e-5, "holdout_unit": "prefix"}
    panel = [{"id": "p", "prefix": list(range(8)), "queries": [{"id": "q", "source": "text", "tokens": [17]}]}]
    envelope = {"derive": {"targets": [CACHE_POLICY_ASSESSMENT_SCHEMA], "discover": False,
                           "methods": {
        "sample": {"operation": "worker:cache_policy_study", "request": {"model": "test:cache", "study": study, "panel": panel}},
        "reassess": {"operation": "worker:cache_policy_assessment", "request": {"study": study, "panel": panel}},
    }}}
    plan = compile_program(envelope, ops)
    fit, audit = plan["program"]["steps"][:2]
    assert fit["request"]["op"] == "cache_policy_study"
    assert audit["request"]["op"] == "cache_policy_assessment"
    assert plan["plan"]["status"] == "ready"
    reference = audit["bindings"]["report"]
    assert reference["step"] == fit["id"] and reference["schema"] == CACHE_POLICY_MEASUREMENTS_SCHEMA

    worker = Worker(parse_args(["--device", "cpu"]))
    model = specimen(345)
    loads = []

    def load(spec):
        loads.append(spec)
        return SimpleNamespace(model=model)

    monkeypatch.setattr(worker, "load", load)
    steps = [{"id": fit["id"], "request": fit["request"]}, {"id": audit["id"], "request": audit["request"],
              "bindings": {"/report": {"step": reference["step"], "pointer": "/output/value" + reference["pointer"]}}}]
    query = {"op": "compute_sequence", "steps": steps, "outputs": {
        "fit": {"step": fit["id"], "pointer": "/output"}, "audit": {"step": audit["id"], "pointer": "/output"}}}
    done = worker.handle(query)[-1]["done"]["output"]["value"]
    assert loads == ["test:cache"]
    assert done["steps"][0]["forwards"] > 0 and done["steps"][1]["forwards"] == 0
    assert done["outputs"]["fit"]["schema"] == CACHE_POLICY_MEASUREMENTS_SCHEMA
    assert done["outputs"]["audit"]["schema"] == CACHE_POLICY_ASSESSMENT_SCHEMA
    fit_value, audit_value = (done["outputs"][name]["value"] for name in ("fit", "audit"))
    assert audit_value["recomputed_from_recorded_observations"]
    assert audit_value["frozen_sha256"] == fit_value["frozen"]["sha256"]
    assert audit_value["selection"] == fit_value["selection"]


def test_group_shift_accepts_the_material_contrast_and_preserves_legacy_changes(monkeypatch):
    from atlas_runtime.group_shift import GROUP_SHIFT_SCHEMA
    from atlas_runtime.loss_panel import CONTRAST_SCHEMA, PANEL_SCHEMA, compare

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))
    from atlas_worker import Worker, parse_args
    from worker_protocol import operation_index

    ops = catalog_operations([], set(), operation_index(discovery=True))
    assert ops["worker:group_shift"]["ports"]["changes"]["schema"] == CONTRAST_SCHEMA
    assert ops["worker:group_shift"]["schema"] == GROUP_SHIFT_SCHEMA
    panel = {"schema": PANEL_SCHEMA, "observations": [
        {"document": "one", "material": "a", "losses": {"base": 1.0, "edit": 1.25}},
        {"document": "two", "material": "b", "losses": {"base": 2.0, "edit": 1.5}},
    ]}
    contrast = compare(panel, "base", "edit")
    worker = Worker(parse_args(["--device", "cpu"]))
    request = {"op": "group_shift", "prior": {"a": 0.5, "b": 0.5}, "radius_nats": 0}
    typed = worker.handle(dict(request, changes=contrast, output_contract=GROUP_SHIFT_SCHEMA))[-1]["done"]
    legacy = worker.handle(dict(request, changes=contrast["changes"]))[-1]["done"]
    assert typed["output"]["schema"] == GROUP_SHIFT_SCHEMA
    assert legacy["output"]["schema"] == "application/json"
    assert typed["n_forward"] == legacy["n_forward"] == 0
    assert typed["output"]["value"] == legacy["output"]["value"]
    assert typed["output"]["value"]["nominal"] == -0.125


def test_declare_and_document_shift_publish_their_exact_opt_in_output_types(monkeypatch):
    from atlas_runtime.contract.generated import artifact_id
    from atlas_runtime.document_shift import DOCUMENT_SHIFT_SCHEMA

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "python"))
    from atlas_worker import Worker, parse_args

    worker = Worker(parse_args(["--device", "cpu"]))
    kind = artifact_id("model_manifest", 1)
    call = {"op": "declare", "model": "synth:dense"}
    old = worker.handle(call)
    new = worker.handle(dict(call, output_contract=kind))
    assert "output" not in old[-1]["done"]
    assert new[-1]["done"]["output"]["schema"] == kind
    assert new[-1]["done"]["output"]["value"]["schema"] == kind
    assert new[-1]["done"]["n_forward"] == 0

    call = {"op": "document_shift", "development": {"one": {"a": 0.0}}, "audit": {"two": {"a": 1.0}},
            "prior": {"a": 1.0}, "max_half_subsets": 4}
    legacy = worker.handle(call)[-1]["done"]["output"]
    exact = worker.handle(dict(call, output_contract=DOCUMENT_SHIFT_SCHEMA))[-1]["done"]["output"]
    assert legacy["schema"] == "application/json" and exact["schema"] == DOCUMENT_SHIFT_SCHEMA
    assert exact["value"] == legacy["value"] and exact["value"]["observed_difference_exact"] == "1"
