"""Exercise discovery and replay recipes through the regular Atlas entry points."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
ATLAS = Path(os.environ.get("ATLAS_BIN", ROOT / "target" / "debug" / (
    "atlas.exe" if os.name == "nt" else "atlas"
)))


def test_worker_declarations_are_visible_without_numeric_backends():
    result = subprocess.run(
        [sys.executable, "-B", "-I", "-S", "-X", "utf8",
         str(ROOT / "python" / "atlas_worker.py")],
        input='{"op":"ping","inventory":true}\n',
        capture_output=True, text=True, encoding="utf-8", cwd=ROOT, check=True,
    )
    done = json.loads(result.stdout)["done"]
    entries = {row["name"]: row["extensions"]["worker"] for row in done["operation_index"]}
    assert set(entries) == set(done["operations"])
    assert done["n_forward"] == 0
    assert entries["live"]["entry"] == "live"
    assert entries["backend"]["entry"] == "backend"
    assert entries["partition_law"]["ports"]["output"] == "atlas.partition_law/1"
    assert entries["partition_response"]["ports"]["inputs"]["law"] == {
        "schema": "atlas.partition_law/1", "required": True,
    }
    assert entries["measurement"]["ports"]["output"] == "atlas.measurement_session/1"
    assert entries["measurement"]["effect"] == "write"
    assert entries["loop_policy"]["ports"]["inputs"]["observations"]["schema"] == (
        entries["loop_capture"]["ports"]["output"]
    )
    assert entries["loop_audit"]["ports"]["inputs"]["policy"]["schema"] == (
        entries["loop_policy"]["ports"]["output"]
    )
    assert entries["export_weight_patch"]["effect"] == "write"
    assert "output" not in entries["export_weight_patch"]["ports"]
    assert "reference_corpus" in entries["loop_distribution"]["port_gap"]
    assert entries["prequential"]["ports"]["inputs"]["events"]["schema"] == "atlas.expert_log_losses/1"
    assert entries["prequential"]["ports"]["output"] == "atlas.prequential_report/1"
    modes = {row["id"]: row["extensions"]["worker"] for row in done["mode_index"]}
    choose = modes["worker_mode:quantization_study/select"]
    audit = modes["worker_mode:quantization_study/audit"]
    assert choose["operation"] == audit["operation"] == "quantization_study"
    assert choose["ports"]["output"] == audit["ports"]["inputs"]["selection"]["schema"]
    projections = {row["name"]: row for row in done["projection_index"]}
    assert projections["partition_odds"]["declaration"]["output_schema"] == "atlas.partition_odds/1"
    assert projections["activation_spectrum"]["declaration"]["output_schema"] == "atlas.activation_spectrum/1"


def test_discovery_lists_installed_worker_methods_without_importing_them(tmp_path):
    signature = tmp_path / "atlas_lazy_worker-1.0.dist-info"
    signature.mkdir()
    (signature / "METADATA").write_text("Name: atlas-lazy-worker\nVersion: 1.0\n", encoding="utf-8")
    (signature / "entry_points.txt").write_text(
        "[atlas.worker_ops]\nlazy_worker = lazy_implementation:run\n"
        "[atlas.forward_projections]\nlazy_projection = lazy_implementation:run\n"
        "typed_projection = lazy_implementation:run\n", encoding="utf-8",
    )
    (signature / "atlas_forward_projections.json").write_text(json.dumps({
        "typed_projection": {"output_schema": "extension.projected/1"},
    }), encoding="utf-8")
    (tmp_path / "lazy_implementation.py").write_text(
        "raise RuntimeError('discovery imported an installed operation')\n", encoding="utf-8",
    )
    script = (
        "import runpy,sys;"
        "sys.path.insert(0,sys.argv[1]);"
        "entry=runpy.run_path(sys.argv[2],run_name='atlas_discovery_test');"
        "raise SystemExit(entry['main']([]))"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-I", "-S", "-X", "utf8", "-c", script,
         str(tmp_path), str(ROOT / "python" / "atlas_worker.py")],
        input='{"op":"ping","inventory":true}\n',
        capture_output=True, text=True, encoding="utf-8", cwd=ROOT, check=True,
    )
    done = json.loads(result.stdout)["done"]
    rows = done["operation_index"]
    row = next(row for row in rows if row["name"] == "lazy_worker")
    assert row["status"] == "declared"
    assert row["extensions"]["worker"]["module"] == "lazy_implementation:run"
    projections = {row["name"]: row for row in done["projection_index"]}
    assert projections["lazy_projection"]["status"] == "declared"
    assert "No output schema" in projections["lazy_projection"]["reason"]
    assert projections["typed_projection"]["declaration"]["output_schema"] == "extension.projected/1"


@pytest.fixture
def atlas(tmp_path):
    if not ATLAS.is_file():
        pytest.skip("run with ATLAS_BIN pointing to the current native executable")
    env = dict(os.environ, ATLAS_ROOT=str(ROOT), ATLAS_PYTHON=sys.executable, ATLAS_DEVICE="cpu",
               ATLAS_WORK=str(tmp_path / "work"), ATLAS_TMPDIR=str(tmp_path / "tmp"))
    env.pop("ATLAS_MATH_METHODS", None)
    env.pop("ATLAS_COMPOSITIONS", None)
    env.pop("ATLAS_BACKENDS", None)

    def invoke(*args):
        result = subprocess.run([str(ATLAS), *map(str, args)], cwd=ROOT, env=env,
                                capture_output=True, text=True, encoding="utf-8")
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(result.stdout)

    return invoke


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def replay(atlas, call):
    assert call["argv"][0] == "atlas"
    assert call["missing"] == []
    assert call["conditions"]["execution"] == "explicit"
    return atlas(*call["argv"][1:])


def test_discovery_connects_typed_worker_ports_and_math_methods(atlas, tmp_path):
    report = atlas("capability", "inventory", "--kind", "worker", "--query", "partition")
    assert report["sources"]["worker"]["status"] == "loaded"
    assert {"worker:partition_law", "worker:partition_response"} <= {
        item["id"] for item in report["entries"]
    }
    data = tmp_path / "odds.json"
    write(data, {"schema": "atlas.partition_odds/1", "id": "header-only"})
    entry = atlas("capability", "explain", "worker:partition_law",
                  "--depth", 4, "--data", data)
    assert entry["dataflow"]["downstream"]["worker:partition_response"] == [
        "schema:atlas.partition_law/1", "worker:partition_response",
    ]
    assert any(path[-1].endswith("odds.json")
               for path in entry["dataflow"]["upstream"].values())
    step = entry["research_step"]
    assert step["kind"] == "worker"
    assert step["output_schema"] == "atlas.partition_law/1"
    assert step["bindings"]["odds"]["kind"] == "missing"

    math = atlas("capability", "explain", "formula:routing_additive_null_formula")
    assert any(edge["from"] == "operation:math.additive_null"
               and edge["relation"] == "uses_formula" for edge in math["incoming"])


def test_discovery_connects_forward_projection_requests_to_typed_consumers(atlas, tmp_path):
    projection = atlas("capability", "explain", "projection:partition_odds", "--depth", 4)
    view = projection["declaration"]["derive_view"]
    assert view["schema"] == "atlas.partition_odds/1"
    assert view["consumer"]["project"]["name"] == "partition_odds"
    assert projection["call"]["request"]["consumers"]["projected"] == view["consumer"]
    assert "/consumers/projected/project/options/groups" in projection["call"]["missing"]
    assert projection["dataflow"]["downstream"]["worker:partition_law"] == [
        "schema:atlas.partition_odds/1", "worker:partition_law",
    ]
    request = projection["call"]["request"]
    request.pop("kwargs")
    request.update(model="synth:dense", input_ids=[1, 2, 3])
    request["consumers"]["projected"].update(source="output", path=["logits"])
    request["consumers"]["projected"]["project"]["options"] = {
        "groups": {"first": [0]}, "remainder": "other",
    }
    path = tmp_path / "projection.json"
    write(path, request)
    ready = atlas("capability", "prepare", "projection:partition_odds", "--request", path)["call"]
    done = replay(atlas, ready)["done"]
    observed = done["output"]["value"]["consumers"]["projected"]["projection"]
    assert done["n_forward"] == 1
    assert observed["schema"] == view["schema"]
    assert observed["row_shape"] == [1, 3]


def test_prepared_component_calls_the_real_catalog(atlas, tmp_path):
    operation = "operation:tokens.coverage"
    draft = atlas("capability", "prepare", operation)["call"]
    assert draft["missing"] == ["/inputs/request"]
    draft["request"]["inputs"]["request"] = {
        "kind":"inline", "value":{"schema":"atlas.tokens.coverage_input/1", "value":{
            "train":[[1, 2, 3], [1, 2]], "holdout":[[1, 4]], "vocab_size":8, "top_k":2,
        }},
    }
    path = tmp_path / "component.json"
    write(path, draft["request"])
    ready = atlas("capability", "prepare", operation, "--request", path)["call"]
    result = replay(atlas, ready)
    assert result["status"] == "ready"
    assert result["output"]["schema"] == "atlas.tokens.coverage/1"


def test_prepared_formula_goes_through_compute(atlas, tmp_path):
    formula = "formula:actsparsity_rate"
    draft = atlas("capability", "prepare", formula)["call"]
    assert draft["missing"] == ["/inputs/0/value"]
    draft["request"]["inputs"][0]["value"] = 0.25
    path = tmp_path / "formula.json"
    write(path, draft["request"])
    ready = atlas("capability", "prepare", formula, "--request", path)["call"]
    result = replay(atlas, ready)
    assert result["outputs"][0]["value"] == pytest.approx(0.75)


def test_prepared_backend_uses_caller_corpus_and_explicit_launch(atlas, tmp_path):
    providers = atlas("capability", "explain", "quantity:corpus.line_count")["incoming"]
    backend = next(edge["from"] for edge in providers if edge["from"].startswith(
        "backend_capability:internal-file/"
    ))
    draft = atlas("capability", "prepare", backend)["call"]
    source = tmp_path / "input.txt"
    source.write_bytes(b"alpha\nbeta\n")
    draft["request"]["model"]["id"] = "file-measurement"
    draft["request"]["corpus"] = {"id": "real-file", "uri": str(source), "format": "text_utf8"}
    path = tmp_path / "backend.json"
    write(path, draft["request"])
    ready = atlas("capability", "prepare", backend, "--request", path)["call"]
    result = replay(atlas, ready)
    assert result["status"] == "ok"
    assert result["value"] == 2


def test_prepared_worker_replays_through_worker_boundary(atlas, tmp_path):
    path = tmp_path / "worker.json"
    ready = atlas("capability", "prepare", "worker:ping", "--write-request", path)["call"]
    assert json.loads(path.read_text(encoding="utf-8")) == {"op":"ping"}
    assert replay(atlas, ready)["done"]["n_forward"] == 0


def test_quantization_modes_prepare_original_worker_and_link_frozen_selection(atlas):
    choose = "worker_mode:quantization_study/select"
    audit = "worker_mode:quantization_study/audit"
    schema = "schema:atlas.quantization_selection/1"
    selected = atlas("capability", "explain", choose, "--depth", 2)
    assert selected["dataflow"]["downstream"][audit] == [schema, audit]
    reserved = atlas("capability", "explain", audit, "--depth", 2)
    assert reserved["dataflow"]["upstream"][choose] == [schema, choose]
    step = reserved["research_step"]
    assert step["request"]["op"] == "quantization_study"
    assert step["request"]["mode"] == "audit"
    assert step["bindings"]["selection"]["kind"] == "missing"
    assert step["bindings"]["selection"]["schema"] == "atlas.quantization_selection/1"

    draft = atlas("capability", "prepare", audit)["call"]
    assert draft["request"]["op"] == "quantization_study"
    assert draft["request"]["mode"] == "audit"
    assert set(draft["missing"]) == {"/manifest", "/panel", "/selection"}


def test_prepare_reports_and_runs_a_zero_forward_worker_calculation(atlas, tmp_path):
    operation = "worker:document_shift"
    draft = atlas("capability", "prepare", operation)["call"]
    assert set(draft["missing"]) == {"/development", "/audit", "/prior", "/max_half_subsets"}
    draft["request"].update(
        development={"development-document":{"a":3}}, audit={"audit-document":{"a":-2}},
        prior={"a":1.0}, max_half_subsets=4,
    )
    path = tmp_path / "document-shift.json"
    write(path, draft["request"])
    ready = atlas("capability", "prepare", operation, "--request", path)["call"]
    result = replay(atlas, ready)["done"]
    assert result["n_forward"] == 0
    assert result["output"]["value"]["observed_difference"] == -5
