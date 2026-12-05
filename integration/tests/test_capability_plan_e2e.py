"""Real-catalog multi-hop planner: plan by every input port, then execute.

The first concrete path is `check.artifact`: `atlas.value.json/1` in,
`atlas.check_report/1` out. It proves the planner and runner share the same
Catalog and do not need a second human-authored plan for a simple edge.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
ATLAS = ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_plan_and_run_real_catalog(tmp_path):
    env = os.environ.copy()
    env["ATLAS_ROOT"] = str(ROOT)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "atlas_runtime"), str(ROOT / "python"),
         env.get("PYTHONPATH", "")]
    )
    plan_path = tmp_path / "plan.json"
    inputs_path = tmp_path / "inputs.json"
    run_path = tmp_path / "run.json"
    plan = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.value.json/1",
         "--to", "atlas.check_report/1",
         "--out", str(plan_path)],
        capture_output=True, text=True, env=env,
    )
    if plan.returncode != 0:
        pytest.fail("capability plan failed:\n%s\n%s" % (plan.stdout, plan.stderr))
    generated = json.loads(plan_path.read_text(encoding="utf-8"))
    assert generated["schema"] == "atlas.capability_plan/1"
    if os.environ.get("ATLAS_CODE_VERSION"):
        assert generated["meta"]["code_version"] == os.environ["ATLAS_CODE_VERSION"]
    assert generated["complete"] is True
    assert [node["operation"] for node in generated["nodes"]] == ["check.artifact"]
    assert generated["inputs"] == [
        {"name": "atlas.value.json/1", "schema": "atlas.value.json/1"}
    ]

    inputs_path.write_text(json.dumps({
        "atlas.value.json/1": {"probe": "capability-plan-e2e"}
    }), encoding="utf-8")
    run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(plan_path),
         "--inputs", str(inputs_path),
         "--out", str(run_path)],
        capture_output=True, text=True, env=env,
    )
    if run.returncode != 0:
        pytest.fail("capability run failed:\n%s\n%s" % (run.stdout, run.stderr))
    result = json.loads(run_path.read_text(encoding="utf-8"))
    assert result["schema"] == "atlas.shared_plan_result/1"
    assert result["complete"] is True
    if os.environ.get("ATLAS_CODE_VERSION"):
        assert result["code_version"] == os.environ["ATLAS_CODE_VERSION"]
    assert result["steps"]["n1"]["operation"] == "check.artifact"
    assert result["steps"]["n1"]["provenance"]["operation_version"] == "1"
    assert result["steps"]["n1"]["status"] == "ready"
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_plan_real_two_hop_chain(tmp_path):
    plan_path = tmp_path / "chain.json"
    plan = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.capability_request/1",
         "--to", "atlas.capability_explanation/1",
         "--out", str(plan_path)],
        capture_output=True, text=True,
    )
    if plan.returncode != 0:
        pytest.fail("capability chain failed:\n%s\n%s" % (plan.stdout, plan.stderr))
    generated = json.loads(plan_path.read_text(encoding="utf-8"))
    assert generated["complete"] is True
    assert [node["operation"] for node in generated["nodes"]] == [
        "capability.negotiate", "capability.explain"
    ]
    assert generated["nodes"][1]["inputs"]["contract"] == "cell:n1"
    assert generated["roots"] == ["cell:n2"]


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_discovery_finds_second_order_targets(tmp_path):
    report_path = tmp_path / "discovery.json"
    run = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--from", "atlas.capability_request/1",
         "--depth", "3",
         "--limit", "50",
         "--out", str(report_path)],
        capture_output=True, text=True,
    )
    if run.returncode != 0:
        pytest.fail("capability discover failed:\n%s\n%s" % (run.stdout, run.stderr))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema"] == "atlas.capability_discovery/1"
    if os.environ.get("ATLAS_CODE_VERSION"):
        assert report["meta"]["code_version"] == os.environ["ATLAS_CODE_VERSION"]
    assert report["truncated"] is False
    targets = {item["schema"]: item for item in report["targets"]}
    assert targets["atlas.capability_contract/1"]["depth"] == 1
    assert targets["atlas.capability_explanation/1"]["depth"] == 2
    assert targets["atlas.capability_explanation/1"]["path"] == [
        "capability.negotiate", "capability.explain"
    ]
    assert report["states_explored"] >= 3


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_discovery_compact_mode_omits_plans(tmp_path):
    report_path = tmp_path / "compact.json"
    run = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--from", "atlas.capability_request/1",
         "--depth", "3",
         "--limit", "50",
         "--no-plans",
         "--out", str(report_path)],
        capture_output=True, text=True,
    )
    if run.returncode != 0:
        pytest.fail("compact discovery failed:\n%s\n%s" % (run.stdout, run.stderr))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["targets"]
    assert all("plan" not in target for target in report["targets"])
    assert report["meta"]["include_plans"] is False


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_discovery_summary_mode_omits_transitions(tmp_path):
    report_path = tmp_path / "summary.json"
    run = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--from", "atlas.capability_request/1",
         "--depth", "3",
         "--limit", "50",
         "--summary",
         "--out", str(report_path)],
        capture_output=True, text=True,
    )
    if run.returncode != 0:
        pytest.fail("summary discovery failed:\n%s\n%s" % (run.stdout, run.stderr))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["targets"]
    assert report["combinations"] == []
    assert all("plan" not in target for target in report["targets"])
    assert report["meta"]["include_combinations"] is False


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_audit_reports_connectivity(tmp_path):
    audit_path = tmp_path / "audit.json"
    run = subprocess.run(
        [str(ATLAS), "capability", "audit", "--out", str(audit_path)],
        capture_output=True, text=True,
    )
    if run.returncode != 0:
        pytest.fail("capability audit failed:\n%s\n%s" % (run.stdout, run.stderr))
    report = json.loads(audit_path.read_text(encoding="utf-8"))
    assert report["schema"] == "atlas.capability_audit/1"
    if os.environ.get("ATLAS_CODE_VERSION"):
        assert report["meta"]["code_version"] == os.environ["ATLAS_CODE_VERSION"]
    assert report["operations"] > 0
    assert report["schemas"] > 0
    assert report["direct_links"] > 0
    assert report["components_with_cross_links"] > 0
    assert report["producerless_inputs"]
    assert report["unconsumed_outputs"]
    assert report["operations_with_optional_ports"] >= 1
    assert report["operations_with_constraints"] >= 1
    facts = {item["operation"]: item for item in report["policy_operations"]}
    build_report = facts["ledger.build_report"]
    assert build_report["optional_ports"] == ["role", "extra", "cross_model"]
    assert build_report["constraints"] == [
        {"kind": "at_least_one", "ports": ["role", "extra"]}
    ]
    meta = report["meta"]
    assert meta["unregistered_port_schemas"] == ["atlas.plan/1"]
    assert meta["registered_port_schemas"] == meta["port_schemas"] - 1


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_run_from_discovery_target(tmp_path):
    report_path = tmp_path / "discovery.json"
    inputs_path = tmp_path / "inputs.json"
    run_path = tmp_path / "run.json"
    # E1/E2/E8 接线后，lowrank/randnla/routestat 需要调用方声明的起点
    # （params / moe_load request），--from 声明它们为起点后链才能走通。
    discovery = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--from", "atlas.capability_request/1,"
                   "atlas.lowrank_bound_params/1,"
                   "atlas.randnla_bound_params/1,"
                   "atlas.moe_load_request/1,"
                   "atlas.weight_spectrum_request/1",
         "--depth", "3",
         "--limit", "50",
         "--out", str(report_path)],
        capture_output=True, text=True,
    )
    if discovery.returncode != 0:
        pytest.fail("capability discover failed:\n%s\n%s" % (
            discovery.stdout, discovery.stderr))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    target = next(
        item for item in report["targets"]
        if item["schema"] == "atlas.capability_explanation/1"
    )
    assert target["plan"]["complete"] is True
    names = [item["name"] for item in target["plan"]["inputs"]]
    inputs_path.write_text(
        json.dumps({name: {"id": "discovery-run-e2e"} for name in names}),
        encoding="utf-8",
    )
    run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--discovery", str(report_path),
         "--target", "atlas.capability_explanation/1",
         "--inputs", str(inputs_path),
         "--out", str(run_path)],
        capture_output=True, text=True,
    )
    if run.returncode != 0:
        pytest.fail("discovery-backed run failed:\n%s\n%s" % (
            run.stdout, run.stderr))
    result = json.loads(run_path.read_text(encoding="utf-8"))
    assert result["complete"] is True
    assert result["steps"]["n1"]["status"] == "ready"
    assert result["steps"]["n2"]["status"] == "ready"


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_run_multiple_targets_shares_cells(tmp_path):
    report_path = tmp_path / "discovery.json"
    inputs_path = tmp_path / "inputs.json"
    run_path = tmp_path / "run.json"
    # E1/E2/E8 接线后，lowrank/randnla/routestat 需要调用方声明的起点
    # （params / moe_load request），--from 声明它们为起点后链才能走通。
    discovery = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--from", "atlas.capability_request/1,"
                   "atlas.lowrank_bound_params/1,"
                   "atlas.randnla_bound_params/1,"
                   "atlas.moe_load_request/1,"
                   "atlas.weight_spectrum_request/1",
         "--depth", "3",
         "--limit", "50",
         "--out", str(report_path)],
        capture_output=True, text=True,
    )
    if discovery.returncode != 0:
        pytest.fail("capability discover failed:\n%s\n%s" % (
            discovery.stdout, discovery.stderr))
    inputs_path.write_text(
        json.dumps({"atlas.capability_request/1": {"id": "multi-target-e2e"}}),
        encoding="utf-8",
    )
    run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--discovery", str(report_path),
         "--target", "atlas.capability_contract/1,atlas.capability_explanation/1",
         "--inputs", str(inputs_path),
         "--out", str(run_path)],
        capture_output=True, text=True,
    )
    if run.returncode != 0:
        pytest.fail("multi-target run failed:\n%s\n%s" % (
            run.stdout, run.stderr))
    result = json.loads(run_path.read_text(encoding="utf-8"))
    assert result["complete"] is True
    assert result["roots"] == ["n1", "n2"]
    assert result["root_schemas"] == {
        "n1": "atlas.capability_contract/1",
        "n2": "atlas.capability_explanation/1",
    }
    assert result["evaluations"] == 2
    assert result["steps"]["n1"]["status"] == "ready"
    assert result["steps"]["n2"]["status"] == "ready"
    assert result["steps"]["n1"]["output"]["schema"] == "atlas.capability_contract/1"
    assert result["steps"]["n2"]["output"]["schema"] == "atlas.capability_explanation/1"


LEDGER_INPUTS = {
    "atlas.role_build_request/1": {
        "schema": "atlas.role_build_request/1",
        "artifacts": [{
            "schema": "atlas.role/1",
            "model": "hf:test/model",
            "corpus": "en_general",
            "cond_threshold": 100.0,
            "variables": [],
            "tasks": [],
            "data": [],
        }],
        "cond_threshold": 100.0,
        "replicas": ["seed:0"],
    },
    "atlas.query_candidates/1": {
        "schema": "atlas.query_candidates/1",
        "unit": "forward",
        "queries": [{
            "id": "q1",
            "kind": "measurement",
            "cost": {"unit": "forward", "n": 1.0},
            "shrink": 0.5,
        }],
    },
    "atlas.value.number/1": 1.0,
}


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_optional_ports_connect_real_ledger_chain(tmp_path):
    plan_path = tmp_path / "ledger-plan.json"
    run_path = tmp_path / "ledger-run.json"
    plan = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.role_build_request/1,atlas.query_candidates/1,atlas.value.number/1",
         "--to", "atlas.query_plan/1",
         "--out", str(plan_path)],
        capture_output=True, text=True,
    )
    if plan.returncode != 0:
        pytest.fail("ledger plan failed:\n%s\n%s" % (plan.stdout, plan.stderr))
    generated = json.loads(plan_path.read_text(encoding="utf-8"))
    assert generated["complete"] is True
    assert [node["operation"] for node in generated["nodes"]] == [
        "ledger.build_role", "ledger.build_report", "ledger.plan_queries"
    ]
    report_node = generated["nodes"][1]
    assert report_node["inputs"] == {"role": "cell:n1"}
    assert generated["nodes"][2]["inputs"]["report"] == "cell:n2"

    inputs_path = tmp_path / "ledger-inputs.json"
    inputs_path.write_text(json.dumps(LEDGER_INPUTS), encoding="utf-8")
    run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(plan_path),
         "--inputs", str(inputs_path),
         "--out", str(run_path)],
        capture_output=True, text=True,
    )
    if run.returncode != 0:
        pytest.fail("ledger run failed:\n%s\n%s" % (run.stdout, run.stderr))
    result = json.loads(run_path.read_text(encoding="utf-8"))
    assert result["complete"] is True
    assert result["evaluations"] == 3
    assert result["root_schemas"] == {"n3": "atlas.query_plan/1"}
    assert all(step["status"] == "ready" for step in result["steps"].values())

    discovery_path = tmp_path / "ledger-discovery.json"
    discovery = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--from", "atlas.role_build_request/1,atlas.query_candidates/1,atlas.value.number/1",
         "--depth", "4",
         "--limit", "200",
         "--out", str(discovery_path)],
        capture_output=True, text=True,
    )
    if discovery.returncode != 0:
        pytest.fail("ledger discovery failed:\n%s\n%s" % (
            discovery.stdout, discovery.stderr))
    report = json.loads(discovery_path.read_text(encoding="utf-8"))
    target = next(
        item for item in report["targets"]
        if item["schema"] == "atlas.query_plan/1"
    )
    assert target["depth"] == 3
    assert target["path"] == [
        "ledger.build_role", "ledger.build_report", "ledger.plan_queries"
    ]
    plan_node = next(
        node for node in target["plan"]["nodes"]
        if node["operation"] == "ledger.build_report"
    )
    assert plan_node["inputs"] == {"role": "cell:n1"}

    broken_path = tmp_path / "broken-ledger-plan.json"
    generated["nodes"][1]["inputs"] = {}
    broken_path.write_text(json.dumps(generated), encoding="utf-8")
    broken = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(broken_path),
         "--out", str(tmp_path / "broken-ledger-run.json")],
        capture_output=True, text=True,
    )
    assert broken.returncode != 0
    assert "跨端口约束" in broken.stderr

    explain = subprocess.run(
        [str(ATLAS), "capability", "explain",
         "operation:ledger.build_report", "--json"],
        capture_output=True, text=True,
    )
    if explain.returncode != 0:
        pytest.fail("capability explain failed:\n%s\n%s" % (
            explain.stdout, explain.stderr))
    declared = json.loads(explain.stdout)["declaration"]
    assert declared["id"] == "ledger.build_report"
    assert [port["name"] for port in declared["inputs"] if not port["required"]] == [
        "role", "extra", "cross_model"
    ]
    assert declared["constraints"] == [
        {"kind": "at_least_one", "ports": ["role", "extra"]}
    ]


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_run_rejects_missing_required_port(tmp_path):
    plan_path = tmp_path / "plan.json"
    broken_path = tmp_path / "broken-plan.json"
    run_path = tmp_path / "run.json"
    plan = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.value.json/1",
         "--to", "atlas.check_report/1",
         "--out", str(plan_path)],
        capture_output=True, text=True,
    )
    if plan.returncode != 0:
        pytest.fail("capability plan failed:\n%s\n%s" % (plan.stdout, plan.stderr))
    generated = json.loads(plan_path.read_text(encoding="utf-8"))
    generated["nodes"][0]["inputs"] = {}
    broken_path.write_text(json.dumps(generated), encoding="utf-8")
    run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(broken_path),
         "--out", str(run_path)],
        capture_output=True, text=True,
    )
    assert run.returncode != 0
    assert "缺 required 端口" in run.stderr
    assert not run_path.exists()

    mismatch_path = tmp_path / "schema-mismatch.json"
    generated = json.loads(plan_path.read_text(encoding="utf-8"))
    generated["inputs"][0]["schema"] = "atlas.value.number/1"
    mismatch_path.write_text(json.dumps(generated), encoding="utf-8")
    mismatch = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(mismatch_path),
         "--out", str(tmp_path / "mismatch-run.json")],
        capture_output=True, text=True,
    )
    assert mismatch.returncode != 0
    assert "期望" in mismatch.stderr


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_reports_constraint_diagnostics(tmp_path):
    plan_path = tmp_path / "blocked-plan.json"
    plan = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.value.bool/1",
         "--to", "atlas.self_report/1",
         "--out", str(plan_path)],
        capture_output=True, text=True,
    )
    assert plan.returncode != 0
    assert "at_least_one" in plan.stderr
    generated = json.loads(plan_path.read_text(encoding="utf-8"))
    assert generated["complete"] is False
    reasons = generated["meta"]["diagnostics"]["atlas.self_report/1"]
    assert any("at_least_one" in reason for reason in reasons)

    discovery_path = tmp_path / "blocked-discovery.json"
    discovery = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--from", "atlas.value.bool/1",
         "--depth", "2",
         "--limit", "20",
         "--out", str(discovery_path)],
        capture_output=True, text=True,
    )
    if discovery.returncode != 0:
        pytest.fail("diagnostic discovery failed:\n%s\n%s" % (
            discovery.stdout, discovery.stderr))
    report = json.loads(discovery_path.read_text(encoding="utf-8"))
    skipped = report["meta"]["constraint_skipped"]["ledger.build_report"]
    assert any("at_least_one" in reason for reason in skipped)


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_doctor_reports_ready(tmp_path):
    doctor_path = tmp_path / "doctor.json"
    doctor = subprocess.run(
        [str(ATLAS), "capability", "doctor", "--out", str(doctor_path)],
        capture_output=True, text=True,
    )
    if doctor.returncode != 0:
        pytest.fail("capability doctor failed:\n%s\n%s" % (
            doctor.stdout, doctor.stderr))
    report = json.loads(doctor_path.read_text(encoding="utf-8"))
    assert report["ok"] is True
    if os.environ.get("ATLAS_CODE_VERSION"):
        assert report["code_version"] == os.environ["ATLAS_CODE_VERSION"]
    checks = {item["name"]: item for item in report["checks"]}
    assert set(checks) == {
        "catalog", "availability", "registry", "ports", "plan", "shared_plan_run", "rules"
    }
    assert all(item["ok"] is True for item in checks.values())
    assert "atlas.plan/1" in checks["ports"]["detail"]
    assert "evaluations=1" in checks["shared_plan_run"]["detail"]


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_plan_prefers_alternative_real_producer(tmp_path):
    default_path = tmp_path / "default.json"
    default = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.error_budget_request/1",
         "--to", "atlas.error_budget/1",
         "--out", str(default_path)],
        capture_output=True, text=True,
    )
    if default.returncode != 0:
        pytest.fail("default plan failed:\n%s\n%s" % (
            default.stdout, default.stderr))
    generated = json.loads(default_path.read_text(encoding="utf-8"))
    assert [node["operation"] for node in generated["nodes"]] == [
        "uncertainty.declare"
    ]

    preferred_path = tmp_path / "preferred.json"
    preferred = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.error_budget_request/1",
         "--to", "atlas.error_budget/1",
         "--prefer", "uncertainty.propagate",
         "--out", str(preferred_path)],
        capture_output=True, text=True,
    )
    if preferred.returncode != 0:
        pytest.fail("preferred plan failed:\n%s\n%s" % (
            preferred.stdout, preferred.stderr))
    generated = json.loads(preferred_path.read_text(encoding="utf-8"))
    assert [node["operation"] for node in generated["nodes"]] == [
        "uncertainty.propagate"
    ]
    assert generated["meta"]["preferred_operations"] == ["uncertainty.propagate"]
    assert generated["meta"]["preference_used"] == ["uncertainty.propagate"]

    discovery_path = tmp_path / "preferred-discovery.json"
    discovery = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--from", "atlas.error_budget_request/1",
         "--depth", "2",
         "--limit", "20",
         "--prefer", "uncertainty.propagate",
         "--out", str(discovery_path)],
        capture_output=True, text=True,
    )
    if discovery.returncode != 0:
        pytest.fail("preferred discovery failed:\n%s\n%s" % (
            discovery.stdout, discovery.stderr))
    report = json.loads(discovery_path.read_text(encoding="utf-8"))
    target = next(
        item for item in report["targets"]
        if item["schema"] == "atlas.error_budget/1"
    )
    assert [node["operation"] for node in target["plan"]["nodes"]] == [
        "uncertainty.propagate"
    ]
    assert report["meta"]["preference_used"] == ["uncertainty.propagate"]

    unknown = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.error_budget_request/1",
         "--to", "atlas.error_budget/1",
         "--prefer", "no.such.operation",
         "--out", str(tmp_path / "unknown.json")],
        capture_output=True, text=True,
    )
    assert unknown.returncode != 0
    assert "不在 Catalog" in unknown.stderr


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_run_all_discovery_targets(tmp_path):
    report_path = tmp_path / "discovery.json"
    inputs_path = tmp_path / "inputs.json"
    run_path = tmp_path / "run.json"
    # E1/E2/E8 接线后，lowrank/randnla/routestat 需要调用方声明的起点
    # （params / moe_load request），--from 声明它们为起点后链才能走通。
    discovery = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--from", "atlas.capability_request/1,"
                   "atlas.lowrank_bound_params/1,"
                   "atlas.randnla_bound_params/1,"
                   "atlas.moe_load_request/1,"
                   "atlas.weight_spectrum_request/1",
         "--depth", "3",
         "--limit", "50",
         "--out", str(report_path)],
        capture_output=True, text=True,
    )
    if discovery.returncode != 0:
        pytest.fail("capability discover failed:\n%s\n%s" % (
            discovery.stdout, discovery.stderr))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    targets = {
        item["schema"] for item in report["targets"] if item.get("plan")
    }
    # E1/E2/E8 接线后（2026-11-14），--from 声明了 params/moe_load 起点，
    # weight_spectrum/lowrank/randnla/routestat 全部可达——可达面扩大是接线
    # 成功的证据，不是回归。
    assert targets == {
        "atlas.capability_contract/1",
        "atlas.capability_explanation/1",
        "atlas.capability_route/1",
        # web.panels 没有输入：注册 atlas.web_panels/1 之后它就是可达目标。
        "atlas.web_panels/1",
        "atlas.weight_spectrum/1",
        "atlas.lowrank_bound/1",
        "atlas.randnla_bound/1",
        "atlas.routestat_report/1",
        "atlas.moe_load/1",
    }
    # 新可达目标的输入声明：谱矩阵 / 范数轴与预算 / MoE 负载（E1/E2/E8 接线后，
    # discovery 可达面扩大，run --all 需要**全部**目标的输入声明）。
    inputs_path.write_text(json.dumps({
        "atlas.capability_request/1": {"id": "all-targets-e2e"},
        "atlas.weight_spectrum_request/1": {
            "matrix": [3.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0],
            "rows": 3, "cols": 3,
            "relative_tolerance": 1e-10, "entropy_floor": 1e-12, "top_k": 3,
        },
        "atlas.lowrank_bound_params/1": {"norm": "frobenius", "rank_budget": 2},
        "atlas.randnla_bound_params/1": {"k": 1, "oversampling": 3},
        "atlas.moe_load_request/1": {
            "loads": [0.4, 0.3, 0.2, 0.1], "n_experts": 4, "n_tokens": 8, "top_k": 2,
        },
    }), encoding="utf-8")
    run = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--discovery", str(report_path),
         "--all",
         "--inputs", str(inputs_path),
         "--out", str(run_path)],
        capture_output=True, text=True,
    )
    if run.returncode != 0:
        pytest.fail("all-target run failed:\n%s\n%s" % (
            run.stdout, run.stderr))
    result = json.loads(run_path.read_text(encoding="utf-8"))
    assert result["complete"] is True
    # web.panels 没有输入：注册 atlas.web_panels/1 之后可达目标从 8 个变成 9 个。
    assert len(result["roots"]) == 9
    assert set(result["root_schemas"].values()) == targets
    assert result["evaluations"] == 9
    assert all(step["status"] == "ready" for step in result["steps"].values())

    conflict = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--discovery", str(report_path),
         "--all",
         "--target", "atlas.capability_contract/1",
         "--inputs", str(inputs_path),
         "--out", str(tmp_path / "conflict.json")],
        capture_output=True, text=True,
    )
    assert conflict.returncode != 0
    assert "只能选一个" in conflict.stderr

    compact_path = tmp_path / "compact.json"
    compact = subprocess.run(
        [str(ATLAS), "capability", "discover",
         "--from", "atlas.capability_request/1",
         "--depth", "3",
         "--limit", "50",
         "--no-plans",
         "--out", str(compact_path)],
        capture_output=True, text=True,
    )
    if compact.returncode != 0:
        pytest.fail("compact discovery failed:\n%s\n%s" % (
            compact.stdout, compact.stderr))
    no_plans = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--discovery", str(compact_path),
         "--all",
         "--inputs", str(inputs_path),
         "--out", str(tmp_path / "no-plans.json")],
        capture_output=True, text=True,
    )
    assert no_plans.returncode != 0
    assert "没有带 plan" in no_plans.stderr


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_identity_does_not_link_k91_reading(tmp_path):
    plan_path = tmp_path / "query-plan.json"
    plan = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.query_request/1",
         "--to", "atlas.query_result/1",
         "--out", str(plan_path)],
        capture_output=True, text=True,
    )
    assert plan.returncode != 0
    generated = json.loads(plan_path.read_text(encoding="utf-8"))
    assert generated["complete"] is False
    assert "atlas.query/1" in generated["missing"]

    explain = subprocess.run(
        [str(ATLAS), "capability", "explain",
         "operation:learning.communication_query_lower_bounds", "--json"],
        capture_output=True, text=True,
    )
    if explain.returncode != 0:
        pytest.fail("capability explain failed:\n%s\n%s" % (
            explain.stdout, explain.stderr))
    declaration = json.loads(explain.stdout)["declaration"]
    assert declaration["output"]["schema"] == "atlas.query_complexity/1"

@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_run_cache_bound_keeps_recent_entries(tmp_path):
    plan_path = tmp_path / "plan.json"
    inputs_path = tmp_path / "inputs.json"
    cache_path = tmp_path / "cache.json"
    run_path = tmp_path / "run.json"
    plan = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.capability_request/1",
         "--to", "atlas.capability_explanation/1",
         "--out", str(plan_path)],
        capture_output=True, text=True,
    )
    if plan.returncode != 0:
        pytest.fail("capability plan failed:\n%s\n%s" % (plan.stdout, plan.stderr))
    inputs_path.write_text(
        json.dumps({"atlas.capability_request/1": {"id": "cache-e2e"}}),
        encoding="utf-8",
    )
    command = [
        str(ATLAS), "capability", "run",
        "--plan", str(plan_path),
        "--inputs", str(inputs_path),
        "--cache", str(cache_path),
        "--cache-max-entries", "1",
        "--out", str(run_path),
    ]
    first = subprocess.run(command, capture_output=True, text=True)
    if first.returncode != 0:
        pytest.fail("first cache run failed:\n%s\n%s" % (first.stdout, first.stderr))
    first_result = json.loads(run_path.read_text(encoding="utf-8"))
    assert first_result["evaluations"] == 2
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(cache["entries"]) == 1

    second = subprocess.run(command, capture_output=True, text=True)
    if second.returncode != 0:
        pytest.fail("second cache run failed:\n%s\n%s" % (
            second.stdout, second.stderr))
    second_result = json.loads(run_path.read_text(encoding="utf-8"))
    assert second_result["evaluations"] == 1
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(cache["entries"]) == 1

    zero = subprocess.run(
        [str(ATLAS), "capability", "run",
         "--plan", str(plan_path),
         "--inputs", str(inputs_path),
         "--cache", str(cache_path),
         "--cache-max-entries", "0",
         "--out", str(tmp_path / "zero.json")],
        capture_output=True, text=True,
    )
    assert zero.returncode != 0
    assert "≥ 1" in zero.stderr


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_capability_plan_keeps_missing_instead_of_inventing(tmp_path):
    plan_path = tmp_path / "missing.json"
    plan = subprocess.run(
        [str(ATLAS), "capability", "plan",
         "--from", "atlas.value.json/1",
         "--to", "atlas.no_such_contract/1",
         "--out", str(plan_path)],
        capture_output=True, text=True,
    )
    assert plan.returncode != 0
    generated = json.loads(plan_path.read_text(encoding="utf-8"))
    assert generated["complete"] is False
    assert generated["missing"]
