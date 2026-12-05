"""doctor 报告与验收债务台账的契约测试。

本批次的文件授权只允许新建这一份测试文件，所以两组契约测试都放在这里：

* 台账组：``discipline/acceptance_debt_active.json`` 的字段齐全性、证据可复核性、
  未闭合条目不得写成 resolved，以及本次复核要求覆盖到的缺口条目。未闭合条目在
  ``resolution`` 里写明缺失的边与补上后到达的位置，``note`` 里写明本轮实测到的缺失
  能力与指向它的具体引用。
* doctor 组：报告结构、缺口现场枚举非空、设备与适配器声明来自适配器自身而不是名字推断。

（被测的新符号在各个测试**内部**导入：这样「符号还不存在」表现为一条条失败，
而不是整份文件收集不起来。）
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "discipline" / "acceptance_debt_active.json"
BASELINE = ROOT / "acceptance_debt_baseline.json"

#: 本次复核（baseline-2026-12-03）重开的条目。
REOPENED = "G1.gguf_worker_loader"

#: 本次复核新增的缺口条目：每一条对应一个实测缺口。
NEW_ENTRIES = (
    "G1.gguf_fixture_container_validity",
    "G1.raw_weights_head_dimension_evidence",
    "G1.adapter_capability_declaration",
    "G1.gguf_quant_type_coverage",
    "G1.gguf_logits_execution",
    "G1.gguf_architecture_family_mapping",
    "G2.gap_enumeration_live",
    "G4.worker_receipt_status_slot",
    "G1.goal_retrieval_similarity",
    "G1.coverage_catalog_worker_visibility",
    "G4.known_failing_integration_tests",
)

#: 本次复核补记的已闭合条目。
CLOSED_ENTRIES = ("G1.worker_contract_goals", "G1.device_negotiation")

#: 未闭合条目的 resolution 必须写成「缺什么能力 / 补上能走到哪」的两段式。
EDGE_PREFIX = "missing edge:"


def _gap_statuses() -> tuple:
    """The ledger's own unresolved status vocabulary, used by notes to name a gap."""
    from atlas_runtime.py_discipline import declared

    return tuple(declared("acceptance_gate.UNRESOLVED"))


#: The Chinese words a note uses for the same statuses.
GAP_WORDS = ("缺口", "缺失", "拒绝", "未比对")

#: A note names the capability through a concrete reference: a count, a repository
#: artifact, or a code symbol. A bare status word points at no capability.
CONCRETE_REFERENCE = re.compile(
    r"[0-9]|\.py|\.json|\.gguf|::|[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+")


def _names_the_unmet_capability(note: str) -> bool:
    """The note records the gap and then points at the capability it concerns."""
    rest = note
    named = False
    for token in _gap_statuses():
        if re.search(r"\b%s\b" % re.escape(token), rest):
            named = True
            rest = re.sub(r"\b%s\b" % re.escape(token), " ", rest)
    for word in GAP_WORDS:
        if word in rest:
            named = True
            rest = rest.replace(word, " ")
    return bool(named and CONCRETE_REFERENCE.search(rest))


def _ledger() -> dict:
    return json.loads(LEDGER.read_text(encoding="utf-8"))


def _entries() -> dict:
    return {entry["debt_id"]: entry for entry in _ledger()["entries"]}


def _evidence_paths(entry: dict) -> list:
    out = []
    for raw in entry["evidence"].split(";"):
        candidate = raw.strip().split("::", 1)[0]
        candidate = re.sub(r":\d+(?:-\d+)?$", "", candidate)
        if candidate:
            out.append(candidate)
    return out


@pytest.fixture(scope="module")
def report() -> dict:
    from atlas_runtime import doctor

    return doctor.diagnose()


# ------------------------------------------------------------------ 台账组
def test_the_ledger_keeps_its_schema_and_stays_active():
    from atlas_runtime.py_discipline import tool_schema_id

    doc = _ledger()
    assert doc["schema"] == tool_schema_id("acceptance_debt")
    assert doc["lifecycle"] == "active"
    assert doc["version"] == 1


def test_every_entry_carries_the_required_fields():
    for entry in _ledger()["entries"]:
        debt_id = entry.get("debt_id")
        for field in ("debt_id", "gate", "status", "claim", "evidence",
                      "resolution", "owner", "introduced_by", "note"):
            assert isinstance(entry.get(field), str) and entry[field].strip(), (debt_id, field)
        assert "parent_debt" in entry, debt_id


def test_every_status_is_legal():
    from atlas_runtime.py_discipline import declared

    allowed = set(declared("acceptance_gate.UNRESOLVED")) | {"resolved"}
    for entry in _ledger()["entries"]:
        assert entry["status"] in allowed, (entry["debt_id"], entry["status"])


def test_every_evidence_reference_points_at_a_file_in_the_repository():
    for entry in _ledger()["entries"]:
        for candidate in _evidence_paths(entry):
            assert (ROOT / candidate).is_file(), (entry["debt_id"], candidate)


def test_resolved_entries_keep_file_backed_resolvers():
    for entry in _ledger()["entries"]:
        if entry["status"] != "resolved":
            continue
        resolvers = [raw.strip().split("::", 1)[0]
                     for raw in entry.get("resolved_by", "").split(";") if raw.strip()]
        assert resolvers, entry["debt_id"]
        for candidate in resolvers:
            assert (ROOT / re.sub(r":\d+(?:-\d+)?$", "", candidate)).is_file(), (entry["debt_id"], candidate)
        assert set(resolvers) & set(_evidence_paths(entry)), entry["debt_id"]


def test_an_open_entry_states_the_missing_edge_and_where_it_reaches():
    for entry in _ledger()["entries"]:
        if entry["status"] == "resolved":
            continue
        resolution = entry["resolution"]
        assert resolution.startswith(EDGE_PREFIX), entry["debt_id"]
        assert "reaches" in resolution, entry["debt_id"]
        assert _names_the_unmet_capability(entry["note"]), (entry["debt_id"], entry["note"])


def test_the_reopened_gguf_loader_names_the_three_real_reasons():
    from atlas_runtime.py_discipline import declared

    entry = _entries()[REOPENED]
    assert entry["status"] in set(declared("acceptance_gate.UNRESOLVED")), entry["status"]
    note = entry["note"]
    assert "夹具" in note, note
    assert "logits" in note, note
    # Independent verification is agreement with two reference implementations,
    # named one by one, plus the child entry that decides the parent.
    assert "libggml" in note, note
    assert "transformers" in note, note
    assert "一致" in note, note
    assert "G1.gguf_architecture_family_mapping" in note, note


def test_this_review_added_one_entry_per_measured_gap():
    entries = _entries()
    for debt_id in NEW_ENTRIES:
        assert debt_id in entries, debt_id
        assert entries[debt_id]["introduced_by"] == "baseline-2026-12-03", debt_id


def test_the_two_closed_items_are_recorded_as_resolved():
    entries = _entries()
    for debt_id in CLOSED_ENTRIES:
        assert entries[debt_id]["status"] == "resolved", debt_id
        assert entries[debt_id]["introduced_by"] == "baseline-2026-12-03", debt_id


def test_no_baseline_debt_id_disappeared_and_no_claim_was_rewritten():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    entries = _entries()
    for entry in baseline["entries"]:
        assert entry["debt_id"] in entries, entry["debt_id"]
        assert entries[entry["debt_id"]]["claim"] == entry["claim"], entry["debt_id"]


# ----------------------------------------------------------------- doctor 组
def test_the_report_has_every_section_and_is_json_serializable(report):
    for section in ("worker_python", "adapters", "models", "devices", "gaps",
                    "toolchain", "ledger"):
        assert section in report, section
    json.dumps(report, ensure_ascii=False)


def test_the_gap_inventory_is_enumerated_from_the_tree_and_grouped(report):
    gaps = report["gaps"]
    assert gaps["totals"]["needs_backend"] > 0
    assert gaps["dimensions"], "缺口必须按维度归并，而不是逐条平铺"
    assert len(gaps["dimensions"]) < len(gaps["sites"]), "维度数必须少于触发点数"


def test_the_adapter_devices_come_from_the_adapter_itself():
    from atlas_runtime import doctor
    from atlas_runtime.adapters import registry
    from atlas_runtime.adapters.base import ModelAdapter

    class CudaNamedAdapter(ModelAdapter):
        name = "cuda-lab"
        kinds = ("cuda-lab:",)
        summary = "测试用：名字像 GPU，声明只支持 CPU"
        supported_devices = ("cpu",)

        def load(self, spec, device="cpu", **kw):
            raise AssertionError("doctor 不应装载模型")

    class SilentAdapter(ModelAdapter):
        name = "silent-lab"
        kinds = ("silent-lab:",)
        summary = "测试用：未声明设备能力"

        def load(self, spec, device="cpu", **kw):
            raise AssertionError("doctor 不应装载模型")

    registry.reset()
    registry.register(CudaNamedAdapter())
    registry.register(SilentAdapter())
    try:
        rows = {row["adapter"]: row for row in doctor.adapter_report()["adapters"]}
    finally:
        registry.reset()
    assert rows["cuda-lab"]["declared_devices"] == ["cpu"]
    assert "cuda" not in rows["cuda-lab"]["declared_devices"]
    assert rows["silent-lab"]["declared_devices"] is None
    assert rows["cuda-lab"]["kinds"] == ["cuda-lab:"]
    assert rows["cuda-lab"]["claims_artifact"] is False


def test_the_worker_interpreter_comes_from_the_environment_first(monkeypatch, tmp_path):
    from atlas_runtime import doctor

    fake = tmp_path / "python"
    fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    monkeypatch.setenv("ATLAS_PYTHON", str(fake))
    resolution = doctor.resolve_worker_python()
    assert resolution["selected"]["source"] == "environment"
    assert resolution["selected"]["command"] == str(fake)
    assert resolution["selected"]["reason"]


def test_the_workspace_interpreter_is_preferred_over_the_path_fallback(tmp_path):
    from atlas_runtime import doctor

    folder = "Scripts" if os.name == "nt" else "bin"
    name = "python.exe" if os.name == "nt" else "python"
    home = tmp_path / ".venv" / folder
    home.mkdir(parents=True)
    interpreter = home / name
    interpreter.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    resolution = doctor.resolve_worker_python(root=tmp_path, environ={})
    assert resolution["selected"]["source"] == "workspace"
    assert resolution["selected"]["command"] == str(interpreter)


def test_the_path_fallback_is_reported_when_nothing_is_declared(tmp_path):
    from atlas_runtime import doctor

    resolution = doctor.resolve_worker_python(root=tmp_path, environ={})
    assert resolution["selected"]["source"] == "path"
    assert resolution["selected"]["reason"]
    assert isinstance(resolution["selected"]["exists"], bool)


def test_the_model_inventory_only_scans_the_root_the_caller_gives(tmp_path, monkeypatch):
    from atlas_runtime import doctor

    monkeypatch.delenv("ATLAS_MODELS_DIR", raising=False)
    empty = doctor.model_inventory(roots=[])
    assert empty["status"] == "no_models_root_declared"
    assert empty["reason"]

    root = tmp_path / "models"
    root.mkdir()
    (root / "tiny.gguf").write_bytes(b"GGUF" + b"\x00" * 32)
    scanned = doctor.model_inventory(roots=[root])
    assert scanned["status"] == "scanned"
    assert scanned["roots"] == [str(root)]
    entry = scanned["artifacts"][0]
    assert entry["container"] == "gguf"
    assert isinstance(entry["can_enter_execution_path"], bool)
    assert entry["reason"]


def test_the_gap_cross_reference_links_a_dimension_to_a_ledger_entry(report):
    links = report["gaps"]["cross_reference"]
    assert links, "缺口维度必须与台账 debt_id 交叉引用"
    pairs = {(link["dimension"], ref["debt_id"])
             for link in links for ref in link["debt_ids"]}
    assert ("adapter:gguf", REOPENED) in pairs


def test_the_report_lists_the_open_ledger_entries(report):
    ledger = report["ledger"]
    assert ledger["available"] is True
    assert ledger["unresolved"], "未闭合的验收债务必须在报告里可见"
    assert REOPENED in ledger["unresolved"]



def test_a_note_without_the_missing_edge_is_rejected():
    note = _entries()[REOPENED]["note"]
    assert _names_the_unmet_capability(note) is True, note
    rejected = (
        "",
        "   ",
        "needs_backend",
        "missing",
        "缺口",
        "本轮全部通过，5 个夹具装载成功，0 失败",
        "GGUF model can enter the execution path and expose its declared readable surface",
    )
    for sample in rejected:
        assert _names_the_unmet_capability(sample) is False, sample
