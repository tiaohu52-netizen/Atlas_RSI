"""The fictional-model registry must be complete, self-consistent, and the only
self-description of the system.

Two properties are load-bearing here:
  * completeness -- a module that exists but is registered nowhere is an orphan, and an
    orphan is a failure. This is the mechanized form of "no silent capability loss";
  * single source -- the catalogue the system answers with is read from the same data
    table the validator checks, so there is no second hand-written list to drift.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from atlas_runtime.specimens import registry


def test_registry_self_check_is_green():
    report = registry.self_check()
    assert report["status"] == "ok", report["violations"]
    assert report["violations"] == []
    assert report["counts"]["orphan_modules"] == 0


def test_every_implementation_module_is_registered():
    claimed = set()
    for row in registry.entries():
        claimed.update(row["modules"])
    assert claimed == registry.implementation_modules()


def test_an_unregistered_module_is_reported_as_an_orphan(monkeypatch):
    original = registry.implementation_modules
    monkeypatch.setattr(
        registry, "implementation_modules",
        lambda: original() | {"atlas_runtime.specimens.a_module_that_does_not_exist"})
    problems = registry.violations()
    assert any("orphan module" in item for item in problems), problems


def test_all_three_roles_and_all_five_precisions_are_present():
    roles = {row["role"] for row in registry.entries()}
    assert roles == {"F1", "F2", "F3"}
    precisions = {row["precision"] for row in registry.entries()}
    assert precisions == {"P0", "P1", "P2", "P3", "P4"}


def test_every_entry_declares_what_it_may_and_may_not_support():
    for row in registry.entries():
        assert row["admissible_evidence"], row["id"]
        assert row["forbidden_uses"], row["id"]
        assert row["self_check"]["method"], row["id"]
        assert row["self_check"]["test"], row["id"]


def test_f3_entries_lock_their_truth_and_say_how_it_travels():
    f3 = [row for row in registry.entries() if row["role"] == "F3"]
    assert f3, "the registry must describe the calibration standards"
    for row in f3:
        assert row["truth_source"], row["id"]
        assert row["truth_source"]["locked_at"], row["id"]
        assert row["truth_source"]["distribution"], row["id"]


def test_placebo_axes_follow_the_v1_v2_v3_vocabulary():
    for row in registry.entries():
        kinds = {axis["kind"] for axis in row["placebo_axes"]}
        for axis in row["placebo_axes"]:
            if axis["kind"] in ("structural_zero", "weight_zero"):
                assert "tolerance" not in axis, (row["id"], axis)
            else:
                assert axis["kind"] == "resolution_bounded", (row["id"], axis)
                assert float(axis["tolerance"]) > 0.0, (row["id"], axis)
        assert kinds == {kind for kind, owner in registry.KIND_STRATUM.items()
                         if owner in row["dummy_strata"]}, row["id"]


def test_entry_symbols_resolve_in_their_modules():
    for row in registry.entries():
        ok, reason = registry._entry_symbol_exists(row["entry"]["module"],
                                                    row["entry"]["symbol"])
        assert ok, (row["id"], reason)


def test_single_entry_point_reads_the_same_data_table():
    payload = registry.describe()
    assert payload["count"] == len(registry.entries())
    assert {row["id"] for row in payload["entries"]} == {row["id"] for row in registry.entries()}
    for row in payload["entries"]:
        source = registry.entry(row["id"])
        assert row["admissible_evidence"] == list(source["admissible_evidence"])
        assert row["forbidden_uses"] == list(source["forbidden_uses"])
        assert row["entry"] == dict(source["entry"])


def test_single_entry_point_filters_by_role_precision_and_stratum():
    f3 = registry.describe(role="F3")
    assert f3["count"] >= 1
    assert all(row["role"] == "F3" for row in f3["entries"])
    p0 = registry.describe(precision="P0")
    assert all(row["precision"] == "P0" for row in p0["entries"])
    v2 = registry.describe(stratum="V2")
    assert v2["count"] >= 1
    assert all("V2" in row["dummy_strata"] for row in v2["entries"])


def test_the_calibration_standard_is_registered_as_f3_with_both_virtual_layers():
    standard = registry.entry("f3.calibration_standard")
    assert standard is not None
    assert standard["role"] == "F3"
    assert set(standard["dummy_strata"]) == {"V1", "V2"}
    kinds = {axis["kind"] for axis in standard["placebo_axes"]}
    assert kinds == {"structural_zero", "weight_zero"}
