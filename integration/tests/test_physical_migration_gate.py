import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physical_migration_gate import (
    ROOT,
    check_backend_paths,
    check_python_identity,
    check_python_structure,
    check_rust_public_paths,
)


def test_physical_migration_structure_and_python_identity():
    assert check_python_structure()["ok"]
    assert check_python_identity()["ok"]


def test_rust_public_paths_and_backend_manifest_paths():
    assert check_rust_public_paths()["ok"]
    report = check_backend_paths()
    assert report["ok"], report["errors"]
    assert report["details"]["manifests"]


def test_gate_does_not_use_acceptance_ledger_as_input():
    source = (ROOT / "integration" / "physical_migration_gate.py").read_text(encoding="utf-8")
    assert "acceptance_debt" not in source
    assert "acceptance_debt_baseline" not in source


def test_migration_semantics_preserved():
    """门禁不得放水：退役对（预期失败语义）与活 identity 对都必须在表里。

    bcb03af 删掉两个转发 facade 后，门禁从「要求 facade 存在」改为「旧路径必须
    保持不存在 + 真身符号在场」；本测试钉住这次收口没有把迁移语义删掉了事。
    """
    from physical_migration_gate import PYTHON_IDENTITY_PAIRS, PYTHON_RETIRED_PAIRS

    retired_legacy = {legacy for legacy, _new, _names in PYTHON_RETIRED_PAIRS}
    assert retired_legacy == {
        "atlas_runtime.component_protocol",
        "atlas_runtime.component_index",
    }
    live_legacy = {legacy for legacy, _new, _names in PYTHON_IDENTITY_PAIRS}
    assert "atlas_runtime.contract" in live_legacy


def test_backend_manifest_paths_are_repo_relative_and_existing():
    for path in sorted((ROOT / "backends").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        command = data.get("transport", {}).get("command", [])
        for item in command[1:]:
            assert (ROOT / item).is_file(), (path, item)
