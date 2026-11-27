import importlib


def _module_gone(name: str) -> bool:
    """旧路径必须**不存在**（退役 facade 不得复活；同 test_cli_entry_stdlib 纪律）。"""
    try:
        importlib.import_module(name)
    except ModuleNotFoundError:
        return True
    return False


def test_retired_facade_paths_are_gone():
    """两个转发 facade 已消影于 index/ 与 channels/：旧 import 路径不得复活。

    facade 消亡记录（W1 结构波出口「facade 数 = 0」）：
      * ``atlas_runtime.component_protocol`` → ``atlas_runtime.channels.protocol``
      * ``atlas_runtime.component_index`` → ``atlas_runtime.index.component_index``
    真身仍是唯一实现；本测试只钉「旧路径不回来」。
    """
    assert _module_gone("atlas_runtime.component_protocol")
    assert _module_gone("atlas_runtime.component_index")


def test_split_packages_export_same_objects():
    """split 后的真身之间仍是同一批对象（channels/evidence/contract 不漂移）。"""
    protocol = importlib.import_module("atlas_runtime.channels.protocol")
    evidence = importlib.import_module("atlas_runtime.evidence")

    assert evidence.EvidenceReceipt is protocol.EvidenceReceipt
    # id 不写死在测试里：与生成表同一个来源（PY-7 的示范，不是豁免）。
    from atlas_runtime.contract.generated import SCHEMA_IDS

    assert protocol.SCHEMA_EVIDENCE_RECEIPT == SCHEMA_IDS["evidence_receipt"]


def test_split_index_and_contract_keep_imports():
    split_index = importlib.import_module("atlas_runtime.index.component_index")
    legacy_contract = importlib.import_module("atlas_runtime.contract")
    core_contract = importlib.import_module("atlas_runtime.contract.core")
    from atlas_runtime.contract.generated import SCHEMA_IDS

    # 契约 id 从生成表取（测试也不硬编码 schema 字面量：单来源链的示范）
    assert split_index.SCHEMA == SCHEMA_IDS["component_index"]
    assert callable(split_index.validate_index)
    assert legacy_contract.Bundle is core_contract.Bundle
    assert legacy_contract.Snapshot is core_contract.Snapshot
