"""id 与 lean_declaration 的映射判据：可派生、函数性、单射。

覆盖 W163 的 S1/S2：含冒号的 Python 身份不得被要求等于 Lean 声明名；
catalog 登记同 id 的枚举条目不是重复来源；两条 id 不得共享一个声明名。
"""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from atlas_runtime.formal import claim_identity, universe  # noqa: E402

CATALOG = json.loads(
    (ROOT / "atlas_runtime/formal/claims_catalog.json").read_text(encoding="utf-8"))


def _document(extra):
    document = copy.deepcopy(CATALOG)
    document["claims"] = list(CATALOG["claims"]) + extra
    return document


def _claim(identifier, lean):
    claim = dict(CATALOG["claims"][0])
    claim.update({"id": identifier, "lean_declaration": lean, "source": "catalog"})
    return claim


def _pending_formula():
    """抽掉一条已登记公式主张，让它的行回到 pending：用例不依赖登记是否完整。

    返回派生、pending 条目与抽掉该主张后的文档：用例在这份文档上加回登记，
    不能从原 catalog 加（会重复同一个 id）。
    """
    claim = next((row for row in CATALOG["claims"]
                  if str(row.get("id") or "").startswith("formula:")), None)
    if claim is None:
        pytest.skip("catalog 没有已登记的公式主张：该用例的前提不成立")
    document = copy.deepcopy(CATALOG)
    document["claims"] = [row for row in CATALOG["claims"]
                          if row.get("id") != claim["id"]]
    derived = universe.derive(ROOT, document)
    pending = [item for item in derived["pending"] if item["id"] == claim["id"]]
    assert pending, "抽掉登记后公式行必须回到 pending"
    return derived, pending[0], document


def test_real_universe_mapping_is_total_and_injective():
    derived = universe.derive(ROOT, CATALOG)
    assert claim_identity.binding_problems(CATALOG, derived) == []
    names = claim_identity.derived_names(derived)
    mapped = [name for targets in names.values() for name in targets]
    assert len(mapped) == len(set(mapped))
    assert all(":" not in name for name in mapped)


def test_registering_a_formula_row_is_not_a_duplicate_id():
    derived, item, pending_document = _pending_formula()
    document = copy.deepcopy(pending_document)
    document["claims"] = list(pending_document["claims"]) + [
        _claim(item["id"], item["declaration_prefixes"][0])]
    after = universe.derive(ROOT, document)
    assert after["problems"] == []
    assert len(after["pending"]) == len(derived["pending"]) - 1
    assert claim_identity.binding_problems(document, after) == []


def test_declaration_must_equal_the_source_derived_name():
    _derived, item, pending_document = _pending_formula()
    document = copy.deepcopy(pending_document)
    document["claims"] = list(pending_document["claims"]) + [
        _claim(item["id"], "Atlas.Unrelated.not_the_formula")]
    after = universe.derive(ROOT, document)
    details = [row["detail"] for row in claim_identity.binding_problems(document, after)]
    assert any(("与来源派生的规范名" in detail or "不在来源派生的候选里" in detail)
               for detail in details), details


def test_colon_identity_is_not_a_lean_identifier():
    assert not claim_identity.lean_identifier("formula:add")
    assert not claim_identity.lean_identifier("curated:docs/model.md:12")
    assert claim_identity.lean_identifier("Atlas.Formula.Obligation.add")


def test_two_identities_may_not_share_one_declaration():
    _derived, item, pending_document = _pending_formula()
    name = item["declaration_prefixes"][0]
    document = copy.deepcopy(pending_document)
    document["claims"] = list(pending_document["claims"]) + [_claim(name, name)]
    after = universe.derive(ROOT, document)
    details = [row["detail"] for row in claim_identity.binding_problems(document, after)]
    assert any("单射" in detail for detail in details), details


def test_unbound_pending_rows_stay_a_coverage_fact():
    derived = universe.derive(ROOT, CATALOG)
    assert derived["unbound"]
    assert claim_identity.binding_problems(CATALOG, derived) == []


def _certificate_row():
    """任一已登记公式行：声明索引解析的输入都来自真实目录。"""
    claim = next((row for row in CATALOG["claims"]
                  if str(row.get("id") or "").startswith("formula:")), None)
    if claim is None:
        pytest.skip("catalog 没有已登记的公式主张")
    return claim


def test_declared_index_resolves_the_highest_priority_pillar():
    claim = _certificate_row()
    lean = str(claim.get("lean_declaration") or "")
    stem = lean.rsplit(".", 1)[0]
    candidates = [stem + ".typeCert", stem + ".typeCertT",
                  stem + ".devalCert0", stem + ".devalCertT0"]
    derived = {"sources": {"s": {"kind": "formula_rows"}},
               "kernel": [{"id": claim["id"], "source": "s",
                           "declaration_prefixes": candidates}]}
    document = {"claims": [dict(claim)]}
    # 声明索引只放出该行的全部候选：解析必须命中登记的恰好那一支。
    declared = {name: [{}] for name in candidates if name == lean}
    assert claim_identity.binding_problems(document, derived, declared) == []


def test_lower_priority_pillar_is_rejected_when_type_cert_exists():
    claim = _certificate_row()
    lean = str(claim.get("lean_declaration") or "")
    stem = lean.rsplit(".", 1)[0]
    candidates = [stem + ".typeCert", stem + ".typeCertT",
                  stem + ".devalCert0", stem + ".devalCertT0"]
    derived = {"sources": {"s": {"kind": "formula_rows"}},
               "kernel": [{"id": claim["id"], "source": "s",
                           "declaration_prefixes": candidates}]}
    lower = stem + ".devalCert0" if lean.endswith("typeCert") else stem + ".devalCertT0"
    document = {"claims": [dict(claim, lean_declaration=lower)]}
    declared = {name: [{}] for name in candidates}
    details = [row["detail"] for row in claim_identity.binding_problems(document, derived, declared)]
    if lean.endswith("typeCert"):
        assert any("与来源派生的规范名" in detail for detail in details), details
    else:
        # 该行本身登记的就是最高存在的支柱：降低一支必须被拒绝。
        assert any("与来源派生的规范名" in detail for detail in details), details
