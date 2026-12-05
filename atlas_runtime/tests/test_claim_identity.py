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
    derived = universe.derive(ROOT, CATALOG)
    pending = [item for item in derived["pending"]
               if item["source"] == "formula_library" and item["declaration_prefixes"]]
    if not pending:
        pytest.skip("公式行已全部登记：该用例的前提不再成立")
    return derived, pending[0]


def test_real_universe_mapping_is_total_and_injective():
    derived = universe.derive(ROOT, CATALOG)
    assert claim_identity.binding_problems(CATALOG, derived) == []
    names = claim_identity.derived_names(derived)
    mapped = [name for targets in names.values() for name in targets]
    assert len(mapped) == len(set(mapped))
    assert all(":" not in name for name in mapped)


def test_registering_a_formula_row_is_not_a_duplicate_id():
    derived, item = _pending_formula()
    document = _document([_claim(item["id"], item["declaration_prefixes"][0])])
    after = universe.derive(ROOT, document)
    assert after["problems"] == []
    assert len(after["pending"]) == len(derived["pending"]) - 1
    assert claim_identity.binding_problems(document, after) == []


def test_declaration_must_equal_the_source_derived_name():
    _derived, item = _pending_formula()
    document = _document([_claim(item["id"], "Atlas.Unrelated.not_the_formula")])
    after = universe.derive(ROOT, document)
    details = [row["detail"] for row in claim_identity.binding_problems(document, after)]
    assert any("与来源派生的规范名" in detail for detail in details), details


def test_colon_identity_is_not_a_lean_identifier():
    assert not claim_identity.lean_identifier("formula:add")
    assert not claim_identity.lean_identifier("curated:docs/model.md:12")
    assert claim_identity.lean_identifier("Atlas.Formula.Obligation.add")


def test_two_identities_may_not_share_one_declaration():
    _derived, item = _pending_formula()
    name = item["declaration_prefixes"][0]
    document = _document([_claim(name, name)])
    after = universe.derive(ROOT, document)
    details = [row["detail"] for row in claim_identity.binding_problems(document, after)]
    assert any("单射" in detail for detail in details), details


def test_unbound_pending_rows_stay_a_coverage_fact():
    derived = universe.derive(ROOT, CATALOG)
    assert derived["unbound"]
    assert claim_identity.binding_problems(CATALOG, derived) == []
