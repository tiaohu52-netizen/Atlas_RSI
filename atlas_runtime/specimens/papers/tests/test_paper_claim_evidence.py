"""Contract tests for the paper-claim evidence declaration.

Every paper claim declares the class of evidence its verdict rests on and, when the
axis carries one, the catalogued Lean obligation whose decision covers it. The tests
hold that declaration to the published catalog and to the score payload: a claim that
names a Lean obligation must name one the catalog carries, and a score payload must
carry the class its claim declares.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from atlas_runtime.specimens.papers import registry
from atlas_runtime.specimens.papers.pipelines import TRIPLET_DISPATCH

ROOT = pathlib.Path(__file__).resolve().parents[4]
CATALOG = ROOT / "atlas_runtime" / "formal" / "claims_catalog.json"


def catalog_claims():
    document = json.loads(CATALOG.read_text(encoding="utf-8"))
    return document, {claim["id"]: claim for claim in document["claims"]}


def test_every_claim_declares_a_closed_evidence_class():
    specs = registry.claim_specs()
    assert len(specs) == 25
    for spec in specs:
        declared = registry.CLAIM_EVIDENCE[spec["claim_id"]]
        assert spec["evidence_class"] == declared["evidence_class"]
        assert spec["evidence_class"] in registry.EVIDENCE_CLASSES
        assert spec["lean_declaration"] == declared["lean_declaration"]
    classes = [spec["evidence_class"] for spec in specs]
    assert classes.count("theorem") == 15
    assert classes.count("empirical") == 10


def test_declared_table_covers_every_claim_and_no_other_id():
    assert set(registry.CLAIM_EVIDENCE) == {spec["claim_id"] for spec in registry.claim_specs()}


def test_undeclared_claim_id_has_no_inherited_class():
    with pytest.raises(KeyError):
        registry.claim_evidence("G7.9")


def test_lean_binding_names_a_catalogued_obligation():
    document, catalog = catalog_claims()
    bound = [spec for spec in registry.claim_specs() if spec["lean_declaration"]]
    assert [spec["claim_id"] for spec in bound] == ["G4.1", "G4.4", "G6.5"]
    for spec in bound:
        name = spec["lean_declaration"]
        assert name in catalog, name
        row = catalog[name]
        assert row["lean_declaration"] == name
        assert row["status"] == "verified"
        assert row["membership"] == "member"
    assert document["counts"]["total"] == len(document["claims"])


def test_each_bound_claim_axis_stays_inside_its_catalog_axis():
    _, catalog = catalog_claims()
    for claim_id in ("G4.1", "G4.4", "G6.5"):
        spec = registry.get_claim(claim_id)
        row = catalog[spec["lean_declaration"]]
        assert row["axis"] in {axis["id"] for axis in document_axes()}


def document_axes():
    document, _ = catalog_claims()
    return document["axes"]


def test_score_payload_carries_the_declared_class():
    report = TRIPLET_DISPATCH["G5.1"]()["scores"]
    evidence = report["evidence"]
    declared = registry.claim_evidence("G5.1")
    assert evidence["claim_class"] == declared["evidence_class"]
    assert evidence["lean_declaration"] == declared["lean_declaration"]
    assert evidence["basis"] == "measurement"


def test_score_payload_echoes_the_lean_binding_of_a_bound_claim():
    report = TRIPLET_DISPATCH["G4.1"]()["scores"]
    evidence = report["evidence"]
    assert evidence["claim_class"] == "empirical"
    assert evidence["lean_declaration"] == "Atlas.Specimen.Obligation.g41ResolutionBounded"
    assert evidence["basis"] == "measurement"


def test_g1_2_reports_its_class_without_claiming_a_lean_binding():
    report = TRIPLET_DISPATCH["G1.2"]()["scores"]
    evidence = report["evidence"]
    assert evidence["claim_class"] == "theorem"
    assert evidence["lean_declaration"] is None
    assert evidence["basis"] == "measurement"

