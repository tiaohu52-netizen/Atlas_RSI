#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Golden snapshot for weights.resolve_structure() -- PY-5 non-narrowing guard.

Why this exists
---------------
The team hard rule is: "PY-5 删除必须以结构路线真能顶替为前提，不得为消数字
缩窄功能" -- deleting the Python name route is only allowed if the structural
route genuinely replaces it.

`test_weights_families.py` asserts high-level properties (unmapped=0, n_params
self-consistency, layer counts, MoE flags, role vocabulary). Those checks pass
even when a change silently reclassifies tensors: drop one tensor from a block
and re-attribute it elsewhere, and every count can still look right.

This test pins the classification itself. For each synthetic GGUF fixture it
compares the full structure output against
`atlas_runtime/fixtures/weights_structure_golden.json`.

Comparison rules, matching exactly what was verified non-narrowing in
`work/py5_cutover_differential/` (narrowing=0 against the pre-cutover Python
name route):

  * strict equality for layer count, unmapped count, n_params, layer_kinds,
    capabilities, root_blocks, every block's role and params;
  * tensor membership compared as a SET, not a sequence. The structural route
    emits the same tensors in a different order than the retired name route
    (68 blocks across the four fixtures). That ordering is deterministic and
    cosmetic -- unit identity derives from role_key, not region order -- so
    pinning the sequence would only create false alarms.

Regenerating the golden is a deliberate act: if a change is supposed to alter
classification, update the fixture and say so in the commit message. An
accidental narrowing fails here instead of passing silently.

Zero model, zero network, CPU, sub-second per fixture. synthetic-only.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PKG_PARENT)

from atlas_runtime import weights, weights_families

FIXTURE_ORDER = ["dense_llama", "moe_mixtral", "mixed_qwen35", "gpt2_style"]
GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "..", "fixtures", "weights_structure_golden.json")


def _load_golden():
    with open(GOLDEN, encoding="utf-8") as handle:
        return json.load(handle)["fixtures"]


def _actual(src):
    """Structure output reduced to the facts the golden pins."""
    s = weights.resolve_structure(src)
    return {
        "n_layers": len(s.get("layers", [])),
        "n_unmapped": s.get("n_unmapped"),
        "n_params": s.get("n_params"),
        "layer_kinds": s.get("layer_kinds"),
        "capabilities": s.get("capabilities"),
        "root_blocks": s.get("root_blocks"),
        "blocks": [
            {"index": L["index"],
             "blocks": {k: {"role": b["role"], "params": b["params"],
                            "tensors": sorted(b.get("tensors", []))}
                        for k, b in L["blocks"].items()}}
            for L in s.get("layers", [])
        ],
    }


def _diff(expected, actual, path="", out=None):
    """Structural diff that reports only meaningful (non-ordering) differences."""
    if out is None:
        out = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            if key not in expected:
                out.append(f"{path}.{key}: unexpected in actual")
            elif key not in actual:
                out.append(f"{path}.{key}: missing from actual")
            else:
                _diff(expected[key], actual[key], f"{path}.{key}", out)
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            out.append(f"{path}: length {len(expected)} -> {len(actual)}")
        for i, (e, a) in enumerate(zip(expected, actual)):
            _diff(e, a, f"{path}[{i}]", out)
    elif expected != actual:
        out.append(f"{path}: {expected!r} -> {actual!r}")
    return out


@pytest.mark.parametrize("name", FIXTURE_ORDER)
def test_structure_matches_golden_snapshot(name):
    """Classification must not narrow: full structure equals the golden."""
    golden = _load_golden()
    assert name in golden, f"golden has no entry for {name}"
    info = weights_families.build_fixture(name)
    actual = _actual(weights.source_from_path(info["path"]))
    diffs = _diff(golden[name], actual)
    assert not diffs, (
        f"[{name}] structure diverged from golden ({len(diffs)} difference(s)); "
        f"first 10:\n  " + "\n  ".join(diffs[:10])
    )


def test_golden_covers_every_fixture():
    """No fixture may be added to the matrix without a golden entry."""
    golden = _load_golden()
    assert sorted(golden) == sorted(FIXTURE_ORDER), (
        f"golden entries {sorted(golden)} != fixture order {sorted(FIXTURE_ORDER)}"
    )
