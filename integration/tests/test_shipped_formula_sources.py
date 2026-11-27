"""The shipped native library includes the whole formula tree, including nested source files."""
import json
import math
import os
from pathlib import Path
import re
import subprocess

import pytest


@pytest.mark.skipif(not os.environ.get("ATLAS_BIN"), reason="requires the native Atlas executable")
def test_native_formula_directory_matches_all_source_definitions():
    root = Path(__file__).resolve().parents[2]
    directory = root/"crates/atlas-formula/formulas"
    definitions = {name for path in directory.rglob("*.atlas")
                   for name in re.findall(r"^formula\s+(\w+)", path.read_text(encoding="utf8"), re.M)}
    raw = subprocess.check_output([os.environ["ATLAS_BIN"],"formula","list","--json"], cwd=root)
    assert {f["name"] for f in json.loads(raw)["formulas"]} == definitions


@pytest.mark.skipif(not os.environ.get("ATLAS_BIN"), reason="requires the native Atlas executable")
def test_shipped_cache_formulas_evaluate_by_standard_compute():
    from atlas_runtime.ir_eval import evaluate

    regret = evaluate("mixture_paired_regret", [("mixture",[.25,.75],"ratio"),("candidate",[2.,.5],"nat"),
                                                ("competitor",[1.,.25],"nat")], out_unit="nat")
    assert regret == pytest.approx(.4375)
    radius = evaluate("attention_context_error_envelope",
                      [("tv",.125,"ratio"),("value_diameter",4.,"scalar"),("value_error",.25,"scalar")],
                      out_unit="scalar")
    assert radius == pytest.approx(.75)
    assert evaluate("attention_score_oscillation_bound",
                    [("query_norm",2.,"scalar"),("key_error_diameter",3.,"scalar"),("abs_scale",.25,"scalar")],
                    out_unit="scalar") == pytest.approx(1.5)


@pytest.mark.skipif(not os.environ.get("ATLAS_BIN"), reason="requires the native Atlas executable")
def test_resident_study_formulas_use_the_shipped_evaluator():
    from atlas_runtime.ir_eval import evaluate

    def calc(name, fields, unit="nat"):
        return evaluate(name, fields, out_unit=unit)
    assert calc("central_directional_slope", [("positive", 1.5, "nat"), ("negative", .5, "nat"),
                                              ("h", .25, "scalar")]) == pytest.approx(2.)
    assert calc("richardson_centered_slope", [("coarse", 2.4, "nat"), ("fine", 2.1, "nat")]) == pytest.approx(2.)
    assert calc("prior_code_length", [("prior_mass", .5, "ratio")]) == pytest.approx(math.log(2))
    assert calc("prequential_expert_bound", [("expert_loss", 3., "nat"), ("prior_mass", .5, "ratio")]) == pytest.approx(3+math.log(2))
    assert calc("kl_shift_dual_bound", [("center", .5, "nat"), ("scale", 2., "nat"),
        ("log_partition", -.1, "scalar"), ("radius", .2, "scalar"), ("beta", .5, "scalar")]) == pytest.approx(.9)
    fields = [("values", [1., 2.], "nat"), ("distances", [.5,.5], "ratio"), ("slope", 1., "nat")]
    for name in ("lipschitz_extension_lower","lipschitz_extension_upper"):
        assert calc(name,fields) == pytest.approx(1.5)
