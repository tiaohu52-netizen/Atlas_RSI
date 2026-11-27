"""A scene must not turn undeclared model facts into zero or negative claims."""

from atlas_runtime.space_builder import build_instances, build_views
from atlas_runtime.space_schema import model_summary


def test_missing_and_explicit_zero_model_facts_remain_distinct():
    missing = model_summary({})
    assert missing["n_params"] is None
    assert missing["n_layers"] is None
    assert missing["n_modules"] is None
    assert missing["is_moe"] is None
    views = build_views({}, [], [])
    assert "未知 层、未知 参数" in views[0]["what_it_says"]
    assert "未提供" in views[3]["what_it_says"]

    declared = {"n_params": 0, "n_layers": 0, "n_modules": 0,
                "capabilities": {"is_moe": False}}
    summary = model_summary(declared)
    assert (summary["n_params"], summary["n_layers"], summary["n_modules"]) == (0, 0, 0)
    assert summary["is_moe"] is False
    assert "0 层、0 参数" in build_views(declared, [], [])[0]["what_it_says"]


def test_role_only_instances_do_not_invent_parameter_counts():
    decl = {"n_layers": 1, "roles": {"attention-like": ["layer0.attn"]}}
    instances = build_instances(decl)
    assert len(instances) == 1
    assert instances[0]["n_params"] is None
    assert instances[0]["provenance"]["source"] == "declaration.roles"
    assert instances[0]["provenance"]["field"] == "role"
