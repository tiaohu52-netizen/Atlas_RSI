from copy import deepcopy
from fractions import Fraction

import pytest

from atlas_runtime.cache_policy_assessment import audit, decision, paired, query_units, reassess
from atlas_runtime.cache_policy_panel import read_panel
from atlas_runtime.cooperative_lineage import digest


def observation(prefixes):
    rows = {name: dict(losses=loss, bytes=dict(payload=n, original=d), queries={
        s:dict(source=s, mean_kl_nats=v) for s,v in loss.items()}) for name,(loss,n,d) in prefixes.items()}
    sources = {s for row in rows.values() for s in row["losses"]}
    return dict(prefixes=rows, losses={s:sum(row["losses"].get(s,0) for row in rows.values()) /
                               sum(s in row["losses"] for row in rows.values()) for s in sources})


def test_fraction_budget_compares_the_integer_bytes_and_scopes_partial_infeasibility():
    obs = {"0":observation({"p":({"s":0.0},1,3)})}
    settings = {"budget":{"fraction":0.3333333333333333}}
    partial = decision(obs, settings, space_size=2)
    assert partial["status"] == "no_measured_feasible_candidate"
    assert partial["table_status"] == "infeasible_budget"
    assert partial["cost_observations"]["0"]["exact_cost"] == "1/3"
    assert partial["cost_observations"]["0"]["status"] == "over_budget"
    assert decision(obs, settings, space_size=1)["status"] == "infeasible_budget"
    obs["1"] = observation({"p":({"s":1.0},1,4)})
    assert decision(obs, settings, space_size=2)["eligible_candidates"] == ["1"]


def test_known_sources_and_all_audit_prefixes_have_separate_hard_costs():
    obs = {"0":observation({"p":({"known":0},3,32), "new-p":({"extra":2},30,32)}),
           "1":observation({"p":({"known":1},7,32), "new-p":({"extra":0},4,32)})}
    s = {"budget":{"bytes":5}}
    r = audit(obs, s, {"nominal":"0","robust":"1"}, ["known"], 4)
    assert r["audit_oracle"]["eligible_candidates"] == ["0"]
    assert r["frozen_policy_readings"]["nominal"]["candidate"] == "0"
    assert r["frozen_policy_readings"]["robust"]["status"] == "over_budget"
    assert r["frozen_policy_budget"]["nominal"]["all_audit_prefixes"]["cost"] == 30
    assert r["frozen_policy_budget"]["nominal"]["covered_sources"]["cost"] == 3
    assert r["frozen_policy_budget"]["nominal"]["all_audit_prefixes"]["status"] == "over_budget"
    assert r["candidate_coverage"] == {"measured":2, "space_size":4, "exhaustive":False,
                                       "calibration_measured":2, "replayed_all_calibration_candidates":True}


def test_declared_donor_cycle_suppresses_prefix_interval_but_distinct_donors_retain_it():
    names = ["a","b","c","d"]
    obs = {"0":observation({n:({"foreign":0},1,2) for n in names}),
           "1":observation({n:({"foreign":i},1,2) for i,n in enumerate(names)})}
    panel = [dict(id=n, queries=[dict(id="foreign", source="foreign", suffix_document=names[(i+1)%4])])
             for i,n in enumerate(names)]
    selected, bootstrap = dict(nominal="0",robust="1"), dict(seed=12,draws=128)
    connected = paired(obs, selected, bootstrap, panel)["foreign"]
    assert connected["mean_robust_minus_nominal"] == 1.5 and connected["cluster_prefix_counts"] == [4]
    assert connected["interval_status"] == "insufficient_independent_clusters"
    assert "paired_prefix_bootstrap_95" not in connected
    for row in panel:
        row["queries"][0]["suffix_document"] = row["id"] + "-independent"
    independent = paired(obs, selected, bootstrap, panel)["foreign"]
    assert independent["declared_unit_clusters"] == 4 and "paired_prefix_bootstrap_95" in independent
    panel[0]["queries"][0]["units"] = ["common"]
    panel[1]["queries"][0]["units"] = ["common"]
    groups = paired(obs, selected, bootstrap, panel)["foreign"]
    assert groups["cluster_prefix_counts"] == [2,1,1] and "paired_cluster_bootstrap_95" in groups
    assert groups["mean_robust_minus_nominal"] == 1.5
    legacy = paired(obs,selected,bootstrap)["foreign"]
    assert legacy["interval_status"] == "need_original_panel_sampling_units"
    for reading in obs.values():
        for row in panel:
            reading["prefixes"][row["id"]]["queries"]["foreign"]["units"] = query_units(row,row["queries"][0])
    assert paired(obs,selected,bootstrap)["foreign"] == groups
    for reading in obs.values():
        reading["prefixes"] = dict(reversed(list(reading["prefixes"].items())))
    assert paired(obs,selected,bootstrap,prefix_order=names)["foreign"] == groups


def test_reassess_accepts_historical_freezes_and_checks_the_actual_panel():
    s = dict(space=dict(choices=[None, {"bits":3}]), budget={"bytes":10}, bootstrap=dict(seed=5, draws=32))
    table = {"0":observation({"p":({"s":1.0},6,9)}),"1":observation({"p":({"s":0.0},8,9)})}
    panel = [dict(id="p",prefix=[3,2],queries=[dict(id="s",source="s",tokens=[4])])]
    normalized, _, _ = read_panel(panel)
    payload = dict(protocol=digest(s),model=dict(state="checkpoint"),regions=[{}], states=[[0],[1]],
                   selected=dict(nominal="0",robust="0"),sources=["s"])
    freeze = dict(payload=payload, sha256=digest(payload))
    report = dict(frozen_sha256=freeze["sha256"], model=payload["model"], candidates=table, panel_sha256=digest(normalized))
    r = reassess(report,s,frozen=freeze,panel=panel)
    assert r["forwards"] == 0 and r["recomputed_from_recorded_observations"] and r["assessment_revision"] == 2
    assert r["audit_oracle"]["robust"]["candidate"] == "1" and r["selected"] == payload["selected"]
    assert r["frozen_policy_readings"]["robust"]["worst_regret"] == 1
    assert r["paired_by_source"]["s"]["interval_status"] == "insufficient_independent_clusters"
    from python.worker_op_cache_policy_assessment import op_cache_policy_assessment
    worker_result, = op_cache_policy_assessment(None, dict(report=report,study=s,frozen=freeze,panel=panel))
    assert worker_result["done"]["output"]["value"] == r and worker_result["done"]["n_forward"] == 0
    fit = reassess(dict(report, frozen=freeze),s)
    assert fit["recorded_selected"]["robust"] == "0" and fit["selection"]["robust"]["candidate"] == "1"
    altered = deepcopy(panel)
    altered[0]["queries"][0]["suffix_document"] = "foreign"
    with pytest.raises(ValueError,match="panel digest"):
        reassess(report,s,frozen=freeze,panel=altered)
    with pytest.raises(ValueError,match="freeze"):
        reassess(report,s,frozen=dict(freeze,sha256="other"))
    assert Fraction(r["frozen_policy_budget"]["robust"]["all_audit_prefixes"]["exact_cost"]) == 6
    limited = dict(report, candidates={"0":table["0"]}, audit_mode="frozen_choices_only")
    choice = reassess(limited,s,frozen=freeze,panel=panel)
    assert choice["frozen_policy_readings"]["robust"]["worst_regret"] == 0
    assert choice["frozen_policy_readings"]["robust"]["bound_for_full_calibration_comparator"] == "lower"
    assert choice["audit_oracle"]["candidate_coverage"]["calibration_measured"] == 2
    assert not choice["audit_oracle"]["candidate_coverage"]["replayed_all_calibration_candidates"]
    with pytest.raises(ValueError,match="candidate states"):
        reassess(dict(report,candidates={"0":table["0"]}),s,frozen=freeze)


def test_reassessment_detects_inconsistent_saved_query_or_byte_breakdown():
    from atlas_runtime.cache_policy_assessment import _verify_recorded

    raw = {"a":observation({"p":({"source":.25},4,8)})}
    p = raw["a"]["prefixes"]["p"]
    p["queries"]["source"].update(position_kl_nats=[[.2,.3]], positions=2)
    p["bytes"].update(encoded=2, unedited=2, scope="observed tensor payload",
                      pieces=[dict(bytes=dict(codes=1,scales=1),original=6)])
    checked = _verify_recorded(raw)
    assert checked["recorded_positions"] == 2 and checked["verified_piece_breakdowns"] == 1
    p["queries"]["source"]["position_kl_nats"][0][0] = .4
    with pytest.raises(ValueError,match="loss mean"):
        _verify_recorded(raw)
    p["queries"]["source"]["position_kl_nats"][0][0] = .2
    p["bytes"]["pieces"][0]["bytes"]["scales"] = 5
    with pytest.raises(ValueError,match="per-region"):
        _verify_recorded(raw)
