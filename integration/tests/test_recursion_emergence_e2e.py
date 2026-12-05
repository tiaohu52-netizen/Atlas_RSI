"""RSI 涌现回路端到端：全部经 CLI，零 `component invoke`。

证明的不是「零件能算」，而是核自己驱动的回路能闭合：

    R1 命题待攻击 → attack(幸存) → R2 T12 构造环（幸存命题 ⇒ 结晶规律）→
    用户批准 → R4 可判面扩张 ⇒ 生成新命题 p2（不在初始请求里）→
    攻击 + 参照接纳 → p2 判定 → T12 复燃 ⇒ 递归第二层

每个载荷都由 `capability plan` + `capability run` 经 CLI 产出；回执经
`recursion transition` 接成下一轮状态；多轮报告经 `recursion chain` 绑定成链。

用户批准（`proposition.ratify`）是行动半环里唯一的人类裁定，由本测试代演并
显式标注——Atlas 的 authority 恒为 proposal，这一步不可能由核自己完成。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
ATLAS = ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")

PROPOSITION = {
    "schema": "atlas.proposition/1",
    "id": "p1",
    "statement": "residual gap stays within 0.1 across experts",
    "formula": "gap = f(x)",
    "domain": {"family": "toy", "axes": {}},
    "falsifier": {"measurement": "gap", "threshold": 0.1, "direction": "abs_gt"},
    "status": "proposed",
    "evidence": [],
}

REQUEST_1 = {
    "schema": "atlas.recursion_request/2",
    "id": "emergence-e2e",
    "round": 1,
    "axes": [{"name": "depth", "declared": ["1"], "observed": ["1"], "weight": 1.0}],
    "targets": [{"quantity": "metric", "required_status": "recovered",
                 "observed_status": "recovered", "models": 1}],
    "population": [{"spec_id": "s0",
                    "spec_digest": "sha256:" + "0" * 64,
                    "axes": {"depth": "1"}, "status": "validated"}],
    "candidates": [],
    "scope": {"kind": "axis_coverage"},
    "propositions": [PROPOSITION],
    "laws": [],
    "layers": ["R0", "R1", "R2"],
    "budget": {"max_actions": 64, "max_new_specs": 32, "max_measurements": 16},
}

TRANSFER = {"schema": "atlas.transfer/1", "anchor": "anchor-1",
            "deviation": 0.2, "uncertainty": 0.05}


def atlas(*args: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["ATLAS_ROOT"] = str(ROOT)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "atlas_runtime"), str(ROOT / "python"),
         env.get("PYTHONPATH", "")]
    )
    return subprocess.run([str(ATLAS), *args], capture_output=True, text=True,
                          env=env, cwd=str(ROOT))


def plan_run(tmp_path: Path, tag: str, from_schema: str, to_schema: str,
             request: dict) -> dict:
    """经 CLI 执行一条单跳计划，返回产物本体（run 的 TypedValue 拆包后的 value）。"""
    plan = tmp_path / f"{tag}-plan.json"
    inputs = tmp_path / f"{tag}-inputs.json"
    out = tmp_path / f"{tag}-run.json"
    planned = atlas("capability", "plan", "--from", from_schema, "--to", to_schema,
                    "--out", str(plan))
    assert planned.returncode == 0, planned.stderr
    inputs.write_text(json.dumps({from_schema: request}), encoding="utf-8")
    ran = atlas("capability", "run", "--plan", str(plan), "--inputs", str(inputs),
                "--out", str(out))
    assert ran.returncode == 0, ran.stderr
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["complete"] is True
    assert all(step["status"] == "ready" for step in result["steps"].values())
    typed = result["steps"][result["roots"][0]]["output"]
    return typed["value"]


def next_round(tmp_path: Path, request: dict, prior_report: dict | None) -> dict:
    req = tmp_path / "req.json"
    rep = tmp_path / "rep.json"
    req.write_text(json.dumps(request), encoding="utf-8")
    args = ["recursion", "next", str(req), "--out", str(rep)]
    if prior_report is not None:
        prev = tmp_path / "prev.json"
        prev.write_text(json.dumps(prior_report), encoding="utf-8")
        args += ["--prior", str(prev)]
    proc = atlas(*args)
    assert proc.returncode == 0, proc.stderr
    return json.loads(rep.read_text(encoding="utf-8"))


def transition(tmp_path: Path, request: dict, receipts: list, report: dict) -> dict:
    req = tmp_path / "req.json"
    rep = tmp_path / "rep.json"
    rec = tmp_path / "rec.json"
    out = tmp_path / "next.json"
    req.write_text(json.dumps(request), encoding="utf-8")
    rep.write_text(json.dumps(report), encoding="utf-8")
    rec.write_text(json.dumps(receipts), encoding="utf-8")
    proc = atlas("recursion", "transition", str(req), "--receipts", str(rec),
                 "--report", str(rep), "--out", str(out))
    assert proc.returncode == 0, proc.stderr
    return json.loads(out.read_text(encoding="utf-8"))


def receipt(kind: str, subject: str, payload_kind: str, payload: dict) -> dict:
    return {"kind": kind, "subject": subject, "status": "done",
            "result_ref": "cli:capability-run", "payload": {"payload_kind": payload_kind,
                                                            **payload}}


def attack(tmp_path: Path, tag: str, proposition: dict, value: float,
           artifact: str, digest_char: str) -> dict:
    return plan_run(tmp_path, tag, "atlas.proposition_attack_request/1",
                    "atlas.counterexample/1", {
                        "schema": "atlas.proposition_attack_request/1",
                        "proposition": proposition,
                        "artifact": artifact,
                        "artifact_digest": "sha256:" + digest_char * 64,
                        "measurement": {"quantity": "gap", "value": value,
                                        "uncertainty": 0.02},
                        "expected": 1.0,
                        "object_axes": {},
                        "provenance": {"session": "cli-e2e",
                                       "operation": "proposition.attack"},
                        "proposition_formula": proposition["formula"],
                    })


@pytest.fixture(scope="module")
def emergence_loop(tmp_path_factory):
    """驱动完整涌现回路，返回每轮报告与最终请求（全部经 CLI）。"""
    tmp_path = tmp_path_factory.mktemp("emergence")
    reports = []
    request = REQUEST_1

    # —— R1：命题待攻击 ——
    rep = next_round(tmp_path, request, None)
    reports.append(rep)
    assert [g["kind"] for g in rep["gaps"]] == ["proposition_untested"]
    assert [(a["kind"], a["subject"]) for a in rep["actions"]] == [
        ("attack_proposition", "proposition:p1")]
    assert rep["decidability_gain"]["total"] == 0

    # —— attack(幸存) → R2：T12 构造环要求结晶 ——
    hit = attack(tmp_path, "atk1", PROPOSITION, 1.05, "a1", "a")
    assert hit["verdict"] == "survived"
    request = transition(tmp_path, request,
                         [receipt("attack_proposition", "proposition:p1",
                                  "counterexample", {"counterexample": hit})], rep)
    assert request["propositions"][0]["status"] == "supported"

    rep = next_round(tmp_path, request, reports[-1])
    reports.append(rep)
    # T12：命题已幸存但台账无对应规律 ⇒ 结晶为规律
    assert [g["kind"] for g in rep["gaps"]] == ["law_uncrystallized"]
    assert [(a["kind"], a["subject"]) for a in rep["actions"]] == [
        ("crystallize_law", "proposition:p1")]

    # —— 结晶 → R3：规律进台账但不可参照 ——
    law = plan_run(tmp_path, "cry1", "atlas.proposition_crystallize_request/1",
                   "atlas.law/1", {
                       "schema": "atlas.proposition_crystallize_request/1",
                       "proposition": {**PROPOSITION, "status": "supported",
                                       "evidence": ["a1"]},
                       "counterexamples": [hit]})
    assert law["authority"] == "proposal"
    request = transition(tmp_path, request,
                         [receipt("crystallize_law", "proposition:p1", "law",
                                  {"law": law})], rep)
    assert [l["id"] for l in request["laws"]] == ["law.p1"]
    assert request["laws"][0]["authority"] == "proposal"

    rep = next_round(tmp_path, request, reports[-1])
    reports.append(rep)
    assert [g["kind"] for g in rep["gaps"]] == ["law_unreferenced"]

    # —— 用户批准 + 迁移（行动半环里唯一的人类裁定，本测试代演） ——
    ratified_law = {**law, "authority": "user_ratified", "transfer": TRANSFER}
    ratification = plan_run(tmp_path, "rat1", "atlas.proposition_ratify_request/1",
                            "atlas.law_ratification/1", {
                                "schema": "atlas.proposition_ratify_request/1",
                                "law": ratified_law,
                                "adjudicator": "user-e2e",
                                "reference": "decision/2026-11-14#1",
                                "code_version": "e2e-1",
                                "provenance": {"session": "cli-e2e",
                                               "operation": "proposition.ratify"}})
    request = transition(tmp_path, request,
                         [receipt("crystallize_law", "law:law.p1", "law",
                                  {"law": ratified_law})], rep)
    assert request["laws"][0]["authority"] == "user_ratified"

    # —— R4：可判面扩张 ⇒ 生成新命题 ——
    rep = next_round(tmp_path, request, reports[-1])
    reports.append(rep)
    assert [g["kind"] for g in rep["gaps"]] == ["decidable_face_expanded"]
    assert [(a["kind"], a["subject"]) for a in rep["actions"]] == [
        ("propose_proposition", "law:law.p1")]
    gain = rep["decidability_gain"]
    assert gain["newly_referenceable_laws"] == 1
    assert gain["total"] == 1

    new_prop = plan_run(tmp_path, "def1", "atlas.proposition_define_request/1",
                        "atlas.proposition/1", {
                            "schema": "atlas.proposition_define_request/1",
                            "id": "p2",
                            "statement": "derived in the expanded decidable face",
                            "formula": "gap = f(x)",
                            "domain": {"family": "toy", "axes": {}},
                            "falsifier": {"measurement": "gap", "threshold": 0.2,
                                          "direction": "abs_gt"}})
    assert new_prop["id"] == "p2"
    request = transition(tmp_path, request,
                         [receipt("propose_proposition", "law:law.p1", "proposition",
                                  {"proposition": new_prop})], rep)
    assert [p["id"] for p in request["propositions"]] == ["p1", "p2"]

    # —— R5：新命题同时收到攻击 + 参照接纳（T20 的参照 targeting） ——
    rep = next_round(tmp_path, request, reports[-1])
    reports.append(rep)
    assert [g["kind"] for g in rep["gaps"]] == ["proposition_untested",
                                                "reference_available"]
    assert sorted((a["kind"], a["subject"]) for a in rep["actions"]) == [
        ("attack_proposition", "proposition:p2"),
        ("register_reference", "proposition:p2")]

    hit2 = attack(tmp_path, "atk2", new_prop, 1.15, "a2", "b")
    assert hit2["verdict"] == "survived"
    reference = plan_run(tmp_path, "ref1", "atlas.proposition_reference_request/1",
                         "atlas.law_reference/1", {
                             "schema": "atlas.proposition_reference_request/1",
                             "law": ratified_law,
                             "provenance": {"session": "cli-e2e",
                                            "operation": "proposition.reference"},
                             "ratification": ratification})
    acceptance = plan_run(tmp_path, "acc1", "atlas.accept_reference_request/1",
                          "atlas.reference_acceptance/1", {
                              "schema": "atlas.accept_reference_request/1",
                              "reference": reference,
                              "proposition": new_prop,
                              "provenance": {"session": "cli-e2e",
                                             "operation": "proposition.accept_reference"}})
    assert acceptance["accepted"] is True
    request = transition(tmp_path, request, [
        receipt("attack_proposition", "proposition:p2", "counterexample",
                {"counterexample": hit2}),
        receipt("register_reference", "proposition:p2", "acceptance",
                {"acceptance": acceptance}),
    ], rep)

    # —— R6：p2 判定 ⇒ T12 复燃（递归第二层） ——
    rep = next_round(tmp_path, request, reports[-1])
    reports.append(rep)
    assert [g["kind"] for g in rep["gaps"]] == ["law_uncrystallized"]
    assert [(a["kind"], a["subject"]) for a in rep["actions"]] == [
        ("crystallize_law", "proposition:p2")]
    assert rep["decidability_gain"]["newly_decided_propositions"] == 1

    return {"reports": reports, "request": request, "tmp_path": tmp_path}


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_recursion_emergence_loop_closes_through_cli(emergence_loop):
    """核自己走出 T12 构造环 + T20 生成环，新命题不在初始请求里。"""
    reports = emergence_loop["reports"]
    request = emergence_loop["request"]

    # 涌现的证据：p2 由核在 R4 提议，不在 REQUEST_1 的 propositions 里
    assert [p["id"] for p in REQUEST_1["propositions"]] == ["p1"]
    assert [p["id"] for p in request["propositions"]] == ["p1", "p2"]

    # T12 在 R2 与 R6 两次自主触发：构造环是递归的，不是一次性钩子
    assert reports[1]["gaps"][0]["kind"] == "law_uncrystallized"
    assert reports[-1]["gaps"][0]["kind"] == "law_uncrystallized"

    # R5 核同时排了两个动作，无需外部提示规律域覆盖新命题
    assert len(reports[4]["actions"]) == 2

    # 可判面增益轨迹：幸存命题被判定（R2/R6 各 +1）与规律可参照（R4 +1）交替
    gains = [rep["decidability_gain"]["total"] for rep in reports]
    assert gains == [0, 1, 0, 1, 0, 1]
    # 增益的语义：R2/R6 的 +1 是「命题被判定」，R4 的 +1 是「规律变为可参照」
    assert reports[1]["decidability_gain"]["newly_decided_propositions"] == 1
    assert reports[5]["decidability_gain"]["newly_decided_propositions"] == 1
    assert reports[3]["decidability_gain"]["newly_referenceable_laws"] == 1

    # 行动半环：核产出的规律 authority 恒为 proposal，批准后才可参照
    assert request["laws"][0]["authority"] == "user_ratified"


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas binary is not built")
def test_recursion_chain_sound_after_emergence_loop(emergence_loop):
    """多轮报告经 recursion chain 绑定，摘要逐轮重算、链向前绑定。"""
    tmp_path = emergence_loop["tmp_path"]
    paths = []
    for index, report in enumerate(emergence_loop["reports"]):
        path = tmp_path / f"report-{index}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        paths.append(str(path))
    chain = tmp_path / "chain.json"
    proc = atlas("recursion", "chain", "--reports", ",".join(paths),
                 "--out", str(chain))
    assert proc.returncode == 0, proc.stderr
    bound = json.loads(chain.read_text(encoding="utf-8"))
    assert bound["schema"] == "atlas.foundry_recursion_chain/2"
    assert len(bound["rounds"]) == len(emergence_loop["reports"])
    # 链上每一轮都内嵌完整报告，涌现轨迹可逐轮回放
    assert [round_item["report"]["decidability_gain"]["total"]
            for round_item in bound["rounds"]] == [0, 1, 0, 1, 0, 1]
    # 链向前绑定：每轮摘要带自己的缺口集与下一态摘要
    assert [round_item["gaps"] for round_item in bound["rounds"]] == [
        ["proposition_untested"], ["law_uncrystallized"], ["law_unreferenced"],
        ["decidable_face_expanded"],
        ["proposition_untested", "reference_available"], ["law_uncrystallized"],
    ]
