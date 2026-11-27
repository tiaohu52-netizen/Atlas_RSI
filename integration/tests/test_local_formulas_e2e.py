"""「计算包自带公式源」这条通道的端到端判据。

它回答的是：**Python 侧想算一个还没注册的数学项，怎么做才既自由又受控？**
答案不是「Python 自己算」（PY-1），也不是「先改 Rust 再重编译」，而是把
`.atlas` 表达式文本放进计算包的正式字段 `local_formulas`，让 Rust 现编译现求值：

* 表达式是**数据**，不是 Python 算术，也不是 Rust 分支；
* 编译时仍过同一套语法 / 单位 / 类型 / 元数检查，与内建同名会被拒；
* provenance 里 `evaluator = atlas.internal`，求值器只有一份。

这里同时钉住三条纪律：
1. 不传公式源时，未注册的公式名**不许**凭空算出来；
2. `local_formulas` 与旧 `meta.formula_sources` 同时出现要**拒绝**（一个来源）；
3. 旧 `meta.formula_sources` 单独出现仍可用（既有 IR 文档不断）。

证据分级：合成夹具，`synthetic-only`，不构成 real_evidence。
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

import pytest

from atlas_runtime import ir_eval

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ATLAS_BIN = os.environ.get("ATLAS_BIN") or os.path.join(ROOT, "target", "debug", "atlas")

def _run_doc(doc):
    """把一份计算包交给唯一入口，返回 (rc, stdout+stderr, 结果文档)。"""
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "computation.json")
        out = os.path.join(tmp, "result.json")
        with open(src, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, ensure_ascii=False)
        proc = subprocess.run([ATLAS_BIN, "compute", "run", src, "--out", out],
                              cwd=ROOT, capture_output=True, text=True)
        result = None
        if os.path.exists(out):
            result = json.load(open(out, encoding="utf-8"))
        return proc.returncode, proc.stdout + proc.stderr, result


def _doc(source_field: str) -> dict:
    """一份最小计算包；`source_field` 决定公式源走正式字段还是旧 meta。"""
    body = {
        "schema": "atlas.computation/2",
        "id": "local.formulas.demo",
        "objects": [],
        "inputs": [{"id": "x", "role": "measurement", "unit": "scalar", "value": 2.0}],
        "nodes": [{
            "id": "n1", "op": "atlas.demo_plus_one", "level": "l2",
            "args": [{"port": "x", "input": "x"}],
            "outputs": [{"name": "v", "identity": {
                "unit": "scalar", "estimator": "atlas.demo_plus_one"}}],
        }],
        "outputs": [{"id": "o.n1", "node": "n1", "port": "v",
                     "quantity": "y", "unit": "scalar"}],
    }
    if source_field == "local":
        body["local_formulas"] = ["formula demo_plus_one(x: scalar) -> scalar = x + 1"]
    elif source_field == "meta":
        body["meta"] = {"formula_sources": ["formula demo_plus_one(x: scalar) -> scalar = x + 1"]}
    elif source_field == "both":
        body["local_formulas"] = ["formula demo_plus_one(x: scalar) -> scalar = x + 1"]
        body["meta"] = {"formula_sources": ["formula demo_plus_one(x: scalar) -> scalar = x + 1"]}
    return body


def test_unregistered_formula_is_computed_from_the_package_source():
    value = ir_eval.evaluate(
        "demo_plus_one", [("x", 2.0, "scalar")], out_unit="scalar",
        formula_sources=["formula demo_plus_one(x: scalar) -> scalar = x + 1"])
    assert value == pytest.approx(3.0)


def test_without_source_the_unregistered_formula_is_not_invented():
    with pytest.raises(ir_eval.IrEvalError):
        ir_eval.evaluate("demo_plus_one", [("x", 2.0, "scalar")], out_unit="scalar")


def test_source_cannot_shadow_a_builtin_primitive():
    # op 用一个合法名字，让图闸先过；源里夹带一条与内建同名的公式，
    # 由编译期（compile_formula_sources）拒绝 —— 验的是「同名被拒」本身。
    with pytest.raises(ir_eval.IrEvalError, match="内建|重复"):
        ir_eval.evaluate(
            "demo_plus_one", [("x", 1.0, "scalar")], out_unit="scalar",
            formula_sources=[
                "formula demo_plus_one(x: scalar) -> scalar = x + 1",
                "formula add(x: scalar) -> scalar = x",
            ])


def test_source_with_syntax_error_is_rejected_not_ignored():
    with pytest.raises(ir_eval.IrEvalError):
        ir_eval.evaluate(
            "broken", [("x", 1.0, "scalar")], out_unit="scalar",
            formula_sources=["formula broken("])


@pytest.mark.parametrize("field, name", [
    ("local", "formal_field_is_accepted"),
    ("meta", "legacy_meta_field_still_works"),
])
def test_shipped_paths_compute_the_same_value(field, name):
    rc, output, result = _run_doc(_doc(field))
    assert rc == 0, output[:600]
    assert result["status"] == "ok"
    assert result["outputs"][0]["value"] == pytest.approx(3.0)


def test_result_records_the_formula_source_digest():
    """结果必须能指回「用的哪份公式源」：摘要按内容算，与走哪条通道无关。"""
    rc, output, result = _run_doc(_doc("local"))
    assert rc == 0, output[:600]
    digest = result["outputs"][0]["derivation"].get("local_formulas_digest")
    assert digest and digest.startswith("sha256:"), digest

    rc2, output2, legacy = _run_doc(_doc("meta"))
    assert rc2 == 0, output2[:600]
    assert legacy["outputs"][0]["derivation"]["local_formulas_digest"] == digest, (
        "同一份公式源走正式字段与旧 meta 必须得到同一摘要（内容寻址）")


def test_pack_is_the_organizer_and_its_digest_matches_the_result(tmp_path):
    """组织者契约：`formula pack` 去重、编译、给摘要；求值结果能用同一摘要对照。"""
    source = "formula pack_demo(x: scalar, k: scalar) -> scalar = x * k + 1"
    first = tmp_path / "a.atlas"
    second = tmp_path / "b.atlas"      # 同一内容、换个文件名：必须按内容去重
    first.write_text(source, encoding="utf-8")
    second.write_text(source, encoding="utf-8")

    proc = subprocess.run([ATLAS_BIN, "formula", "pack", str(first), str(second), "--json"],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[:600]
    packed = json.loads(proc.stdout)
    assert packed["ok"] is True
    assert packed["sources"] == [source], "同内容的两份源必须去重成一份"
    assert [row["name"] for row in packed["formulas"]] == ["pack_demo"]

    doc = {
        "schema": "atlas.computation/2", "id": "pack.demo", "objects": [],
        "local_formulas": packed["sources"],
        "inputs": [
            {"id": "x", "role": "measurement", "unit": "scalar", "value": 2.0},
            {"id": "k", "role": "measurement", "unit": "scalar", "value": 3.0},
        ],
        "nodes": [{
            "id": "n", "op": "atlas.pack_demo", "level": "l2",
            "args": [{"port": "x", "input": "x"}, {"port": "k", "input": "k"}],
            "outputs": [{"name": "v", "identity": {
                "unit": "scalar", "estimator": "atlas.pack_demo"}}],
        }],
        "outputs": [{"id": "o.n", "node": "n", "port": "v",
                     "quantity": "y", "unit": "scalar"}],
    }
    rc, output, result = _run_doc(doc)
    assert rc == 0, output[:600]
    assert result["outputs"][0]["value"] == pytest.approx(7.0)
    assert (result["outputs"][0]["derivation"]["local_formulas_digest"]
            == packed["digest"]), "组织者的摘要与求值结果的摘要必须是同一个"


def test_two_sources_at_once_are_rejected():
    rc, output, _ = _run_doc(_doc("both"))
    assert rc != 0, "两个来源同时出现必须拒绝，不能静默合并"
    assert "local_formulas" in output and "meta.formula_sources" in output
