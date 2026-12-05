"""外部证据闸：把「缺产物 -> 单条 skip -> 整套仍绿」这条折成通过的路径钉成红。

三处断言依赖未入库的外部证据（work/ 不入索引，干净 checkout 里没有它），证据一律走 ATLAS_WORK：

  runtime_snapshots/{corpus_final3,base,s2000}/manifest.json
      -> atlas_runtime/tests/test_acceptance.py（脚本式验收闸，缺证据退 3）
  loop-speed-20261121/quant-deploy-split-{mixed,bf16}-report.json
      -> test_quant_attribution_modes.py::test_actual_split_deployment_arms_compare_through_worker_transport
  graded-architectures-20261125/models/graded.artifact
      -> test_worker_continuous_equivalence.py::test_continuous_equivalence_worker_on_graded_artifact

判据两半，缺一不可：
  1) 产物必须在 ATLAS_WORK 下存在、非空、非占位符（JSON 可解析 / artifact 是 zip 容器）；
  2) 产物在的时候，依赖它的断言必须真跑：子进程跑该 nodeid，junit 里 skipped 必须为 0。
     只 skip 不跑 = 红。

仓内既有的同族模块用 pytestmark.skipif 在收集期门控，保持原样（单个文件仍可脱离证据收集与运行）；
本闸是「缺席不得算通过」这条裁定的唯一落点，所以不把它们逐个改成失败。
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = Path(os.environ["ATLAS_WORK"]) if os.environ.get("ATLAS_WORK") else None

SNAPSHOTS = ("corpus_final3", "base", "s2000")
RECEIPTS = ("mixed", "bf16")
GRADED_PARTS = ("graded-architectures-20261125", "models", "graded.artifact")

ACCEPTANCE = "test_acceptance.py"
QUANT_NODE = ("atlas_runtime/tests/test_quant_attribution_modes.py"
              "::test_actual_split_deployment_arms_compare_through_worker_transport")
EQUIV_NODE = ("atlas_runtime/tests/test_worker_continuous_equivalence.py"
              "::test_continuous_equivalence_worker_on_graded_artifact")


def _p(*parts):
    return None if WORK is None else WORK.joinpath(*parts)


def _json_problem(path, keys, nonempty=()):
    if path is None:
        return "ATLAS_WORK 未设置，无法定位证据"
    if not path.is_file():
        return "缺文件 %s" % path
    if path.stat().st_size == 0:
        return "空文件 %s" % path
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return "%s 不是可解析的 JSON：%s" % (path, exc)
    if not isinstance(doc, dict):
        return "%s 不是 JSON 对象" % path
    missing = [k for k in keys if k not in doc]
    if missing:
        return "%s 缺字段 %s" % (path, missing)
    for key in nonempty:
        if not doc.get(key):
            return "%s 的 %s 是空的" % (path, key)
    return ""


def _artifact_problem(path):
    if path is None:
        return "ATLAS_WORK 未设置，无法定位证据"
    if not path.is_file():
        return "缺文件 %s" % path
    if path.stat().st_size == 0:
        return "空文件 %s" % path
    if not zipfile.is_zipfile(str(path)):
        return "%s 不是 TorchScript 归档（zip 容器）" % path
    return ""


def _evidence_gate(problems):
    if not problems:
        return
    pytest.fail("EVIDENCE_ABSENT（缺产物不算通过）：" + "；".join(problems), pytrace=False)


def _child_env(tmp):
    env = {**os.environ,
           "ATLAS_PYTHON": os.environ.get("ATLAS_PYTHON") or sys.executable,
           "PYTHONIOENCODING": "utf-8",
           "PYTHONDONTWRITEBYTECODE": "1",
           "TMP": str(tmp), "TEMP": str(tmp), "ATLAS_TMPDIR": str(tmp)}
    if WORK is None:
        env.pop("ATLAS_WORK", None)
    else:
        env["ATLAS_WORK"] = str(WORK)
    return env


def _junit_counts(report):
    root = ET.parse(str(report)).getroot()
    suites = root.findall("testsuite") if root.tag != "testsuite" else [root]
    return {key: sum(int(s.get(key) or 0) for s in suites)
            for key in ("tests", "failures", "errors", "skipped")}


def _run_pytest(nodeids, tmp, cwd=ROOT):
    report = Path(tmp) / ("junit-%d.xml" % len(list(Path(tmp).iterdir())))
    proc = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q",
                           "-p", "no:cacheprovider", "--junitxml", str(report), *nodeids],
                          cwd=str(cwd), capture_output=True, text=True,
                          env=_child_env(tmp), timeout=900)
    return proc, _junit_counts(report)


def _ran_for_real(counts):
    return (counts["tests"] >= 1 and counts["skipped"] == 0
            and counts["failures"] == 0 and counts["errors"] == 0)


def _script_says_evidence_absent(returncode, text):
    return returncode == 3 or "EVIDENCE_ABSENT" in (text or "")


def _run_nodeids_for_real(nodeids, problems, tmp, what):
    _evidence_gate(problems)
    proc, counts = _run_pytest(nodeids, tmp)
    tail = ((proc.stdout or "") + (proc.stderr or ""))[-900:]
    assert _ran_for_real(counts), ("%s 没有真跑（junit=%s）：%s" % (what, counts, tail))
    return counts


def test_acceptance_snapshots_are_supplied_and_not_declared_absent(tmp_path):
    problems = [_json_problem(_p("runtime_snapshots", name, "manifest.json"),
                              ("bundles",), nonempty=("bundles",))
                for name in SNAPSHOTS]
    _evidence_gate([p for p in problems if p])
    proc = subprocess.run([sys.executable, "-B", str(HERE / ACCEPTANCE)],
                          cwd=str(ROOT), capture_output=True, text=True,
                          env=_child_env(tmp_path), timeout=1800)
    text = (proc.stdout or "") + (proc.stderr or "")
    assert not _script_says_evidence_absent(proc.returncode, text), text[-600:]
    assert proc.returncode in (0, 1), ("验收闸的退出码必须是 0/1（3 已被证据缺席占用）：%d %s"
                                       % (proc.returncode, text[-600:]))


def test_split_quant_receipts_are_supplied_and_the_comparison_really_runs(tmp_path):
    problems = [_json_problem(_p("loop-speed-20261121", "quant-deploy-split-%s-report.json" % name),
                              ("protocol", "evidence", "resources"))
                for name in RECEIPTS]
    _run_nodeids_for_real([QUANT_NODE], [p for p in problems if p], tmp_path,
                          "两臂量化对比")


def test_graded_artifact_is_supplied_and_the_continuous_equivalence_really_runs(tmp_path):
    problems = [_artifact_problem(_p(*GRADED_PARTS))]
    _run_nodeids_for_real([EQUIV_NODE], [p for p in problems if p], tmp_path,
                          "连续等价认证")


def test_gate_counts_a_skip_only_run_as_not_green(tmp_path):
    skipped = tmp_path / "skippedcase"
    skipped.mkdir()
    (skipped / "test_only_skips.py").write_text(
        "import pytest" + chr(10) + chr(10) + chr(10) +
        "def test_real():" + chr(10) + "    assert 1 + 1 == 2" + chr(10) + chr(10) + chr(10) +
        "def test_absent():" + chr(10) + "    pytest.skip(\"evidence absent\")" + chr(10),
        encoding="utf-8")
    proc, counts = _run_pytest([str(skipped / "test_only_skips.py")], skipped, cwd=skipped)
    assert counts["tests"] == 2 and counts["skipped"] == 1 and counts["failures"] == 0, counts
    assert not _ran_for_real(counts), "只 skip 不跑必须在闸判据下为红：%s" % counts

    real = tmp_path / "realcase"
    real.mkdir()
    (real / "test_real.py").write_text(
        "def test_real():" + chr(10) + "    assert 1 + 1 == 2" + chr(10),
        encoding="utf-8")
    proc2, counts2 = _run_pytest([str(real / "test_real.py")], real, cwd=real)
    assert _ran_for_real(counts2), "全真跑的运行必须在闸判据下为绿：%s" % counts2


def test_gate_reads_evidence_absence_from_the_exit_code_and_marker(tmp_path):
    cases = {
        "marked.py": ("print(\"EVIDENCE_ABSENT  x\")" + chr(10) + "raise SystemExit(3)" + chr(10), True),
        "quiet.py": ("raise SystemExit(0)" + chr(10), False),
        "failed.py": ("raise SystemExit(1)" + chr(10), False),
    }
    for name, (source, expected) in cases.items():
        path = tmp_path / name
        path.write_text(source, encoding="utf-8")
        proc = subprocess.run([sys.executable, "-B", str(path)], capture_output=True,
                              text=True, cwd=str(tmp_path), env=_child_env(tmp_path))
        got = _script_says_evidence_absent(proc.returncode,
                                           (proc.stdout or "") + (proc.stderr or ""))
        assert got is expected, "%s: 证据缺席判定错了（rc=%d）" % (name, proc.returncode)


def test_verdict_maps_absent_evidence_to_the_distinct_nonzero_code():
    spec = importlib.util.spec_from_file_location("acceptance_under_gate", HERE / ACCEPTANCE)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(module)
    assert module.evidence_verdict([], []) == 0, "断言全过且证据齐全才允许 0（通过）"
    assert module.evidence_verdict([], ["missing"]) == 3, "证据缺席必须是 3，不能折成 0"
    assert module.evidence_verdict(["boom"], []) == 1, "断言失败是 1"
    assert module.evidence_verdict(["boom"], ["missing"]) == 1, "断言失败优先于证据缺席"
