"""CPU 端到端探针：`envelope.assess` 的四种判定与它们的理由。

不是第二个 CLI：所有判断都经 `atlas component invoke` 产出，再用 `atlas check` 过三层闸。
本脚本只检查一件事——**每个结论都带可读的出处**：`answerable` 说清满足了哪条要求，
`insufficient` 点名缺失的要求，`undetermined` 说明缺的是读数而不是能力，
`invalid` 指出谓词引用了未声明的统计量。

用法：`python3 scripts/probe/envelope_component_probe.py [--out work/envelope_probe]`
"""
from __future__ import annotations
from atlas_runtime.tool_args import parse

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas_runtime.py_discipline import declared, tool_schema_id

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("ATLAS_BIN", ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")))

IDENTITY = declared('envelope_component_probe.IDENTITY')
READING = dict(declared("envelope_probe.READING"), identity=IDENTITY)
PREDICATE = {"compare": {"statistic": "ppl", "op": "lt",
                         "bound": {"value": 3.0, "unit": "nats_per_token"}}}


def envelope(predicate, *, precision=None, requirement_id="r1"):
    requirement = {
        "id": requirement_id,
        "role": "measurement",
        "required": True,
        "identity": IDENTITY,
        "accepted_statuses": ["measured"],
    }
    if precision:
        requirement["min_precision"] = precision
    return {
        "schema": tool_schema_id("answerable_envelope"),
        "id": "env_ppl",
        "problem_family": "language_modelling",
        "target_question": {"id": "q1", "statement": "留出集困惑度是否低于 3 nats/token？"},
        "requirements": [requirement],
        "predicate": predicate,
    }


def request(env, statistics):
    return {
        "schema": tool_schema_id("answerable_request"),
        "id": "req_ppl",
        "envelope": env,
        "evidence": {
            "schema": tool_schema_id("evidence_summary"),
            "id": "ev_1",
            "model": {"kind": "digest", "value": "sha256:probe0001"},
            "statistics": statistics,
        },
    }


def cases():
    """(名称, 期望判定, envelope, 证据读数)。"""
    return [
        ("answerable_by_compare", "answerable", envelope(PREDICATE), [READING]),
        ("insufficient_missing_evidence", "insufficient",
         envelope({"has": {"statistic": "ppl"}}), []),
        ("blocked_by_precision_unit", "insufficient",
         envelope(PREDICATE, precision={"value": 0.01, "unit": "bits_per_token"}), [READING]),
        ("undetermined_without_reading", "undetermined",
         envelope(PREDICATE), [dict(READING, value=None, uncertainty=None)]),
        ("invalid_predicate_reference", "invalid",
         envelope({"has": {"statistic": "not_declared"}}), [READING]),
    ]


def run(name, env, statistics, out_dir: Path):
    invocation = {
        "operation": "envelope.assess",
        "inputs": {"request": {"kind": "inline", "value": {
            "schema": tool_schema_id("answerable_request"), "value": request(env, statistics)}}},
    }
    invoke_path = out_dir / f"invoke_{name}.json"
    result_path = out_dir / f"assessment_{name}.json"
    invoke_path.write_text(json.dumps(invocation, ensure_ascii=False, indent=1), encoding="utf-8")
    if result_path.exists():
        result_path.unlink()
    proc = subprocess.run([str(BIN), "component", "invoke", str(invoke_path),
                           "--out", str(result_path)], capture_output=True, text=True)
    if not result_path.exists():
        sys.exit(f"[失败] {name} 没有产出结果文件：{proc.stderr.strip()[:300]}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    check = subprocess.run([str(BIN), "check", str(result_path), "--json"],
                           capture_output=True, text=True)
    report = json.loads(check.stdout) if check.stdout.strip() else {}
    return result, report


def main(argv=None) -> None:
    args = parse("envelope_probe", argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    for name, expected, env, statistics in cases():
        result, report = run(name, env, statistics, out_dir)
        value = result.get("output", {}).get("value", {})
        verdict = value.get("status")
        checks_ok = report.get("ok", False)
        failed_checks = [c["name"] for c in report.get("checks", []) if not c.get("ok")]
        reasons = [{"node": t.get("node"), "result": t.get("result"),
                    "detail": t.get("detail")} for t in value.get("predicate_trace", [])]
        lists = {k: value.get(k, []) for k in
                 ("satisfied", "missing", "blocked", "optional_missing", "optional_blocked")}
        print(f"--- {name}: 判定={verdict}（期望 {expected}） 三层闸 ok={checks_ok} "
              f"未过={failed_checks}")
        print(f"    清单={lists}")
        for reason in reasons:
            print(f"    谓词迹: {reason['node']} → {reason['result']}：{reason['detail']}")
        if verdict != expected:
            failures.append(f"{name}: 判定 {verdict}，期望 {expected}")
        if not checks_ok:
            failures.append(f"{name}: atlas check 未通过 {failed_checks}")
        if verdict in ("insufficient", "undetermined", "invalid") and not (
                reasons or lists["missing"] or lists["blocked"] or value.get("unresolved")):
            failures.append(f"{name}: 结论没有可读出处")

    print(f"\n[结论] 产物目录 {out_dir}")
    if failures:
        for line in failures:
            print(f"[不符] {line}")
        sys.exit(1)
    print(f"[通过] {len(cases())} 项判定与理由均如声明")
