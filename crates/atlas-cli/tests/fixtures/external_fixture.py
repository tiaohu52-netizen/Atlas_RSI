#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""external_fixture.py -- **测试用的外部 exec 后端**（不是 Atlas 身份的一部分）

作用：让 `atlas compute run --backend <id>` 的端到端测试有一个真实的
「另一个进程」可以对话。它遵守 exec 协议：

    stdin  ← 一条 `atlas.computation_dispatch/2` JSON
    stdout → 一条 `atlas.computation_result/2` JSON
    stderr ← 日志（不参与协议）

它**不实现通用求值器**：只认得两个夹具量 —— `corpus.line_count`（真的去数
输入文件的行）与 `probe.constant`（取节点 params.value）。别的节点一律如实回
`needs_backend`，不猜、不补 0。这与 Atlas 的纪律一致：算不了就写算不了。

为什么放在 `work/` 下：它是测试夹具，不是 Atlas 的组件；`work/` 是已被
`.gitignore` 忽略的临时区。测试会先检查它存在，缺了就明确失败，不会假装通过。

环境变量：
    ATLAS_FIXTURE_FORCE_LINES  覆盖行数（用于「内外不一致」的负例）
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

SCHEMA_RESULT = "atlas.computation_result/2"


def digest(payload: str) -> str:
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def raw_json_field(text: str, key: str) -> str:
    """Extract the exact JSON value bytes after `"key":` from a serialized packet."""
    marker = '"%s":' % key
    start = text.find(marker)
    if start < 0:
        return "{}"
    index = start + len(marker)
    while index < len(text) and text[index] in " \t\r\n":
        index += 1
    if index >= len(text) or text[index] not in "{[":
        return text[index:]
    opening = text[index]
    closing = "}" if opening == "{" else "]"
    depth = 0
    in_string = False
    escaped = False
    for position in range(index, len(text)):
        char = text[position]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return text[index : position + 1]
    return text[index:]


def output_record(
    declared: dict,
    computation_id: str,
    status: str,
    value,
    unit,
    level: str,
    reason,
) -> dict:
    """Build an OutputResult in the exact field order serde serializes."""
    record = {
        "id": declared["id"],
        "quantity": declared.get("quantity", ""),
        "pathway": declared.get("pathway", ""),
        "scope": declared.get("scope", "n/a"),
    }
    if unit is not None:
        record["unit"] = unit
    record["estimator"] = declared.get("estimator", "")
    for key in ("model", "corpus", "condition", "variable", "task", "frame"):
        if declared.get(key) is not None:
            record[key] = declared[key]
    record["level"] = level
    derivation = {
        "value": value if status == "ok" else None,
        "method": "fixture.external",
        "inputs": [],
        "provenance": {
            "computation": computation_id,
            "node": declared.get("node", ""),
            "port": declared.get("port", ""),
            "evaluator": "work.external_fixture",
        },
        "claim_boundary": {
            "level": level,
            "statement": "fixture external backend returns only measured fixture values",
        },
    }
    if status != "ok":
        derivation.pop("value")
    record["derivation"] = derivation
    record["status"] = status
    if status == "ok":
        record["value"] = value
    record["kind"] = "point"
    if status != "ok":
        record["reason"] = reason or status
    record["meta"] = {}
    return record


def count_lines(uri: str) -> int:
    forced = os.environ.get("ATLAS_FIXTURE_FORCE_LINES")
    if forced is not None and forced.strip() != "":
        return int(forced)
    with open(uri, encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def resolve_node(node: dict, dispatch: dict) -> tuple:
    """返回 (status, value, unit, reason)。"""
    op = node.get("op", "")
    params = node.get("params") or {}
    if op == "corpus.line_count":
        inputs = {item["id"]: item for item in dispatch["computation"].get("inputs", [])}
        arg = (node.get("args") or [{}])[0]
        uri = (inputs.get(arg.get("input", "")) or {}).get("uri")
        if not uri:
            return ("missing", None, None, "计算包没有给出语料 uri")
        try:
            return ("ok", count_lines(uri), "count", None)
        except OSError as exc:
            return ("error", None, None, "读语料失败：%s" % exc)
    if op in ("corpus.utf8_chars", "corpus.distinct_lines"):
        inputs = {item["id"]: item for item in dispatch["computation"].get("inputs", [])}
        arg = (node.get("args") or [{}])[0]
        uri = (inputs.get(arg.get("input", "")) or {}).get("uri")
        if not uri:
            return ("missing", None, None, "计算包没有给出语料 uri")
        try:
            text = open(uri, encoding="utf-8").read()
            if op == "corpus.utf8_chars":
                return ("ok", len(text), "count", None)
            lines = text.split("\n")
            if lines and lines[-1] == "":
                lines.pop()
            return ("ok", len(set(lines)), "count", None)
        except OSError as exc:
            return ("error", None, None, "读语料失败：%s" % exc)
        except UnicodeDecodeError as exc:
            return ("error", None, None, "语料不是合法 UTF-8：%s" % exc)
    if op == "probe.constant":
        value = params.get("value")
        if value is None:
            return ("missing", None, None, "节点没有 params.value")
        return ("ok", value, "nat", None)
    return ("needs_backend", None, None, "夹具不实现 op %r" % op)


def main() -> int:
    # exec 协议是 UTF-8 字节流：stdio 编码由协议决定，不随 Windows 本地码页变
    # （否则中文请求在 cp936 下会解出代理字符，哈希与 JSON 都对不上）。
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    raw = sys.stdin.read()
    try:
        dispatch = json.loads(raw)
    except json.JSONDecodeError as exc:
        # 协议破在入口：报错也是数据，走 stdout 的 error 形状。
        json.dump(
            {"error": {"type": "ValueError", "message": "stdin 不是 JSON：%s" % exc}},
            sys.stdout,
            ensure_ascii=False,
        )
        return 2

    computation = dispatch.get("computation") or {}
    nodes = {node["id"]: node for node in computation.get("nodes", [])}
    outputs = []
    counts = {"ok": 0, "missing": 0, "needs_backend": 0, "error": 0}
    for declared in computation.get("outputs", []):
        node = nodes.get(declared.get("node", ""))
        if node is None:
            status, value, unit, reason = (
                "error", None, None, "输出引用了不存在的节点 %r" % declared.get("node"),
            )
        else:
            status, value, unit, reason = resolve_node(node, dispatch)
        counts[status] = counts.get(status, 0) + 1
        level = node.get("level", "unknown") if node else "unknown"
        outputs.append(
            output_record(
                declared,
                computation.get("id", ""),
                status,
                value,
                unit or declared.get("unit"),
                level,
                reason,
            )
        )

    if counts.get("error"):
        status = "error"
    elif counts.get("ok") and any(
        counts.get(key) for key in ("missing", "needs_backend", "undetermined")
    ):
        status = "partial"
    elif counts.get("ok"):
        status = "ok"
    elif counts.get("needs_backend"):
        status = "needs_backend"
    else:
        status = "missing"

    request_body = raw.rstrip("\r\n")
    receipt = {
        "backend": os.environ.get("ATLAS_EXTERNAL_BACKEND", ""),
        "request_digest": digest(request_body),
        "computation": computation.get("id", ""),
        "inputs_digest": digest(raw_json_field(request_body, "resolved")),
        "outputs_digest": digest(
            json.dumps(outputs, ensure_ascii=False, separators=(",", ":"))
        ),
        "attempt": "fixture-dispatch-1",
        "independent": True,
        "meta": {},
    }
    json.dump(
        {
            "schema": SCHEMA_RESULT,
            "computation": computation.get("id", ""),
            "status": status,
            "outputs": outputs,
            "provenance": {
                "evaluator": "work.external_fixture",
                "receipt": receipt,
            },
            "meta": {"fixture": True},
        },
        sys.stdout,
        ensure_ascii=False,
    )
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())