#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""shard_fixture.py -- **测试用的分片 exec 后端**（不是 Atlas 身份的一部分）

作用：让 `atlas compute run --backend id1,id2` 的端到端测试有真实的
「另一个进程」可以对话。它遵守分片协议：

    stdin  <- 一条 `atlas.computation_shard/1` JSON
    stdout -> 一条 `atlas.computation_result/2` JSON
    stderr <- 日志（不参与协议）

它**不实现求值器**：只按分片包里的子输出声明逐条回一个固定值，用来证明
Atlas 真的把「这一片」切出来交给了对的进程。需要算真实数字的测试用
`external_fixture.py`，不要把这个夹具当成通用后端。

环境变量：
    ATLAS_SHARD_OMIT   逗号分隔的输出 id：故意省略，用来测「片缺输出 → 整包 error」
    ATLAS_SHARD_VALUE  覆盖所有 ok 输出的数值（默认按单位取 7 / 1.5）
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


def output_record(declared: dict, computation_id: str, value: float) -> dict:
    """Build an OutputResult in the exact field order serde serializes."""
    record = {
        "id": declared["id"],
        "quantity": declared.get("quantity", ""),
        "pathway": declared.get("pathway", ""),
        "scope": declared.get("scope", "n/a"),
    }
    if declared.get("unit") is not None:
        record["unit"] = declared["unit"]
    record["estimator"] = declared.get("estimator", "")
    for key in ("model", "corpus", "condition", "variable", "task", "frame"):
        if declared.get(key) is not None:
            record[key] = declared[key]
    record["level"] = "L1"
    if declared.get("reference") is not None:
        record["reference"] = declared["reference"]
    if declared.get("uncertainty") is not None:
        record["uncertainty"] = declared["uncertainty"]
    derivation = {
        "value": value,
        "method": "fixture.shard",
        "inputs": [],
    }
    if declared.get("reference") is not None:
        derivation["reference"] = declared["reference"]
    if declared.get("uncertainty") is not None:
        derivation["uncertainty"] = declared["uncertainty"]
    derivation["provenance"] = {
        "computation": computation_id,
        "node": declared.get("node", ""),
        "port": declared.get("port", ""),
        "evaluator": "work.shard_fixture",
    }
    derivation["claim_boundary"] = {
        "level": "L1",
        "statement": "fixture shard returns a fixed value for wiring tests only",
    }
    record["derivation"] = derivation
    record["status"] = "ok"
    record["value"] = value
    record["kind"] = "point"
    record["meta"] = {}
    return record


def value_for(declared: dict) -> float:
    forced = os.environ.get("ATLAS_SHARD_VALUE")
    if forced is not None and forced.strip() != "":
        return float(forced)
    return 1.5 if declared.get("unit") == "nat" else 7.0


def main() -> int:
    # exec 协议是 UTF-8 字节流：stdio 编码由协议决定，不随 Windows 本地码页变。
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    marker = os.environ.get("ATLAS_SHARD_MARKER")
    if marker:
        with open(marker, "w", encoding="utf-8") as stream:
            stream.write("started")
    raw = sys.stdin.read()
    try:
        packet = json.loads(raw)
    except json.JSONDecodeError as exc:
        json.dump(
            {"error": {"type": "ValueError", "message": "stdin 不是 JSON：%s" % exc}},
            sys.stdout,
            ensure_ascii=False,
        )
        return 2

    omitted = {
        item.strip()
        for item in (os.environ.get("ATLAS_SHARD_OMIT") or "").split(",")
        if item.strip()
    }
    computation = packet.get("computation") or {}
    # 分片包带顶层 `outputs`（子输出声明）；整包派发没有，就按完整计算包的
    # 输出登记来回 —— 单后端路径与分片路径共用同一个执行器。
    if "outputs" in packet:
        declarations = packet.get("outputs") or []
    else:
        declarations = computation.get("outputs") or []
    outputs = []
    for declared in declarations:
        if declared.get("id") in omitted:
            continue
        outputs.append(
            output_record(declared, computation.get("id", ""), value_for(declared))
        )

    status = "ok" if outputs else "missing"
    shard_id = packet.get("shard", {}).get("id", "")
    resolved_key = "resolved_inputs" if shard_id else "resolved"
    request_body = raw.rstrip("\r\n")
    outputs_body = json.dumps(outputs, ensure_ascii=False, separators=(",", ":"))
    receipt = {
        "backend": os.environ.get("ATLAS_SHARD_BACKEND", ""),
        "request_digest": digest(request_body),
        "computation": computation.get("id", ""),
        "inputs_digest": digest(raw_json_field(request_body, resolved_key)),
        "outputs_digest": digest(outputs_body),
        "attempt": "fixture-%s-1" % (shard_id or "dispatch"),
        "independent": True,
        "meta": {},
    }
    if shard_id:
        receipt["shard"] = shard_id
    json.dump(
        {
            "schema": SCHEMA_RESULT,
            "computation": computation.get("id", ""),
            "status": status,
            "outputs": outputs,
            "provenance": {"evaluator": "work.shard_fixture", "receipt": receipt},
            "meta": {"fixture": True, "shard": shard_id or None},
        },
        sys.stdout,
        ensure_ascii=False,
    )
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
