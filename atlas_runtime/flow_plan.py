"""atlas_runtime.flow_plan —— 作业计划的读取、结构检查与 Rust validator 调用。

从 `flow.py` 拆出来（PY-10：单文件 ≤800 行；`flow.py` 是登记在案的巨石，只能减不能加）。
这一层职责是一个整体：计划文件 ⇒ 结构自检 ⇒ 交给唯一 `atlas` 二进制的 `flow validate`
⇒ 带 receipt 的裁定。执行器 `flow.Executor` 不在这里，它只消费本层的裁定。

异常也放本层：`FlowError` 是计划/输入/求值共同的基础，`PlanRejected` 只在 Rust
validator 拒绝时抛出并原样带上 receipt，`MissingInput` 表示上游端口没执行。
计划 id 不在这里自定版本——`artifact_id("plan", 1)` 查 Rust 导出的版本表（PY-7）。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from typing import Any, Optional

from .contract.generated import artifact_id
from .paths import native_executable

# 项目根由模块位置决定：`schemas/` 与 `target/debug/atlas` 都在仓库里。
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCHEMA_PLAN = artifact_id("plan", 1)
DEFAULT_BIN = native_executable()
VALID_STATUS = "valid"

# --------------------------------------------------------------------- 异常
class FlowError(RuntimeError):
    """执行器错误（计划/输入/求值）。"""


class PlanRejected(FlowError):
    """Rust validator 拒绝计划（带原样 receipt）。"""

    def __init__(self, message: str, receipt: Optional[dict] = None,
                 returncode: Optional[int] = None,
                 stdout: str = "", stderr: str = ""):
        super().__init__(message)
        self.receipt = receipt
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class MissingInput(FlowError):
    """上游节点未执行 / 端口不存在 ⇒ 本节点跳过（不是执行失败）。"""


# --------------------------------------------------------------------- 计划
def load_plan(path: str) -> dict:
    """读取并做结构性检查（schema 的最终裁定仍归 Rust validator）。"""
    with open(path, encoding="utf-8") as fh:
        plan = json.load(fh)
    if not isinstance(plan, dict):
        raise FlowError("计划必须是 JSON object，得到 %s" % type(plan).__name__)
    if plan.get("schema") != SCHEMA_PLAN:
        raise FlowError("计划 schema 不匹配：%r（要求 %r）"
                        % (plan.get("schema"), SCHEMA_PLAN))
    meta = plan.get("meta")
    nodes = plan.get("nodes")
    if not isinstance(meta, dict):
        raise FlowError("计划缺 meta")
    if not isinstance(nodes, list) or not nodes:
        raise FlowError("计划 nodes 必须是非空数组")
    required = ("id", "op", "params", "inputs", "outputs", "cost", "status")
    seen = set()
    for i, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise FlowError("nodes[%d] 不是 object" % i)
        missing = [k for k in required if k not in node]
        if missing:
            raise FlowError("nodes[%d] 缺字段：%s" % (i, ", ".join(missing)))
        nid = node["id"]
        if nid in seen:
            raise FlowError("节点 id 重复：%r" % (nid,))
        seen.add(nid)
    return plan


def validate_plan_schema(plan: dict, schema_path: Optional[str] = None) -> None:
    """按调用方给出的共享 JSON Schema 校验；Rust validator 仍是执行权威。"""
    from jsonschema import Draft202012Validator

    schema_path = schema_path or os.path.join(ROOT, "schemas",
                                              "atlas.plan.schema.json")
    with open(schema_path, encoding="utf-8") as fh:
        schema = json.load(fh)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(plan)


def plan_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------- Rust 校验
def _extract_json(text: str) -> Optional[dict]:
    """从 stdout/stderr 里取第一个可解析的 JSON object（validator 可能夹日志）。"""
    if not text:
        return None
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = s.find("{")
    while start != -1:
        end = s.rfind("}")
        while end > start:
            try:
                obj = json.loads(s[start:end + 1])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                end = s.rfind("}", 0, end)
        start = s.find("{", start + 1)
    for line in s.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return None


def _receipt_status(receipt: Any) -> Optional[str]:
    """兼容 receipt 的 status 可能嵌在 result/plan 下。"""
    if not isinstance(receipt, dict):
        return None
    for key in ("status", "verdict", "result", "outcome"):
        v = receipt.get(key)
        if isinstance(v, str):
            return v.strip().lower()
        if isinstance(v, dict):
            got = _receipt_status(v)
            if got:
                return got
    return None


def ensure_flow_binary(bin_path: str = DEFAULT_BIN, attempts: int = 3,
                       retry_delay: float = 3.0) -> str:
    """定位（必要时构建）`atlas`；并发实现未完成时重试几次。"""
    path = bin_path if os.path.isabs(bin_path) else os.path.join(ROOT, bin_path)
    if os.path.isfile(path) and os.access(path, os.X_OK):
        return path
    last: Optional[subprocess.CompletedProcess] = None
    for attempt in range(attempts):
        proc = subprocess.run(
            ["cargo", "build", "-p", "atlas-cli", "--locked"],
            cwd=ROOT, stdin=subprocess.PIPE, capture_output=True, text=True)
        last = proc
        if proc.returncode == 0 and os.path.isfile(path):
            return path
        if attempt + 1 < attempts:
            time.sleep(retry_delay)
    assert last is not None
    raise FlowError(
        "无法构建 atlas（cargo build -p atlas-cli --locked，rc=%d）。\n"
        "stdout:\n%s\nstderr:\n%s"
        % (last.returncode, (last.stdout or "")[-4000:],
           (last.stderr or "")[-4000:]))


def validate_plan_with_rust(plan_path: str, bin_path: str = DEFAULT_BIN) -> dict:
    """调用 Rust validator；非零退出或 status != 'valid' ⇒ 带 receipt 中止。"""
    plan_path = os.path.abspath(plan_path)
    binp = ensure_flow_binary(bin_path)
    proc = subprocess.run([binp, "flow", "validate", "--plan", plan_path],
                          cwd=ROOT, capture_output=True, text=True, timeout=300)
    receipt = _extract_json(proc.stdout)
    if receipt is None:
        receipt = _extract_json(proc.stderr)
    if proc.returncode != 0:
        detail = (json.dumps(receipt, ensure_ascii=False, indent=1)
                  if receipt is not None
                  else (proc.stdout + "\n" + proc.stderr).strip())
        raise PlanRejected(
            "atlas flow validate 拒绝计划（rc=%d）：\n%s"
            % (proc.returncode, detail or "<无输出>"),
            receipt=receipt, returncode=proc.returncode,
            stdout=proc.stdout, stderr=proc.stderr)
    if receipt is None:
        raise FlowError(
            "atlas flow validate 退出 0 但没有可解析的 receipt。\n"
            "stdout:\n%s\nstderr:\n%s"
            % ((proc.stdout or "")[-4000:], (proc.stderr or "")[-4000:]))
    status = _receipt_status(receipt)
    if status != VALID_STATUS:
        raise PlanRejected(
            "atlas flow receipt status=%r（执行要求 %r）。receipt:\n%s"
            % (status, VALID_STATUS,
               json.dumps(receipt, ensure_ascii=False, indent=1)),
            receipt=receipt, returncode=proc.returncode,
            stdout=proc.stdout, stderr=proc.stderr)
    declared = receipt.get("plan_sha256")
    if isinstance(declared, str):
        actual = plan_sha256(plan_path)
        if declared != actual:
            raise FlowError("validator receipt 的 plan_sha256=%r 与实际 %r 不一致"
                            % (declared, actual))
    return receipt
