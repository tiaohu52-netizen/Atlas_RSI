"""worker_op_measurement -- one model extraction, many consumers.

``op=measurement`` with ``mode=capture`` loads the model once, runs one
``capture_taps.run_capture`` pass, and writes an ``atlas.measurement_session/1``
manifest next to the retained tap payloads. Consumers run outside this op and
receive artifact references; they never load the model again.

The op deliberately does not execute consumers or derive L2 values. Derived
quantities remain the job of Rust formulas / catalog operations.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, List

from worker_contracts import required_port
from worker_inputs import optional_int, reject_unsupported_primitives
from worker_receipts import ExecutionCost
from atlas_runtime.contract.generated import schema_id

SCHEMA_SESSION = schema_id("measurement_session")
operation_description = "一次模型抽取写出 atlas.measurement_session/1 清单与保留的抽头载荷，供多个消费方离线复用（不做派生量）。"
operation_when_not = "目前只接受 mode=capture 且 input_ids 必须显式非空；同一上下文只允许一次前向，重用同一 session-id 会报错而不是覆盖旧读数；抽头缺失只记 missing 计入 n_skipped 不补零，全缺时状态为 error。"

operation_effect = "write"
operation_ports = {
    "inputs": {"capture": required_port("capture_taps")},
    "output": SCHEMA_SESSION,
}
operation_goals = [
   "一次模型抽取供多个消费方复用", "测量会话清单与抽头载荷", "capture one measurement session for many consumers",
   "measurement session manifest with retained tap payloads", "测量会话与抽头载荷"]
operation_required = ["model", "input_ids"]


def _optional_str(value: Any, where: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError("%s must be a string, got %r" % (where, type(value).__name__))
    return value


def _digest_json(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _default_session_id(spec: str, framing: Dict[str, Any], expected_state: Dict[str, Any],
                        declaration: Any) -> str:
    """Stable default session id: `measurement-` + the capture-context digest body."""
    body = _digest_json({"spec": spec, **framing, **expected_state,
                         "capture": declaration}).split(":", 1)[-1]
    return "measurement-" + body


def _jsonable(value: Any) -> Any:
    """Summary values are already JSON-shaped numbers/lists; reject the rest."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    raise TypeError("summary value is not JSON-serializable: %r" % (type(value).__name__,))


_ATLAS_DTYPE = {
    # torch / numpy dtype 名 → Atlas 开放词表的规范名（宽度已知，可被 store 解码）。
    "float32": "f32",
    "float64": "f64",
    "int64": "i64",
    "int32": "i32",
    "uint8": "u8",
    "float16": "f16",
    "bfloat16": "bf16",
}


def _artifact(tap_result: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    digest = tap_result.get("digest")
    payload_path = None
    if digest:
        candidate = os.path.join(out_dir, str(digest).split(":", 1)[-1] + ".bin")
        if os.path.isfile(candidate):
            payload_path = os.path.abspath(candidate)
    summary = {
        str(key): _jsonable(value)
        for key, value in (tap_result.get("summary") or {}).items()
    }
    artifact = {
        "id": str(tap_result.get("tap")),
        "tap": str(tap_result.get("tap")),
        "status": str(tap_result.get("status")),
        "dtype": str(tap_result.get("dtype") or ""),
        "shape": [int(value) for value in (tap_result.get("shape") or [])],
        "summary": summary,
        "meta": {
            str(key): _jsonable(value)
            for key, value in (tap_result.get("meta") or {}).items()
        },
    }
    artifact["meta"]["frame"] = str(tap_result.get("frame") or "output")
    if digest:
        artifact["digest"] = str(digest)
    if payload_path:
        artifact["payload_path"] = payload_path
    # R11 张量通道：载荷进了 atlas-store 布局时，把取回所需的三件事实
    # （store 根 / store_layout 声明 / Atlas dtype 名）写进 artifact，
    # IR 文档按 tensor.source + digest + meta.store_layout 即可真读求值。
    store_root = tap_result.get("store")
    if store_root and digest:
        hex_digest = str(digest).split(":", 1)[-1]
        store_file = os.path.join(
            str(store_root), "objects", hex_digest[:2], hex_digest)
        if os.path.isfile(store_file):
            artifact["store"] = os.path.abspath(str(store_root))
            artifact["meta"]["store_layout"] = True
            artifact["meta"]["atlas_dtype"] = _ATLAS_DTYPE.get(
                artifact["dtype"], artifact["dtype"])
    if isinstance(tap_result.get("payload"), dict):
        artifact["meta"]["payload"] = _jsonable(tap_result["payload"])
    return artifact


def op_measurement(session: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    reject_unsupported_primitives(req)
    mode = str(req.get("mode") or "capture")
    if mode != "capture":
        raise ValueError("op=measurement 目前只接受 mode=capture，收到 %r" % (mode,))
    spec = str(req.get("model") or "")
    if not spec:
        raise ValueError("请求缺 model")
    ids = req.get("input_ids")
    if not isinstance(ids, list) or not ids:
        raise ValueError("measurement.capture 需要显式 input_ids（非空数组）")
    if "forward_context" in req:
        if any(type(item) is not int or item < 0 for item in ids):
            raise ValueError("framed capture needs explicit nonnegative integer token IDs")
        if "attention_mask" in req or "position_ids" in req:
            raise ValueError("set input framing inside forward_context, not top-level")
    input_ids = [int(item) for item in ids]
    out_dir = _optional_str(req.get("out"), "out")
    if not out_dir:
        out_dir = tempfile.mkdtemp(prefix="atlas_measurement_")
    os.makedirs(out_dir, exist_ok=True)

    from atlas_runtime import capture_taps

    declaration = capture_taps.load_declaration(req.get("capture") or req.get("declaration"))
    framing = {"input_ids": input_ids}
    if "forward_context" in req:
        framing["forward_context"] = req["forward_context"]
    expected_state = {k: req[k] for k in ("expected_model_digest", "expected_config_digest") if k in req}
    session_id = _optional_str(req.get("session_id"), "session_id") or _default_session_id(
        spec, framing, expected_state, declaration)
    session_path = os.path.join(out_dir, "session.json")
    if os.path.isfile(session_path):
        with open(session_path, encoding="utf-8") as handle:
            existing = json.load(handle)
        # `forwards` 缺失或不可解析时**不能折成 0**：不知道有没有前向过，就不能覆盖旧读数。
        raw_forwards = existing.get("forwards")
        try:
            prior_forwards = int(raw_forwards)
        except (TypeError, ValueError):
            raise RuntimeError(
                "session %r 的 forwards 无法判定（值 %r）；不补 0、不覆盖旧读数，"
                "请换新的 --dir/--session-id" % (existing.get("id", "?"), raw_forwards))
        if prior_forwards > 0:
            raise RuntimeError(
                "session %r 已经提取过（forwards=%s）；一份上下文只允许一次前向，"
                "请换新的 --dir/--session-id，而不是覆盖旧读数"
                % (existing.get("id", "?"), prior_forwards))
    loaded = session.load(spec)
    model = getattr(loaded, "model", None)
    if model is None:
        raise ValueError("适配器没有返回模型：%s" % spec)
    manifest = getattr(loaded, "manifest", {}) or {}
    meta = getattr(loaded, "meta", {}) or {}
    state = (meta.get("foundry") or {}).get("specimen_state") or {}
    if ("expected_model_digest" in req and req["expected_model_digest"] != manifest.get("weight_hash")
            or "expected_config_digest" in req and req["expected_config_digest"] != state.get("config_digest")):
        raise ValueError("loaded snapshot differs from the requested model/config digest")
    device = str(req.get("device") or session.device or "cpu")
    if "forward_context" in req and device != str(session.device):
        raise ValueError("framed measurement device must match the worker's actual device")
    seed = optional_int(req.get("seed"), "seed")
    cost = ExecutionCost(device=device, dtype=str(manifest.get("dtype") or ""),
                         seed=seed, model_digest=str(manifest.get("weight_hash") or ""),
                         ir_docs=[], ir_root_dir=str(req.get("ir_root") or ""))

    store_root = _optional_str(req.get("store"), "store")
    context_facts = None
    if "forward_context" in req:
        from atlas_runtime.capture_context import framed_extract
        results, observe, context_facts = framed_extract(
            model, req, input_ids, declaration, out_dir, device, store_root)
        cost.counted_forward(context_facts["n_forward"])
    else:
        results, observe = capture_taps.run_capture(
            model, declaration, input_ids, out=out_dir, device=device, store=store_root)
        cost.counted_forward(1)

    artifacts = [_artifact(result, out_dir) for result in results]
    observed = [item for item in artifacts if item["status"] == "observed"]
    status = "ready" if len(observed) == len(artifacts) and artifacts else (
        "partial" if observed else "error"
    )
    session_meta = {
        "capture": declaration,
        "session_dir": os.path.abspath(out_dir),
        "synthetic": bool(meta.get("synthetic") or manifest.get("synthetic")),
    }
    # 虚构模型必须带着出处进会话，不能只留一个 synthetic=true。
    if meta.get("fictional") or manifest.get("fictional"):
        session_meta["fictional"] = True
    if meta.get("foundry"):
        session_meta["foundry"] = meta["foundry"]
    if context_facts is not None:
        session_meta["forward_context"] = context_facts
    document = {
        "schema": SCHEMA_SESSION,
        "id": session_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": {
            "model": spec,
            "adapter": str(meta.get("adapter") or ""),
            "fingerprint": str(manifest.get("weight_hash") or ""),
        },
        "spec": spec,
        "adapter": str(meta.get("adapter") or ""),
        "input_ids": input_ids,
        "input_digest": _digest_json(framing),
        "capture_digest": _digest_json(declaration),
        "device": device,
        "dtype": str(manifest.get("dtype") or ""),
        "forwards": cost.n_forward,
        "kind": "cached_prefix" if context_facts and context_facts["cached_prefix_length"] else "forward",
        "status": status,
        "artifacts": artifacts,
        "meta": session_meta,
    }
    if seed is not None:
        document["seed"] = seed
    with open(session_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, ensure_ascii=False, indent=1)

    rows: List[Dict[str, Any]] = list(observe)
    rows.append({"observe": {
        "node": "measurement.session",
        "status": "ok" if status != "error" else "error",
        "value": session_id,
        "unit": "id",
        "sample_count": len(artifacts),
    }})
    receipt = cost.receipt(extra={"op": "measurement", "session": session_id,
                                  "session_path": session_path})
    rows.append({"done": {
        "n_rows": len(artifacts),
        "n_skipped": sum(1 for item in artifacts if item["status"] == "missing"),
        "n_errors": sum(1 for item in artifacts if item["status"] == "error"),
        "elapsed_sec": round(receipt["elapsed_sec"], 3),
        "peak_alloc_gib": receipt["peak_alloc_gib"],
        "device": receipt["device"],
        "dtype": receipt["dtype"],
        "seed": receipt["seed"],
        "model_digest": receipt["model_digest"],
        "ir_digest": receipt["ir_digest"],
        "ir_missing": receipt["ir_missing"],
        "hits": {},
        "n_forward": receipt["n_forward"],
        "level": "l1",
        "operation": "measurement.capture",
        "session": session_id,
        "session_path": session_path,
        "output": {"schema": SCHEMA_SESSION, "value": document},
    }})
    return rows


def hint_of(req: Dict[str, Any]) -> str:
    return ("检查 capture 是否是 atlas.capture.taps/1、input_ids 是否显式、out 是否可写；"
            "消费阶段请用 atlas measurement run --session ...，不要重复调用模型")
