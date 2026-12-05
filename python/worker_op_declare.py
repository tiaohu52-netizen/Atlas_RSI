"""worker_op_declare -- ``op=declare``：模型自述（全部是**数得出来的事实**，L1）。

**为什么只把「数得出来的东西」做成 bundle**：协议的值只有 f32/f64/i64，
文本（模型名、角色表）塞不进值里 ⇒ 放进 meta（meta 是自由 JSON）。
参数量 / 模块数 / 层数 / 词表大小都是**计数**（PY-1 明确把计数列为可交出的 L1），
这里不做任何派生：不折算比例、不算密度（那些是 IR 上的 ratio）。

字段名一律从模型自述的键里读（不写死 ``n_layers`` 这类名字 ⇒ 换家族键名变了也不失联）。
"""
from __future__ import annotations

from typing import Any, Dict, List

from atlas_runtime.contract.generated import artifact_id
from worker_contracts import typed_output
from worker_inputs import reject_unsupported_primitives
from worker_protocol import now, plain_bundle
from worker_receipts import ExecutionCost

#: 声明里的数值都是整数计数 ⇒ 收据的 dtype 说的是**读数**类型，不是模型权重类型。
_READING_DTYPE = "int64"
operation_description = "读出模型自述的整数字段（参数量、层数、词表等）与角色计数，作为 L1 计数事实交出。"
operation_when_not = "它只交计数、不做派生比例或折算；适配器没有类型化的 model manifest 时会报 needs_backend，模型自述里没有可编码量时直接报错。"

operation_effect = "read"
operation_required = ["model"]
_MODEL_MANIFEST_SCHEMA = artifact_id("model_manifest", 1)
operation_ports = {"inputs": {}, "output": _MODEL_MANIFEST_SCHEMA}
operation_goals = [
   "读出模型自述的计数事实与 manifest", "模型自述声明", "declare the model manifest with countable facts",
   "read model self description counts as L1 facts", "模型自述计数"]
operation_request = {"output_contract": _MODEL_MANIFEST_SCHEMA}


def _numeric_facets(source: Dict[str, Any]) -> Dict[str, int]:
    """把声明里**整数**的键挑出来（计数字段）；不给缺失补 0（PY-6）。"""
    out: Dict[str, int] = {}
    for key, value in (source or {}).items():
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        out[str(key)] = int(value)
    return out


def op_declare(session: Any, req: Dict[str, Any]) -> List[Dict[str, Any]]:
    """PROTOCOL §1.1 的 declare ⇒ 计数 bundle + done（带收据）。"""
    reject_unsupported_primitives(req)
    spec = str(req.get("model") or "")
    if not spec:
        raise ValueError("请求缺 model")
    output = typed_output(req, None, _MODEL_MANIFEST_SCHEMA) if "output_contract" in req else None
    loaded = session.load(spec)
    man = loaded.manifest or {}
    if output is not None:
        if man.get("schema") != _MODEL_MANIFEST_SCHEMA:
            raise NotImplementedError("needs_backend: this model adapter has no typed model manifest")
        output["value"] = man
    roles = man.get("roles") or {}
    role_names = sorted(roles)
    # 自述摘要：只收 JSON 可编码的键；不在此维护字段名单（键名跟着模型自述走）。
    summary = {str(k): v for k, v in man.items()
               if v is None or isinstance(v, (int, float, str, bool, list, dict))}
    prov = {"artifact": str(req.get("model") or spec), "script": session.script_line(req),
            "model_hash": str(man.get("weight_hash") or ""),
            "snapshot_id": session.args.snapshot_id, "created": now()}
    cost = ExecutionCost(device=session.device, dtype=_READING_DTYPE,
                         seed=None, model_digest=str(man.get("weight_hash") or ""),
                         ir_docs=[], ir_root_dir=str(req.get("ir_root") or ""))
    if "readout" in req:
        from atlas_runtime.output_head import observe
        summary["output_head_observation"] = observe(loaded.model, man, req["readout"], session.device)
        cost.counted_forward()
    receipt = cost.receipt(extra={"op": "declare", "rewrites": "none"})

    out: List[Dict[str, Any]] = []
    for key in sorted(_numeric_facets(man)):
        out.append({"bundle": plain_bundle("declare.%s" % key, float(man[key]), kind="scalar",
                                           unit="count", level="l1",
                                           meta={"declaration": summary},
                                           provenance=prov, receipt=receipt)})
    for key in sorted(_numeric_facets(man.get("config") or {})):
        out.append({"bundle": plain_bundle("declare.config.%s" % key,
                                           float((man.get("config") or {})[key]),
                                           kind="scalar", unit="count", level="l1",
                                           meta={"declaration": summary,
                                                 "source": "manifest.config"},
                                           provenance=prov, receipt=receipt)})
    if role_names:
        out.append({"bundle": plain_bundle(
            "declare.role_count", [float(len(roles[r])) for r in role_names],
            kind="vector", unit="count",
            axes={"role": {"name": "role", "labels": list(role_names)}},
            meta={"declaration": summary}, provenance=prov, level="l1", receipt=receipt)})
        role_params = man.get("role_params")
        if isinstance(role_params, dict) and all(role_params.get(r) is not None for r in role_names):
            out.append({"bundle": plain_bundle(
                "declare.role_params", [float(role_params[r]) for r in role_names],
                kind="vector", unit="count",
                axes={"role": {"name": "role", "labels": list(role_names)}},
                meta={"declaration": summary}, provenance=prov, level="l1", receipt=receipt)})
    if not out:
        raise ValueError("模型 %r 的声明里没有可编码的量" % spec)
    receipt_done = cost.receipt()
    out.append({"done": {"n_rows": 0, "n_skipped": 0, "n_errors": 0,
                         "elapsed_sec": round(receipt_done["elapsed_sec"], 3),
                         "peak_alloc_gib": receipt_done["peak_alloc_gib"],
                         "ir_digest": receipt_done["ir_digest"],
                         "ir_missing": receipt_done["ir_missing"],
                         "model_digest": receipt_done["model_digest"],
                         "device": receipt_done["device"], "dtype": receipt_done["dtype"],
                         "seed": receipt_done["seed"], "hits": receipt_done["hits"],
                         "n_forward": receipt_done["n_forward"], "level": "l1"}})
    if output is not None:
        out[-1]["done"]["output"] = output
    return out

# --------------------------------------------------------------------------- 诊断（归这条 op 自己）
def hint_of(req: Dict[str, Any]) -> str:
    return "检查 model spec 能不能装载（适配器注册表里有没有认它的家族）"
