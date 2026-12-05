"""Make decisions from observed prefixes and apply or restore the physical direction before the next score."""
from worker_contracts import typed_output
from worker_op_prefix_selection import SELECTION_SCHEMA
from worker_protocol import schema_id

PROGRAM_SCHEMA = schema_id("prefix_program_result")
operation_description = "按已观测前缀做决策，并在下一次打分前施加或恢复冻结的物理方向，逐步推进前缀程序。"
operation_when_not = "带类型化 selection 的请求会校验基座摘要、候选摘要与策略摘要，不一致就报错；它需要独占模型工作区并会真的施加或恢复改写，只要位置损失不要决策时用 prefix_effects。"

operation_effect = "mutate"
operation_ports = {
    "inputs": {"selection": {"schema": SELECTION_SCHEMA, "required": True}},
    "output": PROGRAM_SCHEMA,
}
operation_goals = [
   "按已观测前缀决策并在下次打分前施加或恢复物理方向", "前缀程序执行", "decide from observed prefixes and apply the physical direction",
   "prefix program with temporary weight edits", "前缀决策与物理方向"]
operation_request = {"output_contract": PROGRAM_SCHEMA}
operation_required = ["model", "edit", "steps", "fingerprint_chunk_bytes", "tile_elements"]
operation_port_gap = "Applies temporary physical edits in a dedicated Worker. Legacy requests may supply an explicit policy."


def _bind_selection(req):
    from atlas_runtime.cooperative_lineage import digest

    if "selection" not in req:
        if "output_contract" in req:
            raise ValueError("a typed program requires the frozen prefix selection")
        return req
    selection = req["selection"]
    if "policy" in req or not isinstance(selection, dict):
        raise ValueError("supply the frozen prefix selection or an explicit policy")
    if selection.get("schema", SELECTION_SCHEMA) != SELECTION_SCHEMA:
        raise ValueError("expected a prefix selection")
    for field in ("expected_base_digest", "expected_candidate_sha256"):
        if selection.get(field) != req["edit"][field]:
            raise ValueError(f"the frozen prefix selection has a different {field}")
    policy = selection["policy"]
    if digest(policy) != selection.get("policy_sha256"):
        raise ValueError("the prefix policy differs from the frozen selection")
    return {**req, "policy": policy}


def op_prefix_program(worker,req):
    from atlas_runtime.prefix_program import execute
    from atlas_runtime.parameter_edit import ParameterEditRestoreError
    output = typed_output(req, None, PROGRAM_SCHEMA)
    if getattr(worker,"_live_generation",None) is not None:raise ValueError("use a standalone model workspace")
    req = _bind_selection(req)
    try:r=execute(worker.load(req["model"]),req,worker.device)
    except ParameterEditRestoreError:
        worker.unload(req["model"]);raise
    output["value"] = r
    return [{"done":dict(output=output,device=worker.device,n_forward=r["forward_calls"])}]
