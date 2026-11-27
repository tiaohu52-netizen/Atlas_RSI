"""Summarize local cache bounds and replay results without another forward."""

from atlas_runtime.attention_cache_study import BOUND_SCHEMA, SUMMARY_SCHEMA, summarize


operation_effect = "pure"
operation_required = ["bound"]
operation_ports = {"inputs": {"bound": {"schema": BOUND_SCHEMA, "required": True}}, "output": SUMMARY_SCHEMA}
operation_goals = ["注意力缓存误差上界", "注意力缓存误差的上界", "注意力 KV 缓存误差上界",
                   "attention cache error bound", "attention KV cache error bound"]
operation_subject = "/subject"


def op_attention_cache_bound_summary(worker, req):
    result = summarize(req["bound"])
    return [{"done": {"output": {"schema": SUMMARY_SCHEMA, "value": result}, "n_forward": 0,
                      "n_rows": result["defined_rows"], "device": "cpu"}}]
