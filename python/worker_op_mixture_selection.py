"""Compare measured candidates over bounded mixtures of their source losses."""

if __package__:
    from .worker_contracts import typed_output
    from .worker_op_quantization_study import SELECTION_SCHEMA
else:
    from worker_contracts import typed_output
    from worker_op_quantization_study import SELECTION_SCHEMA

from worker_protocol import schema_id

REPORT_SCHEMA = schema_id("mixture_selection")
operation_description = "在硬预算与不确定来源比例下从已测候选里挑最稳健配方（极小极大后悔），也可直接用归档的量化选择报告。"
operation_when_not = "用归档报告时不能再自带 losses、costs、budget 等配方参数，否则报错；它选配方，不判定哪个来源比例是真的。"

operation_effect = "pure"
operation_required = []
operation_ports = {
    "inputs": {"quantization": {"schema": SELECTION_SCHEMA, "required": True}},
    "output": REPORT_SCHEMA,
}
operation_request = {"output_contract": REPORT_SCHEMA}
operation_goals = ["归档量化读出的最稳健配方"]


def op_mixture_selection(worker, req):
    from atlas_runtime.mixture_selection import select

    if "quantization" in req:
        from atlas_runtime.mixture_selection_readout import select_archived_readout

        archive = req["quantization"]
        if not isinstance(archive, dict) or archive.get("schema") != SELECTION_SCHEMA:
            raise ValueError("quantization requires the typed selection report")
        if req.keys() & {"losses", "costs", "budget", "bounds", "nominal", "randomized", "exact"}:
            raise ValueError("archive comparison uses its common recipes over the full simplex")
        report = select_archived_readout(archive)
    else:
        report = select(req)
    return [{"done": {"output": typed_output(req, report, REPORT_SCHEMA),
                      "device": "cpu", "n_forward": 0}}]
