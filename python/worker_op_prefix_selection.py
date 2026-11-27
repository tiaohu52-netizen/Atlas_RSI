"""Learn and challenge prefix-local parameter policies on paired document traces without loading a model."""
from worker_contracts import typed_output
from worker_op_prefix_effects import EFFECTS_SCHEMA
from worker_protocol import schema_id

SELECTION_SCHEMA = schema_id("prefix_selection")
operation_effect = "pure"
operation_ports = {
    "inputs": {"effects": {"schema": EFFECTS_SCHEMA, "required": True}},
    "output": SELECTION_SCHEMA,
}
operation_request = {"output_contract": SELECTION_SCHEMA}
operation_required = [
    "challenge_documents", "split_seed", "pattern_tokens", "max_clauses", "minimum_documents",
    "atoms_per_family", "se_multiple", "folds", "intersections", "shortlist", "recursion",
]


def op_prefix_selection(worker,req):
    from atlas_runtime.prefix_selection import learn
    output = typed_output(req, None, SELECTION_SCHEMA)
    output["value"] = learn(req)
    return [{"done":dict(output=output,device="cpu",n_forward=0)}]
