"""Compare frozen, paired interventions on held-out document panels without loading a model."""
from atlas_runtime.transfer_study_contracts import EVALUATION
from worker_contracts import typed_output

operation_effect = "pure"
operation_ports = {"output": EVALUATION}
operation_request = {"output_contract": EVALUATION}
operation_required = ["arms", "primary", "group_weights", "draws", "seed", "level"]


def op_transfer_evaluation(worker, req):
    from atlas_runtime.transfer_evaluation import evaluate
    result = evaluate(req["arms"], req["primary"], group_weights=req["group_weights"], draws=req["draws"],
                      seed=req["seed"], level=req["level"], reference_arm=req.get("reference_arm"))
    return [{"done":{"output":typed_output(req,result,EVALUATION),"n_forward":0,"device":"cpu"}}]
