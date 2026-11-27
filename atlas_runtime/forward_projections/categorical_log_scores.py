"""Measure categorical log losses under temperature scaling at selected tensor coordinates."""
import math

from atlas_runtime.contract.generated import schema_id

output_schema = schema_id("expert_log_losses")
projection_metadata = {
    "input": "Floating point class logits, with classes on the last axis.",
    "output": "Ordered observations of the negative log probability of each supplied outcome under each temperature.",
    "required_options": ["observations","temperatures"],
    "options": {"observations":"Rows with an index for each nonclass axis, target class, and optional document and material.",
                "temperatures":"Named positive finite temperatures, in predictor order."}
}


def project(tensor, options):
    import torch
    tensor=tensor.detach()
    if tensor.ndim < 1 or not tensor.is_floating_point() or not tensor.numel():
        raise ValueError("categorical loss needs a nonempty floating point logit axis")
    temperatures = options["temperatures"]
    if not isinstance(temperatures,dict) or not temperatures or any(
            not isinstance(k,str) or not k or type(t) not in (int,float) or not math.isfinite(t) or t<=0
            for k,t in temperatures.items()):
        raise ValueError("supply named, finite, positive temperatures")
    observations = options["observations"]
    if not isinstance(observations,list) or not observations:
        raise ValueError("choose observed coordinates and target classes")
    result = []
    for row in observations:
        index, target = row["index"],row["target"]
        if (not isinstance(index,list) or len(index)!=tensor.ndim-1 or any(type(i) is not int or not 0<=i<n
            for i,n in zip(index,tensor.shape)) or type(target) is not int or not 0<=target<tensor.shape[-1]):
            raise ValueError("logit index or target outside the observed tensor")
        logits = tensor[tuple(index)].double()
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite logit")
        logits = logits - logits.max()
        losses = {}
        for name,temperature in temperatures.items():
            scaled = logits / temperature
            loss = (torch.logsumexp(scaled,dim=0) - scaled[target]).item()
            if not math.isfinite(loss):
                raise ValueError("target loss exceeds binary64 range")
            losses[name]=loss
        result.append({**row,"losses":losses})
    return {"schema":output_schema,"log_base":"e","temperatures":temperatures,"class_count":tensor.shape[-1],
            "observations":result,"numeric_payload_bytes":8*len(result)*len(temperatures)}


project.cache_revision="atlas.expert_log_losses/1:fp64-target-logsoftmax-v1"
