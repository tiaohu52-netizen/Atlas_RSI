"""Project logits onto contrast coordinates sufficient for all group-constant logit shifts."""
from bisect import bisect_left
from hashlib import sha256
import json
import math

import torch

from atlas_runtime.contract.generated import schema_id

output_schema = schema_id("partition_odds")
projection_metadata = {
    "input": "Nonempty floating-point logits with outcome indices on the last axis.",
    "output": "One row of group log-mass contrasts against the final group per observed position.",
    "required_options": ["groups"],
    "options": {
        "groups": "Named, disjoint sets of valid outcome indices.",
        "remainder": "Required name for any outcomes outside the named groups.",
        "chunk_size": "Positive limit for the number of outcomes reduced at once.",
        "max_log_roundoff": "Tolerance for retaining a high and low word for very large contrasts.",
    },
}


def groups(options, width):
    requested=options["groups"]
    if not isinstance(requested,dict) or not requested:
        raise ValueError("supply named, disjoint outcome groups")
    labels=sorted(requested)
    ids=[]
    for name in labels:
        cells=requested[name]
        if (not isinstance(name,str) or not name or not isinstance(cells,list) or not cells
                or any(type(i) is not int or not 0<=i<width for i in cells)):
            raise ValueError("each group needs a name and valid outcome indices")
        ids.append(sorted(cells))
    assigned=sorted(i for row in ids for i in row)
    if len(set(assigned))!=len(assigned):
        raise ValueError("each vocabulary index can belong to one group")
    remainder=options.get("remainder")
    if len(assigned)<width:
        if not isinstance(remainder,str) or not remainder or remainder in requested:
            raise ValueError("name the nonempty remainder of the output alphabet")
        labels.append(remainder)
    elif remainder is not None:
        raise ValueError("the named remainder has no outcomes")
    return labels,ids,assigned


@torch.no_grad()
def project(tensor, options):
    if not tensor.is_floating_point() or tensor.ndim<1 or not tensor.numel():
        raise ValueError("grouped logits require a nonempty real score axis")
    width=tensor.shape[-1]
    block=options.get("chunk_size",4096)
    if type(block) is not int or block<=0:
        raise ValueError("chunk_size must be a positive integer")
    labels,ids,assigned=groups(options,width)
    flat=tensor.reshape(-1,width)
    def remainder_slabs():
        for start in range(0,width,block):
            end=min(start+block,width)
            slab=flat[:,start:end]
            excluded=assigned[bisect_left(assigned,start):bisect_left(assigned,end)]
            if len(excluded)==end-start:
                continue
            if excluded:
                mask=torch.ones(end-start,device=flat.device,dtype=torch.bool)
                mask[[i-start for i in excluded]]=False
                slab=slab[:,mask]
            yield slab

    def reduce(slabs):
        maximum = total = None
        for slab in slabs:
            slab=slab.double()
            if not torch.isfinite(slab).all():
                raise ValueError("a nonfinite measured logit needs separate support semantics")
            peak=slab.amax(dim=1)
            subtotal=(slab-peak[:,None]).exp().sum(dim=1)
            if maximum is None:
                maximum,total=peak,subtotal
            else:
                merged=torch.maximum(peak,maximum)
                total=total*(maximum-merged).exp()+subtotal*(peak-merged).exp()
                maximum=merged
        return maximum.cpu().tolist(),total.log().cpu().tolist()

    pairs=[reduce(flat[:,indices[start:start+block]] for start in range(0,len(indices),block)) for indices in ids]
    if len(labels)>len(ids):
        pairs.append(reduce(remainder_slabs()))
    # Save a low word when a large contrast would lose a material log-mass correction.
    # Keeping the group maximum separate until subtraction also handles huge common offsets.
    resolution=options.get("max_log_roundoff",math.sqrt(math.ulp(1.0)))
    if not isinstance(resolution,(int,float)) or not math.isfinite(resolution) or resolution<=0:
        raise ValueError("max_log_roundoff must be finite and positive")
    contrasts,extended=[],{}
    for row in range(len(flat)):
        highs,lows=[],[]
        for maxima,logs in pairs[:-1]:
            terms=(maxima[row],-pairs[-1][0][row],logs[row],-pairs[-1][1][row])
            high=math.fsum(terms)
            highs.append(high)
            lows.append(math.fsum((*terms,-high)))
        contrasts.append(highs)
        if any(math.ulp(high)>resolution for high in highs):
            extended[str(row)]=lows
    definition=json.dumps([width,list(zip(labels,ids)),options.get("remainder")],ensure_ascii=False,separators=(",",":"))
    return {"schema":output_schema,"labels":labels,"width":width,"row_shape":list(tensor.shape[:-1]),
            "partition_sha256":sha256(definition.encode()).hexdigest(),
            "log_odds":contrasts,**({"low_words":extended} if extended else {}),
            "numeric_payload_bytes":8*(len(contrasts)+len(extended))*(len(labels)-1)}


project.cache_revision="atlas.partition_odds/1:compensated-group-logsumexp-v2"
