"""Run an adaptive weight controller on actual causal prefixes of a single strongly identified checkpoint."""
import hashlib
import math

import torch

from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .full_document_likelihood import _decomposition
from .state_control import decide
from .state_study_contracts import feature_mapping
from .state_observations import DIRECTION_FEATURE,DIRECTION_UNDETERMINED,FEATURES,collect,padded_prefix,prefix_hidden,row_addresses,undetermined_direction
from .stream_training_loss import _call,_logits
from .transfer_fit import fixed_parent
from .weight_coordinates import WeightCoordinates


@torch.no_grad()
def parent_observation(body,head,rows,delta,ids,sequence_block,vocab_block,*,prefix_shape="document",
                       context_limit=None,padding_id=0,projection_history=None,feature_map=None):
    """Read the same pre-target evidence for a replay request or a live decision."""
    h,forwards=prefix_hidden(body,ids,sequence_block,prefix_shape,context_limit,padding_id)
    h=h.to(head.weight.device)
    keep=slice(None) if projection_history is None else slice(-projection_history,None)
    _,x=collect(h[keep],head,ids[0,keep].to(h.device),None,rows,delta,seq_block=sequence_block,
                vocab_block=vocab_block,with_features=True)
    if feature_map is not None:
        from .state_feature_transport import transform
        x=transform(feature_map,FEATURES,x[-1:])
    return dict(zip(FEATURES,x[-1].tolist())),forwards


def observation_options(model,req,edit):
    settings=dict(prefix_shape=req.get("prefix_shape","document"),padding_id=req.get("padding_id",0),
                  context_limit=req.get("context_limit",getattr(getattr(model,"config",None),"max_position_embeddings",None)),
                  projection_history=req.get("projection_history"))
    window=settings["projection_history"]
    if window is not None and (type(window) is not int or window<2):
        raise ValueError("trajectory observations require at least two consecutive hidden rows")
    mapping=feature_mapping(req.get("feature_map"))
    if mapping is not None:
        if (mapping["target_parent"]!=edit["expected_base_digest"] or
                mapping["target_edit"]!=edit["expected_candidate_sha256"]):
            raise ValueError("feature map belongs to a different target model or intervention")
        profile=dict(settings,sequence_block=req["sequence_block"],vocab_block=req["vocab_block"])
        if any(profile.get(k)!=v for k,v in mapping.get("target_observation_profile",{}).items()):
            raise ValueError("target feature map and runtime observation profiles differ")
    return dict(settings,feature_map=mapping)


@torch.no_grad()
def execute(loaded,req,device):
    model=loaded.model;edit=req["edit"];program=req["policy"];policy=program.get("policy",program)
    steps=req["steps"]
    if not steps or any(not r["prefix"] or any(type(i) is not int or i<0 for i in r["prefix"]) for r in steps):
        raise ValueError("each step requires an observed causal prefix")
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],edit["expected_base_digest"]),isolate_torch_rng(model):
        first=steps[0]["prefix"]
        discovery=req.get("control_sequences",[first if len(first)>1 else first*2])[0]
        declaration,body,head=_decomposition(model,req,discovery)
        rows=row_addresses(model,head,edit["axes"]);original=head.weight[rows].clone()
        physical_digests={}
        def set_weights(j,alpha):
            j.apply([alpha*v for v in edit["candidate_point"]])
            receipts=j.receipts()
            stamp=digest(receipts)
            if alpha==1. and stamp!=edit["expected_candidate_sha256"]:raise ValueError("unit weights differ from frozen candidate")
            if alpha==0. and any(v["changed"] for v in receipts):raise ValueError("could not return to parent")
            if alpha in physical_digests and physical_digests[alpha]!=stamp:raise ValueError("weight replay changed stored bits")
            physical_digests[alpha]=stamp
        with WeightCoordinates(model,edit["axes"],req["tile_elements"]) as j:
            set_weights(j,1.)
            delta=(head.weight[rows].double()-original.double()).float()
            set_weights(j,0.)
            observed=[];last=0.;transitions=[];sensor_forwards=0;undetermined_steps=0;undetermined_reason=None
            settings=observation_options(model,req,edit)
            captures=set(req.get("capture_score_steps",[]))
            if any(type(i) is not int or not 0<=i<len(steps) for i in captures):
                raise ValueError("score capture indices must select submitted steps")
            output_shape=req.get("output_prefix_shape",settings["prefix_shape"])
            if output_shape not in ("fixed_blocks","document","exact_prefix"):
                raise ValueError("unknown output prefix shape")
            for i,row in enumerate(steps):
                ids=torch.tensor([row["prefix"]],device=device,dtype=torch.long)
                native_ids=(padded_prefix(ids,req["sequence_block"],settings["context_limit"],settings["padding_id"])
                            if output_shape=="fixed_blocks" else ids)
                opts={"input_ids":native_ids}
                observation,used=parent_observation(body,head,rows,delta,ids,req["sequence_block"],req["vocab_block"],
                                                  **settings)
                sensor_forwards+=used
                # A direction reading that is a named state travels with the receipt: it is never a
                # number, and a policy that reads it is refused below instead of acting on it.
                state=undetermined_direction([observation[name] for name in FEATURES])
                if state["readings"]:
                    undetermined_steps+=state["readings"]
                    undetermined_reason=state["reason"]
                level=decide(policy,observation)
                if last!=level:transitions.append(dict(step=i,previous=last,chosen=level))
                if level:set_weights(j,level)
                z=_logits(_call(model,opts),req.get("output_path"))[0,ids.shape[1]-1]
                if not z.isfinite().all():raise ValueError("nonfinite actual output")
                result=dict(amplitude=level,features=observation,top_token=int(z.argmax()),
                            logit_sha256=hashlib.sha256(z.detach().contiguous().cpu().view(torch.uint8).numpy()).hexdigest())
                if i in captures:result["logits"]=z.detach().float().cpu().tolist()
                # The external target is read only after the decision and the full parent or candidate forward.
                if "target" in row:
                    target=row["target"]
                    if type(target) is not int or not 0<=target<len(z):raise ValueError("target outside model vocabulary")
                    result["reference_nll"]=float(torch.logsumexp(z.double()-z[target].double(),dim=0))
                observed.append(result)
                if level:set_weights(j,0.)
                last=level
    feature_status={}
    if undetermined_steps:
        feature_status[DIRECTION_FEATURE]=dict(state="undetermined",marker=DIRECTION_UNDETERMINED,
                                                readings=undetermined_steps,reason=undetermined_reason)
    return dict(results=observed,transitions=transitions,physical_digests=physical_digests,
                parent_restored=True,kv_replay="independent complete prefix under chosen weights; parent re-observed every step",
                decisions=len(observed),native_output_forwards=len(observed),sensor_backbone_forwards=sensor_forwards,
                sensor_prefix_shape=settings["prefix_shape"],output_prefix_shape=output_shape,
                feature_status=feature_status)
