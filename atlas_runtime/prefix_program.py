"""Prefix-only decisions and reversible execution of a frozen physical parameter program."""
import hashlib
import math

import torch

from .cooperative_lineage import digest
from .transfer_fit import fixed_parent
from .transfer_gradients import PanelReader,read_panel
from .transfer_readout import documents
from .weight_coordinates import WeightCoordinates


from .prefix_predicates import decisions, matches, validate


def score_document(reader,seq,position_block):
    ids=torch.tensor([seq],device=reader.device)
    logits=reader.forward(ids[:,:-1],False)
    if logits.ndim!=3 or logits.shape[:2]!=(1,len(seq)-1):
        raise ValueError("expected logits for every position of the observed causal sequence")
    output=[]
    for i in range(0,logits.shape[1],position_block):
        scores=logits[0,i:i+position_block].double()
        tokens=ids[0,i+1:i+1+scores.shape[0],None]
        centered=scores-scores.gather(-1,tokens)
        output.extend(torch.logsumexp(centered,dim=-1).tolist())
    if not all(map(math.isfinite,output)):raise ValueError("nonfinite next-token scores")
    return output


def dense_effects(loaded,req,device):
    ed=req["edit"];parent=ed["expected_base_digest"];reader=PanelReader(loaded.model,device,1)
    panels={};seen=set()
    for key,source in req["panels"].items():
        rows,receipt=read_panel(source);seqs=documents(rows)
        if seen.intersection(seqs):raise ValueError("panels must contain disjoint documents")
        seen.update(seqs)
        panels[key]=dict(source=receipt,documents={k:dict(tokens=seq) for k,seq in seqs.items()})
    block=req["position_block"]
    if type(block) is not int or block<1:raise ValueError("choose a positive position block")
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],parent),torch.no_grad():
        with WeightCoordinates(loaded.model,ed["axes"],req["tile_elements"]) as journal:
            for mode in ("parent","candidate"):
                if mode=="candidate":
                    journal.apply(ed["candidate_point"])
                    if digest(journal.receipts())!=ed["expected_candidate_sha256"]:raise ValueError("candidate bits differ")
                for panel in panels.values():
                    for doc in panel["documents"].values():
                        values=score_document(reader,doc["tokens"],block)
                        if mode=="parent":doc["parent_nll"]=values
                        else:doc["delta"]=[v-b for v,b in zip(values,doc["parent_nll"],strict=True)]
    return dict(panels=panels,expected_base_digest=parent,expected_candidate_sha256=ed["expected_candidate_sha256"],
                forward_calls=reader.calls,peak_returned_scores=reader.peak_scores)


def execute(loaded,req,device):
    """Each prefix is evaluated with the selected weights. Keep no KV across changes."""
    ed=req["edit"];policy=validate(req["policy"]);reader=PanelReader(loaded.model,device,1)
    results=[];events=[]
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],ed["expected_base_digest"]),torch.no_grad():
        with WeightCoordinates(loaded.model,ed["axes"],req["tile_elements"]) as journal:
            active=False
            for step in req["steps"]:
                prefix=step["prefix"]
                enabled=matches(policy,prefix)
                if not prefix:raise ValueError("a causal forward needs a nonempty prefix")
                if enabled!=active:
                    journal.apply(ed["candidate_point"] if enabled else [0.]*len(ed["axes"]))
                    receipts=journal.receipts()
                    if enabled and digest(receipts)!=ed["expected_candidate_sha256"]:
                        raise ValueError("candidate physical writes did not match")
                    if not enabled and any(w["changed"] for w in receipts):
                        raise ValueError("the parent weights did not resume")
                    events.append(dict(step=len(results),enabled=enabled,block_receipt_sha256=digest(receipts)))
                    active=enabled
                scores=reader.forward(torch.tensor([prefix],device=device),True)[0]
                result=dict(enabled=enabled,prefix_length=len(prefix),top_token=int(scores.argmax()),
                            logit_sha256=hashlib.sha256(scores.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest())
                if "target" in step:
                    n=step["target"]
                    if type(n) is not int or not 0<=n<len(scores):raise ValueError("target outside vocabulary")
                    result["reference_nll"]=float(torch.logsumexp(scores.double()-scores[n].double(),dim=0))
                results.append(result)
    return dict(results=results,transitions=events,parent_restored=True,forward_calls=reader.calls,
                expected_candidate_sha256=ed["expected_candidate_sha256"],policy_sha256=digest(policy))
