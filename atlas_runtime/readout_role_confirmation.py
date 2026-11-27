"""Evaluate identically scheduled doses on shared weights and an independent live readout Parameter."""
from pathlib import Path

import numpy as np
import torch

from .cooperative_lineage import digest
from .full_document_likelihood import _decomposition
from .model_identity import state_sha256
from .state_control import actions
from .state_material_audit import stratified
from .state_policy_evaluation import read_bank
from .state_response_bank import measure
from .transfer_fit import fixed_parent


def pair_banks(req,tied_ref,independent_ref):
    a,b=(read_bank(ref) for ref in (tied_ref,independent_ref))
    if a.ids!=b.ids or a.names!=b.names or a.alphas!=b.alphas or not np.array_equal(a.offsets,b.offsets):
        raise ValueError("role banks differ in observed coordinate system")
    if not np.array_equal(a.parent,b.parent) or not np.array_equal(a.x,b.x):
        raise ValueError("separating zero-dose readout storage changed measured parent states or probabilities")
    mats=req["materials"]
    flat=[d for values in mats.values() for d in values]
    if len(flat)!=len(set(flat)) or set(flat)!=set(a.ids):raise ValueError("source materials must partition the audit bank")
    index={d:i for i,d in enumerate(a.ids)}
    weights={g:1./len(mats) for g in mats}
    reports={}
    for label,pol in req["policies"].items():
        levels=actions(pol,a.names,a.x)
        if not np.array_equal(levels,actions(pol,b.names,b.x)):
            raise ValueError("candidate changed its physical dose schedule")
        td,ind=(bank.per_doc(bank.observed(levels)) for bank in (a,b))
        vectors={"tied_vs_parent":td,"readout_vs_parent":ind,"readout_vs_tied":ind-td}
        samples={}
        for contrast,values in vectors.items():
            by={g:values[[index[d] for d in ds]] for g,ds in mats.items()}
            samples[contrast]=dict(pooled=stratified(by,weights,req["bootstrap"]),
                     materials={g:stratified({g:v},{g:1.},req["bootstrap"]) for g,v in by.items()})
        docs={}
        for i,d in enumerate(a.ids):
            l=levels[a.offsets[i]:a.offsets[i+1]]
            docs[d]=dict(targets=len(l),tied_vs_parent=float(td[i]),readout_vs_parent=float(ind[i]),
                         readout_vs_tied=float(ind[i]-td[i]),doses={str(s):int(np.count_nonzero(l==s)) for s in a.alphas})
        reports[label]=dict(contrasts=samples,docs=docs,passes_both=all(samples[k]["pooled"]["interval"][1]<0
                                 for k in ("readout_vs_parent","readout_vs_tied")),policy_sha256=digest(pol))
    return reports


@torch.no_grad()
def confirm(loaded,req,device):
    model=loaded.model;edit=req["edit"];chunk=req["fingerprint_chunk_bytes"]
    paths=[Path(req[k]).resolve() for k in ("tied_bank_path","independent_bank_path")]
    if len(set(paths+[Path(req["documents"]["path"]).resolve()]))!=3:
        raise ValueError("tied bank, detached bank and external inputs must be distinct")
    if req["primary"] not in req["policies"]:raise ValueError("frozen primary policy not supplied")
    with fixed_parent(loaded,chunk,edit["expected_base_digest"]):
        declaration,_,head=_decomposition(model,req,req["control_sequences"][0])
        embedding=model.get_input_embeddings()
        saved=head.weight
        if not isinstance(saved,torch.nn.Parameter) or saved is not embedding.weight:
            raise ValueError("this intervention specifically requires the readout and input embedding to share one Parameter")
        if any(axis["parameter"]!=declaration["head"]+".weight" for axis in edit["axes"]):
            raise ValueError("role confirmation requires edits addressed to the identified output Parameter")
        tied=measure(loaded,dict(req,bank_path=str(paths[0])),device)
        independent=torch.nn.Parameter(saved.detach().clone(memory_format=torch.preserve_format),requires_grad=saved.requires_grad)
        if independent.untyped_storage().data_ptr()==saved.untyped_storage().data_ptr() or not torch.equal(independent,saved):
            raise ValueError("could not construct an equal but independently stored readout")
        try:
            head.weight=independent
            if embedding.weight is not saved or head.weight is not independent:
                raise ValueError("replacing the output weight changed the bound input interface")
            root=state_sha256(model,chunk)
            if root==edit["expected_base_digest"]:raise ValueError("storage alias topology was not identified")
            detached_edit={**edit,"expected_base_digest":root,"expected_weight_chain":root}
            detached=measure(loaded,dict(req,edit=detached_edit,bank_path=str(paths[1])),device)
            if head.weight is not independent or embedding.weight is not saved:
                raise ValueError("model rebound an input or output Parameter during audit")
            if not torch.equal(saved,independent) or state_sha256(model,chunk)!=root:
                raise ValueError("independent zero-dose endpoints were not restored")
        finally:
            head.weight=saved
        if head.weight is not embedding.weight or state_sha256(model,chunk)!=edit["expected_base_digest"]:
            raise ValueError("original shared model topology was not restored")
    if tied["physical_digests"]!=detached["physical_digests"]:
        raise ValueError("readout-only and tied candidates have different physical dose bytes")
    reports=pair_banks(req,tied["bank"],detached["bank"])
    return dict(primary=req["primary"],adopt=reports[req["primary"]]["passes_both"],policies=reports,
                parent_zero_dose_equal=True,parent_state_features_equal=True,retied_parent_verified=True,
                physical_receipts_equal=True,role=dict(tied_parent=edit["expected_base_digest"],independent_parent=root,
                      parameter=declaration["head"]+".weight",input_preserved=True,
                      live_topology="independent copy of affine readout Parameter with identical starting values; original Parameter rebound when done",
                      additional_parameter_bytes=saved.numel()*saved.element_size()),
                tied=tied,readout_only=detached,discovery_forwards=1,
                protocol_sha256=req.get("protocol_sha256"),bootstrap=req["bootstrap"])
