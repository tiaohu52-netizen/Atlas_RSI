"""Trace an edited MLP detector bias through its actual pointwise activation and downstream write columns."""
from contextlib import ExitStack
import math

import numpy as np
import torch

from .cooperative_lineage import digest
from .full_document_likelihood import _documents
from .transfer_fit import fixed_parent
from .transfer_gradients import PanelReader
from .weight_coordinates import WeightCoordinates


def _same(a,b):
    return (torch.is_tensor(a) and torch.is_tensor(b) and a.shape==b.shape and a.stride()==b.stride()
            and a.device==b.device and a.data_ptr()==b.data_ptr())


def _binding(model,reader,axes,ids,paths):
    params=dict(model.named_parameters(remove_duplicate=False))
    affected={id(params[a["parameter"]]) for a in axes}
    detector=[(n,m) for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and id(m.bias) in affected]
    if len(affected)!=1 or len(detector)!=1:raise ValueError("supply one actual affine detector bias")
    up,module=detector[0]
    seen=[]
    def trace(n):
        def record(m,args,out):
            if args and torch.is_tensor(args[0]) and torch.is_tensor(out):seen.append((n,m,args[0],out))
        return record
    with ExitStack() as scope,torch.no_grad():
        for n,m in model.named_modules():
            if n:scope.callback(m.register_forward_hook(trace(n)).remove)
        reader.forward(ids,True)
    raised=[o for n,_,_,o in seen if n==up]
    if len(raised)!=1:raise ValueError("supply a detector visited exactly once per model forward")
    linked=[(a,down) for a,_,arg,out in seen if _same(arg,raised[0]) and out.shape==raised[0].shape
            for down,m,z,_ in seen if isinstance(m,torch.nn.Linear) and _same(out,z) and m.in_features==module.out_features]
    if "activation" in paths:linked=[pair for pair in linked if pair[0]==paths["activation"]]
    if "writer" in paths:linked=[pair for pair in linked if pair[1]==paths["writer"]]
    if len(linked)!=1:raise ValueError("identify a visited pointwise activation directly feeding a unique affine writer")
    activation,writer=linked[0]
    common=[]
    for a,b in zip(up.split(".")[:-1],writer.split(".")[:-1]):
        if a!=b:break
        common.append(a)
    branch=paths.get("branch",".".join(common))
    if not branch:raise ValueError("identify the MLP branch output to check")
    return dict(detector=up,activation=activation,writer=writer,branch=branch)


def _snapshot(model,reader,paths,ids,units,baseline=None):
    saved={}
    def tap(name):
        def hook(m,args,out):
            if name in saved:raise ValueError("the declared MLP path was revisited")
            if not args or not torch.is_tensor(out):raise ValueError("MLP observation requires tensor output")
            if name=="detector":saved["upstream"]=args[0].detach().clone()
            saved[name]=out.detach().clone()
        return hook
    with ExitStack() as hooks,torch.no_grad():
        writer=model.get_submodule(paths["writer"])
        if baseline is not None:
            def exchange(m,args):
                incoming=args[0].clone()
                change=incoming[...,units]-baseline[...,units]
                incoming[...,units]=baseline[...,units]+change.roll(1,dims=-1)
                return (incoming,*args[1:])
            hooks.callback(writer.register_forward_pre_hook(exchange).remove)
        for n,p in paths.items():hooks.callback(model.get_submodule(p).register_forward_hook(tap(n)).remove)
        reader.forward(ids,True)
    if any(v.ndim!=3 or v.shape[0]!=1 or v.shape[1]!=ids.shape[1] for v in saved.values()):
        raise ValueError("carrier study needs one aligned hidden vector per observed prefix")
    return saved


def _max(t):
    return float(t.abs().max()) if t.numel() else 0.


def _summarize(records,units):
    result={}
    for key,entries in records.items():
        arrays={f:np.concatenate([a[f] for a in entries]) for f in entries[0]}
        counts=len(arrays["pre"])
        result[key]=dict(prefixes=counts,mean_baseline_preactivation=arrays["pre"].mean(0).tolist(),
            preactivation_std=arrays["pre"].std(0).tolist(),mean_delta_activation=arrays["activation"].mean(0).tolist(),
            mean_abs_delta_activation=np.abs(arrays["activation"]).mean(0).tolist(),mean_abs_write_per_unit=arrays["write_norm"].mean(0).tolist(),
            secant_quantiles={str(q):np.quantile(arrays["secant"],q,axis=0).tolist() for q in (.05,.5,.95)},
            differential_quantiles={str(q):np.quantile(arrays["tangent"],q,axis=0).tolist() for q in (.05,.5,.95)},
            mean_output_change_l2=float(arrays["output_norm"].mean()),mean_wrong_column_difference_l2=float(arrays["wrong_difference"].mean()))
    return result


def measure(loaded,req,device):
    model=loaded.model; reader=PanelReader(model,device,1);ed=req["edit"]
    selected=[]
    for panel,meta in req["panels"].items():
        ids=set(meta["documents"])
        cases=[(panel,k,v) for k,v in _documents(meta) if k in ids]
        if len(cases)!=len(ids):raise ValueError("missing a registered document")
        selected.extend(cases)
    if not selected:raise ValueError("supply complete tokenized documents")
    if len({k for _,k,_ in selected})!=len(selected):raise ValueError("overlap between material documents")
    clip=req["control_tolerance"]
    if not math.isfinite(clip) or clip<0:raise ValueError("finite control tolerance required")
    held=req.get("inspect_positions",[]);records={};doc_receipts=[]
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],ed["expected_base_digest"]):
        control=torch.tensor([selected[0][2][:min(8,len(selected[0][2]))]],device=device)
        paths=_binding(model,reader,ed["axes"],control,req.get("paths",{}))
        up=model.get_submodule(paths["detector"]);act=model.get_submodule(paths["activation"]);down=model.get_submodule(paths["writer"])
        units=sorted(set(i for a in ed["axes"] for i in range(a.get("start",0),a.get("stop",up.out_features))))
        rest=[j for j in range(up.out_features) if j not in units]
        device=up.bias.device
        u=torch.tensor(units,device=device,dtype=torch.long)
        old=up.bias[u].detach().double().clone()
        keys=up.weight[u].detach().double();columns=down.weight[:,u].detach().double()
        with WeightCoordinates(model,ed["axes"],req["tile_elements"]) as journal:
            journal.apply(ed["candidate_point"]);stored=digest(journal.receipts())
            if stored!=ed["expected_candidate_sha256"]:raise ValueError("wrong physical bias intervention")
            db=up.bias[u].detach().double()-old
            if (db==0).any():raise ValueError("secant requires a nonzero stored change on each named coordinate")
            for panel,k,tokens in selected:
                ids=torch.as_tensor([tokens[:-1]],device=device)
                journal.apply([0.]*len(ed["axes"]))
                parent=_snapshot(model,reader,paths,ids,u)
                journal.apply(ed["candidate_point"])
                actual=_snapshot(model,reader,paths,ids,u)
                wrong=_snapshot(model,reader,paths,ids,u,parent["activation"])
                x=parent["upstream"].double();raw=parent["detector"];pre=raw[...,u].double()
                a0=parent["activation"]
                with torch.enable_grad():
                    arg=raw.detach().requires_grad_()
                    y=act(arg)
                    slope=torch.autograd.grad(y.sum(),arg)[0].detach()[...,u].double()
                da=actual["activation"][...,u].double()-a0[...,u].double()
                true=actual["branch"].double()-parent["branch"].double()
                permuted=wrong["branch"].double()-parent["branch"].double()
                estimate=da@columns.T;bad=da.roll(1,-1)@columns.T
                measures=dict(upstream_max=_max(actual["upstream"].double()-x),
                    detector_map_error=_max(x@keys.T+old-pre),
                    bias_add_error=_max(actual["detector"][...,u].double()-pre-db),
                    unchanged_activation_error=_max(actual["activation"][...,rest].double()-a0[...,rest].double()),
                    baseline_activation_error=_max(y.detach().double()-a0.double()),
                    pointwise_finite_effect_error=_max(act((pre+db).to(raw.dtype)).double()-a0[...,u].double()-da),
                    reconstruction_max_error=_max(estimate-true),permuted_reconstruction_error=_max(bad-permuted),
                    wrong_columns_vs_true_error=_max(bad-true),
                    tangent_approximation_error=_max(slope*db-da),
                    actual_change_max=_max(true),branch_writer_delta_error=_max(true-(actual["writer"].double()-parent["writer"].double())))
                checked=[v for n,v in measures.items() if n not in ("wrong_columns_vs_true_error","tangent_approximation_error","actual_change_max")]
                if max(checked)>clip:raise ValueError(f"affine/activation/branch control failed: {measures}")
                # Confirm physical restoration with one ordinary forward on every document.
                journal.apply([0.]*len(ed["axes"]))
                restored=_snapshot(model,reader,paths,ids,u)
                if not torch.equal(restored["branch"],parent["branch"]):raise ValueError("MLP output did not restore")
                arrays={name:t[0].detach().cpu().numpy() for name,t in dict(pre=pre,activation=da,secant=da/db,tangent=slope,
                    write_norm=da.abs()*columns.norm(dim=0),output_norm=true.norm(dim=-1),wrong_difference=(permuted-true).norm(dim=-1)).items()}
                for group,mask in [(panel,np.ones(ids.shape[1],dtype=bool)),
                        *[(panel+"/position_"+str(n),np.arange(1,ids.shape[1]+1)==n) for n in held],
                        (panel+"/other_positions",~np.isin(np.arange(1,ids.shape[1]+1),held))]:
                    if mask.any():records.setdefault(group,[]).append({name:v[mask] for name,v in arrays.items()})
                doc_receipts.append(dict(material=panel,document=k,prefixes=ids.shape[1],**measures))
    return dict(bindings=paths,physical_sha256=stored,parent_sha256=ed["expected_base_digest"],units=units,
                baseline_bias=old.tolist(),stored_bias_change=db.tolist(),input_key_l2=keys.norm(dim=1).tolist(),
                output_column_l2=columns.norm(dim=0).tolist(),per_material=_summarize(records,units),documents=doc_receipts,
                control_tolerance=clip,wrong_pairing="rotate measured activation changes by one named unit at the actual writer input",
                forward_calls=reader.calls,parent_restored=True)
