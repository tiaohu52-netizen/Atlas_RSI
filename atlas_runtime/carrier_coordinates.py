"""Matched physical perturbations and consistent vocabulary relabeling for learned vocabulary rows."""
from contextlib import contextmanager
import math

import torch

from .cooperative_lineage import digest
from .output_head import declared_head
from .parameter_edit import ParameterEditRestoreError
from .tensor_alias import shares_elements
from .transfer_fit import fixed_parent
from .transfer_gradients import PanelReader, read_panel
from .weight_coordinates import WeightCoordinates


def _view_key(p):
    return str(p.device),p.data_ptr(),tuple(p.shape),tuple(p.stride())


def _ports(model, request):
    if "input_module" in request:
        inp=model.get_submodule(request["input_module"])
    else:
        getter=getattr(model,"get_input_embeddings",None)
        inp=getter() if callable(getter) else None
    out=model.get_submodule(request["output_module"]) if "output_module" in request else declared_head(model)[0]
    if not isinstance(inp,torch.nn.Embedding) or not isinstance(out,torch.nn.Linear) or inp.num_embeddings!=out.out_features:
        raise NotImplementedError("needs_backend: corresponding embedding and linear vocabulary readout or explicit module paths")
    bindings=[inp.weight,out.weight]+([out.bias] if out.bias is not None else [])
    tensors={}
    for p in bindings:
        key=_view_key(p)
        if key in tensors:
            continue
        if any(shares_elements(p,v) for v in tensors.values()):
            raise ValueError("partially overlapping vocabulary parameters need a storage-specific intervention")
        tensors[key]=p
    return inp,out,tensors


def _permutation(n,seed):
    if n<2:
        raise ValueError("need at least two coordinates for a nonidentity permutation")
    generator=torch.Generator().manual_seed(seed)
    order=torch.randperm(n,generator=generator)
    permutation=torch.empty(n,dtype=torch.long)
    permutation[order]=order.roll(1)
    return permutation


@contextmanager
def _restore(tensors, rows):
    parent={k:p.index_select(0,rows.to(p.device)).detach().cpu().clone() for k,p in tensors.items()}
    try:
        yield parent
    finally:
        try:
            for k,p in tensors.items():
                ix=rows.to(p.device)
                p.index_copy_(0,ix,parent[k].to(p))
                read=p.index_select(0,ix).cpu().contiguous().view(torch.uint8)
                if not torch.equal(read,parent[k].contiguous().view(torch.uint8)):
                    raise RuntimeError("different bytes after restoring vocabulary rows")
        except BaseException as e:
            raise ParameterEditRestoreError("vocabulary intervention restoration failed") from e


def _changes(base,z,targets):
    a,b=base.double(),z.double()
    delta=b-a
    p=a.softmax(-1)
    total=(torch.logsumexp(b,-1)-torch.logsumexp(a,-1))
    dt=delta.gather(1,targets[:,None]).squeeze(1)
    avg=(p*delta).sum(-1)
    return [(total-dt).tolist(),(total-avg).tolist(),(dt-avg).tolist()]


@torch.no_grad()
def study(loaded, req, device):
    model=loaded.model
    rows,panel=read_panel(req["panel"])
    inp,out,tensors=_ports(model,req)
    parameters=dict(model.named_parameters(remove_duplicate=False))
    edit=req["edit"]
    axes,point=edit["axes"],edit["candidate_point"]
    names={axis["parameter"] for axis in axes}
    if len(names)!=1:
        raise ValueError("the row-control study requires a direction on one vocabulary array")
    parameter=parameters[next(iter(names))]
    key=_view_key(parameter)
    if key not in tensors or parameter.ndim!=2:
        raise ValueError("the edited array must be a physical input or output vocabulary matrix")
    width=parameter.shape[1]
    indices=[]
    for axis in axes:
        if axis["start"]%width or axis["stop"]-axis["start"]!=width:
            raise ValueError("each coordinate must be a complete vocabulary row")
        indices.append(axis["start"]//width)
    if len(set(indices))!=len(indices):
        raise ValueError("duplicate vocabulary row")
    ix=torch.tensor(indices)
    pi=_permutation(len(ix),req["row_seed"])
    feat=_permutation(width,req["feature_seed"])
    rename=torch.arange(out.out_features)
    rename[ix]=ix[pi]
    reader=PanelReader(model,device,req["microbatch"])
    metrics={}
    max_err={}
    samples=[]
    ranks=[]
    def observe(arm,base,z,targets,batch):
        diffs=_changes(base,z,targets)
        for j,(v,kl,gain) in enumerate(zip(*diffs)):
            if not all(map(math.isfinite,(v,kl,gain))):
                raise ValueError("nonfinite conditional reading")
            group=batch[j]["group"]
            rec=metrics.setdefault(arm,{}).setdefault(group,[])
            rec.append((v,kl,gain))
        return diffs[0]
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],edit["expected_base_digest"]) as identity, _restore(tensors,ix) as parent:
        with WeightCoordinates(model,axes,req["tile_elements"]) as journal:
            journal.apply(point)
            if digest(journal.receipts())!=edit["expected_candidate_sha256"]:
                raise ValueError("given direction differs from measured physical bytes")
            changed=parameter.index_select(0,ix.to(parameter.device)).cpu().clone()
        old=parent[key]
        delta=changed.double()-old.double()
        learned=old.double()
        learned_energy=learned.square().sum()
        delta_energy=delta.square().sum()
        if not learned_energy or not delta_energy:
            raise ValueError("carrier comparison needs nonzero weights and a nonzero intervention")
        row_energy=learned.square().sum(-1)
        radial=(learned*delta).sum(-1).square()/row_energy.clamp_min(torch.finfo(torch.float64).tiny)
        orientation=dict(relative_change=float((delta_energy/learned_energy).sqrt()),
                         increment_energy_parallel_to_original_rows=float(radial.sum()/delta_energy),
                         original_energy_after_subtracting_common_row=float((learned-learned.mean(0)).square().sum()/learned_energy))
        controls={"row_shuffle":(old.double()+delta[pi]).to(old),
                  "feature_shuffle":(old.double()+delta[:,feat]).to(old)}
        norms={"measured":float(delta.norm())}
        norms.update({k:float((v.double()-old.double()).norm()) for k,v in controls.items()})
        def install(relabel,weights,correct=True):
            for k,p in tensors.items():
                selected=weights if k==key else parent[k]
                if relabel:
                    stored=parent[k].clone()
                    stored[pi]=selected
                    if k==key and not correct:
                        stored=(stored.double()+delta).to(stored)
                else:
                    stored=selected
                p.index_copy_(0,ix.to(p.device),stored.to(p))
        for batch_idx,ids,target in reader.batches(rows):
            batch=[rows[i] for i in batch_idx]
            install(False,old)
            base=reader.forward(ids,True).detach().cpu()
            # Exchange entire parent rows (including any vocabulary bias). Run with unchanged
            # tokens to expose what the original address-to-word correspondence contributes.
            install(True,old)
            base_shuffled=reader.forward(ids,True).detach().cpu()
            natural=target.cpu()
            observe("parent_input_and_output_rows_shuffled",base,base_shuffled,natural,batch)
            observe("parent_input_rows_shuffled",base,base_shuffled.index_select(1,rename),natural,batch)
            score_shuffle=base.clone()
            score_shuffle[:,ix[pi]]=base[:,ix]
            observe("parent_output_scores_shuffled",base,score_shuffle,natural,batch)
            for j,t in enumerate(natural.tolist()):
                if t in indices:
                    def rank(z):
                        return 1+int((z[j,ix]>z[j,t]).sum())
                    ranks.append(dict(document=batch[j]["document"],group=batch[j]["group"],
                                      native=rank(base),reassigned=rank(score_shuffle)))
            centroid=learned.mean(0).to(old).expand_as(old)
            install(False,centroid)
            observe("parent_selected_rows_replaced_by_mean",base,reader.forward(ids,True).detach().cpu(),natural,batch)
            install(False,changed)
            real=reader.forward(ids,True).detach().cpu()
            observe("measured",base,real,target.cpu(),batch)
            for name,w in controls.items():
                install(False,w)
                z=reader.forward(ids,True).detach().cpu()
                observe(name,base,z,target.cpu(),batch)
            other_ids=rename[ids.cpu()].to(ids)
            for label,w,truth,correct in [("parent",old,base,True),("mapped",changed,real,True),("wrong_row",old,real,False)]:
                install(True,w,correct)
                # Reindex the scores to the original token meanings before any comparison.
                z=reader.forward(other_ids,True).detach().cpu().index_select(1,rename)
                err=(truth-z).double().abs().amax(dim=1)
                max_err[label]=max(max_err.get(label,0.),float(err.max()))
                if label=="wrong_row":
                    observe(label,base,z,target.cpu(),batch)
                if label=="mapped":
                    samples.extend(dict(document=b["document"],group=b["group"],maximum=float(e)) for b,e in zip(batch,err))
    by_arm={a:{g:dict(count=len(v),mean_delta_nll=math.fsum(x[0] for x in v)/len(v),
                       parent_to_candidate_kl=math.fsum(x[1] for x in v)/len(v),
                       relative_target_gain=math.fsum(x[2] for x in v)/len(v)) for g,v in groups.items()}
            for a,groups in metrics.items()}
    return dict(base_sha256=identity,edit_sha256=edit["expected_candidate_sha256"],panel=panel,
                shared_input_output=_view_key(inp.weight)==_view_key(out.weight),rows=len(ix),width=width,
                norms=norms,orientation=orientation,by_arm=by_arm,relabel_max_abs=max_err,relabel_samples=samples,
                target_ranks_among_selected_rows=ranks,
                input_prefixes_containing_changed_ids=sum(any(t in indices for t in r["prefix"]) for r in rows),
                reference_targets_in_changed_ids=sum(r["target"] in indices for r in rows),
                forwards=reader.calls,stored_state_restored=True,emitted_tokens=0)
