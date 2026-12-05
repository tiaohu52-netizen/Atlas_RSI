"""Probe input and output roles separately when a target model exposes independent stored weights."""
import numpy as np
import torch

from .cooperative_lineage import digest
from .transfer_fit import fixed_parent
from .transfer_gradients import PanelReader
from .transport_readout import _initialize, _metrics, relative_metrics, representations
from .transport_readout_fit import ridge
from .weight_coordinates import WeightCoordinates


@torch.no_grad()
def measure(loaded,req,device):
    texts,nfit,_,encoded,tok_hash=_initialize(req)
    source, earlier = req["source_signature"], req["transport"]
    if source["anchor_sha256"] != earlier["anchor_sha256"] or digest(req["anchors"])!=earlier["anchor_sha256"]:
        raise ValueError("input roles require identical registered text anchors")
    if source["parent"]!=earlier["source_parent"] or source["edits_sha256"]!=earlier["source_edit"] or tok_hash!=earlier["target_tokenizer_sha256"]:
        raise ValueError("the transport was measured for different source weights, intervention or tokenizer")
    model=loaded.model
    root_controls=backbones=0
    levels=req["input_levels"]
    if not levels or 0 not in levels or any(not np.isfinite(v) for v in levels):
        raise ValueError("supply finite input perturbation levels and the unperturbed level")
    if len(set(levels))!=len(levels):
        raise ValueError("input levels must be distinct")
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],earlier["target_parent"]):
        head,h,bind=representations(loaded,req,encoded,device,nfit)
        root_controls+=bind["extra_root_controls"];backbones+=len(h)
        embedding=model.get_input_embeddings()
        if embedding.weight.untyped_storage().data_ptr()==head.weight.untyped_storage().data_ptr():
            raise ValueError("two physical interventions require separately stored input and output weights")
        names=dict(model.named_parameters(remove_duplicate=False))
        input_name=next(k for k,v in names.items() if v is embedding.weight)
        visits=[]
        handle=embedding.register_forward_pre_hook(lambda m,args:visits.append(args[0].detach().cpu().tolist()))
        try:
            PanelReader(model,device,1).forward(torch.tensor([encoded[0]],device=device),True)
        finally:
            handle.remove()
        root_controls+=1
        if visits != [[encoded[0]]]:
            raise ValueError("expected the input embedding to receive the observed token sequence exactly once")
        src_index={w:j for j,w in enumerate(source["source_rows"])}
        columns=[src_index[m["source"]] for m in earlier["mappings"]]
        ids=[m["target"] for m in earlier["mappings"]]
        if len(ids)<4:raise ValueError("need at least four lexical row pairs for an independent type holdout")
        base=embedding.weight[ids].cpu().double().numpy()
        w0=head.weight[ids].cpu().double().numpy()
        source_base=np.asarray(source["input_role"]["original_embedding_rows"])[columns]
        source_delta=np.asarray(source["input_role"]["stored_input_delta"])[columns]
        expected=np.asarray(source["input_role"]["measured_total"])[:,columns]
        # The fit/holdout for lexical geometry uses token types. The later amplitude fit uses anchor documents.
        order=np.random.default_rng(req["lexical_seed"]).permutation(len(ids))
        cut=req["geometry_fit_rows"]
        if type(cut) is not int or not 1<=cut<len(ids):raise ValueError("request a nonempty fit and holdout of token types")
        fitted,held=order[:cut],order[cut:]
        a=source_base[fitted].mean(axis=0)
        b=base[fitted].mean(axis=0)
        align=ridge(source_base[fitted]-a,base[fitted]-b,req["ridge_fraction"])
        shuffled=ridge(source_base[fitted]-a,base[fitted[::-1]]-b,req["ridge_fraction"])
        ref=base[held]-b
        mask=np.ones_like(ref,dtype=bool)
        geometry=dict(aligned=_metrics(ref,(source_base[held]-a)@align,mask),
                      shuffled=_metrics(ref,(source_base[held]-a)@shuffled,mask),
                      fitted_source_ids=[earlier["mappings"][i]["source"] for i in fitted],
                      held_source_ids=[earlier["mappings"][i]["source"] for i in held])
        direction=source_delta@align
        axes=[dict(parameter=input_name,start=i*base.shape[1],stop=(i+1)*base.shape[1],direction=v.tolist())
              for i,v in zip(ids,direction,strict=True)]
        output=earlier["edit"]
        with WeightCoordinates(model,output["axes"],req["tile_elements"]) as j:
            j.apply(output["candidate_point"])
            if digest(j.receipts())!=output["expected_candidate_sha256"]:raise ValueError("frozen output row mismatch")
            dw=head.weight[ids].cpu().double().numpy()-w0
        valid=np.asarray(source["valid"],dtype=bool)[:,columns]
        # The target row must also be a canonical one-token continuation of the same text.
        from tokenizers import Tokenizer
        from .transport_readout import continuations
        tokenizer=Tokenizer.from_file(req["tokenizer"])
        for j,m in enumerate(earlier["mappings"]):
            valid[:,j]&=np.array([v==m["target"] for v in continuations(tokenizer,texts,encoded,m["surface"])])
        output_only=h@dw.T
        trials=[]
        held_predictions={}
        with WeightCoordinates(model,axes,req["tile_elements"]) as j:
            for level in levels:
                j.apply([level]*len(axes))
                if level:
                    _,hi,ib=representations(loaded,req,encoded,device,nfit)
                    root_controls+=ib["extra_root_controls"];backbones+=len(hi)
                else:
                    hi=h
                input_only=(hi-h)@w0.T
                interaction=(hi-h)@dw.T
                joint=input_only+output_only+interaction
                held_predictions[level]=joint[nfit:].copy()
                trials.append(dict(level=level,input_sha256=digest(j.receipts()),
                    fit_joint=_metrics(expected[:nfit],joint[:nfit],valid[:nfit]),
                    holdout_joint=_metrics(expected[nfit:],joint[nfit:],valid[nfit:]),
                    holdout_input_only=_metrics(expected[nfit:],input_only[nfit:],valid[nfit:]),
                    holdout_interaction_rms=float(np.sqrt(np.mean(interaction[nfit:][valid[nfit:]]**2)))))
        winner=min(trials,key=lambda r:r["fit_joint"]["rmse"])
        with WeightCoordinates(model,axes+output["axes"],req["tile_elements"]) as j:
            j.apply([winner["level"]]*len(axes)+output["candidate_point"])
            _,ha,cb=representations(loaded,req,encoded[nfit:],device,max(1,(len(encoded)-nfit)//2))
            root_controls+=cb["extra_root_controls"];backbones+=len(ha)
            joint_actual=ha@head.weight[ids].cpu().double().numpy().T-h[nfit:]@w0.T
            measured=_metrics(expected[nfit:],joint_actual,valid[nfit:])
            displacement=float(np.linalg.norm(embedding.weight[ids].cpu().double().numpy()-base))
            joint_signature=digest(j.receipts())
        four_cell_error=float(np.abs(joint_actual-held_predictions[winner["level"]]).max())
        if not np.isfinite(four_cell_error) or four_cell_error>req["max_control_error"]:
            raise ValueError("simultaneous physical readout disagrees with the four-cell decomposition")
    return dict(parent=earlier["target_parent"],source_edit=source["edits_sha256"],target_output_edit=output["expected_candidate_sha256"],
        anchor_sha256=digest(req["anchors"]),input_parameter=input_name,output_parameter=bind["head"],geometry=geometry,
        fit_selected_input_level=winner["level"],physical_joint_holdout=measured,physical_joint_sha256=joint_signature,
        physical_joint_relative_log_odds=relative_metrics(expected[nfit:],joint_actual,valid[nfit:]),
        output_only_relative_log_odds=relative_metrics(expected[nfit:],output_only[nfit:],valid[nfit:]),
        joint_max_abs_control_error=four_cell_error,stored_input_displacement_norm=displacement,
        output_only_holdout=_metrics(expected[nfit:],output_only[nfit:],valid[nfit:]),
        input_levels=trials,backbone_calls=backbones,dense_control_calls=root_controls,
        scope="separate target input/output interventions, fit amplitude on text-response anchors, score withheld anchors; no edit adopted")
