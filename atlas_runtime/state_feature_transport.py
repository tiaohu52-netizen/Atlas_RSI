"""Observe prefix-only controller features and fit marginal scale correspondences without outcomes."""
import numpy as np

from .cooperative_lineage import digest
from .state_observations import DIRECTION_FEATURE,DIRECTION_UNDETERMINED,DIRECTION_UNDETERMINED_REASON,undetermined_direction


def transform(mapping,names,values):
    """Convert target parent-state feature scales to the source controller's scales."""
    x=np.asarray(values)
    if x.ndim!=2 or x.shape[1]!=len(names) or len(set(names))!=len(names) or not np.isfinite(x).all():
        raise ValueError("supply a matrix with one finite column per distinct feature")
    if set(names)!=set(mapping["columns"]):
        raise ValueError("feature mapping is missing a column or names a different observation surface")
    undetermined=undetermined_direction(x,names)
    out=x.astype(np.float64,copy=True)
    for i,name in enumerate(names):
        rule=mapping["columns"][name]
        if rule["status"]=="target_constant":
            # No target ranks are observed, so there is no identified scaling on this coordinate.
            if name==DIRECTION_FEATURE and rule.get("observed_value")==DIRECTION_UNDETERMINED:
                raise ValueError("the direction scale was identified from an undetermined reading; there is no map")
            continue
        if rule["status"]!="rank_map":
            raise ValueError("unknown feature mapping method")
        tx=np.asarray(rule["target_knots"]);sy=np.asarray(rule["source_knots"])
        if (len(tx)<2 or len(tx)!=len(sy) or not np.isfinite(tx).all() or not np.isfinite(sy).all()
                or not (np.diff(tx)>0).all() or not (np.diff(sy)>=0).all()):
            raise ValueError("quantile map requires finite monotone knots")
        if name==DIRECTION_FEATURE:
            # The named state travels with the reading: an undetermined direction has no scale to map.
            if np.any(tx==DIRECTION_UNDETERMINED):
                raise ValueError("the direction scale was fitted on an undetermined reading; there is no map")
            judged=~undetermined["mask"]
            out[judged,i]=np.interp(x[judged,i],tx,sy)
            out[~judged,i]=DIRECTION_UNDETERMINED
        else:
            out[:,i]=np.interp(x[:,i],tx,sy)
    return out


def calibrate(source,target,knots):
    if source["anchor_sha256"]!=target["anchor_sha256"] or source["fit_count"]!=target["fit_count"]:
        raise ValueError("different paired anchor texts or mapping split")
    if type(knots) is not int or not 2<=knots<=source["fit_count"]:
        raise ValueError("choose a quantile grid within the number of mapping fit anchors")
    names=source["feature_names"]
    if len(set(names))!=len(names) or set(names)!=set(target["feature_names"]):
        raise ValueError("different controller feature surfaces")
    y=np.asarray(source["values"],dtype=np.float64)
    x=np.asarray(target["values"],dtype=np.float64)[:,[target["feature_names"].index(n) for n in names]]
    n=source["fit_count"]
    if (x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=len(names) or not 0<n<len(x) or
            not np.isfinite(y).all() or not np.isfinite(x).all()):
        raise ValueError("require finite aligned anchor matrices and an independent holdout")
    # A direction reading that is a named state has no scale to fit. It leaves the direction map
    # and is counted, so the map states the readings it was identified from.
    unusable=undetermined_direction(y,names)["mask"]|undetermined_direction(x,names)["mask"]
    probabilities=np.linspace(0,1,knots)
    columns={}
    diagnostics={}
    excluded={}
    for j,name in enumerate(names):
        if name==DIRECTION_FEATURE:
            fit_rows=~unusable[:n];hold_rows=~unusable[n:]
            if not fit_rows.any():
                raise ValueError("the direction scale has no determined reading in the fit split; there is no map")
            excluded[name]=dict(fit=int(np.count_nonzero(~fit_rows)),
                                holdout=int(np.count_nonzero(~hold_rows)))
        else:
            fit_rows=np.ones(n,dtype=bool);hold_rows=np.ones(len(x)-n,dtype=bool)
        tx=np.quantile(x[:n,j][fit_rows],probabilities)
        distinct,first,counts=np.unique(tx,return_index=True,return_counts=True)
        if len(distinct)==1:
            columns[name]={"status":"target_constant","observed_value":float(distinct[0])}
        else:
            # Repeated empirical quantiles have uncertain ranks; use the midpoint of that rank interval.
            ranks=(probabilities[first]+probabilities[first+counts-1])*.5
            sy=np.quantile(y[:n,j][fit_rows],ranks)
            columns[name]=dict(status="rank_map",target_knots=distinct.tolist(),source_knots=sy.tolist())
        if name in excluded:
            columns[name]["undetermined_excluded"]=excluded[name]["fit"]
    mapping=dict(columns=columns,source_parent=source["parent_sha256"],source_edit=source["edit_sha256"],
                 target_parent=target["parent_sha256"],target_edit=target["edit_sha256"],anchor_sha256=source["anchor_sha256"],
                 fit_count=n,requested_knots=knots,interpolation="linear, clamp beyond fit endpoints; tied quantiles use midrank; unidentified constant target passes through")
    profile_keys=("prefix_shape","sequence_block","vocab_block","projection_history","padding_id","context_limit")
    mapping["source_observation_profile"]={k:source[k] for k in profile_keys if k in source}
    mapping["target_observation_profile"]={k:target[k] for k in profile_keys if k in target}
    mapped=transform(mapping,names,x[n:])
    for j,name in enumerate(names):
        if name in excluded:
            fit_rows=~unusable[:n];hold_rows=~unusable[n:]
        else:
            fit_rows=np.ones(n,dtype=bool);hold_rows=np.ones(len(x)-n,dtype=bool)
        a,b,c=x[n:,j][hold_rows],y[n:,j][hold_rows],mapped[:,j][hold_rows]
        old=float(np.sqrt(np.mean((a-b)**2)))
        new=float(np.sqrt(np.mean((c-b)**2)))
        corr=float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None
        entry=dict(raw_rmse=old,mapped_rmse=new,improved=new<old,paired_context_correlation=corr,
            target_holdout_outside_fit=int(((a<x[:n,j][fit_rows].min())|(a>x[:n,j][fit_rows].max())).sum()))
        if name in excluded:
            entry["undetermined_excluded"]=excluded[name]["holdout"]
        diagnostics[name]=entry
    return dict(mapping=mapping,holdout=diagnostics,holdout_anchors=len(x)-n,map_sha256=digest(mapping),
                undetermined=dict(feature=DIRECTION_FEATURE,marker=DIRECTION_UNDETERMINED,
                                  fit_excluded=excluded.get(DIRECTION_FEATURE,{}).get("fit",0),
                                  holdout_excluded=excluded.get(DIRECTION_FEATURE,{}).get("holdout",0),
                                  reason=DIRECTION_UNDETERMINED_REASON))


def observe(loaded,req,device):
    import torch
    from .cooperative_measure import isolate_torch_rng
    from .full_document_likelihood import _decomposition
    from .state_observations import FEATURES,collect,row_addresses,prefix_hidden,padded_prefix
    from .stream_training_loss import _inputs
    from .transfer_fit import fixed_parent
    from .transfer_gradients import PanelReader
    from .transport_readout import _initialize
    from .weight_coordinates import WeightCoordinates

    texts,nfit,tok,encoded,tok_hash=_initialize(req)
    edit=req["edit"]; model=loaded.model; measurements=[];checks=[];window_checks=[]
    window=req.get("projection_history")
    if window is not None and (type(window) is not int or window<2):
        raise ValueError("lagged trajectory features need at least two projected positions")
    projected=0
    mode=req.get("prefix_shape","document")
    limit=req.get("context_limit",getattr(getattr(model,"config",None),"max_position_embeddings",None))
    padding=req.get("padding_id",0)
    backbone_calls=0
    with torch.no_grad(), fixed_parent(loaded,req["fingerprint_chunk_bytes"],edit["expected_base_digest"]),isolate_torch_rng(model):
        declaration,features,head=_decomposition(model,req,encoded[0])
        rows=row_addresses(model,head,edit["axes"]);original=head.weight[rows].clone()
        with WeightCoordinates(model,edit["axes"],req["tile_elements"]) as journal:
            journal.apply(edit["candidate_point"])
            if digest(journal.receipts())!=edit["expected_candidate_sha256"]:
                raise ValueError("different stored direction for state scale calibration")
            delta=(head.weight[rows].double()-original.double()).float()
        reader=PanelReader(model,device,1)
        for index,prefix in enumerate(encoded):
            kw,_,_,_=_inputs(model,{"input_ids":prefix})
            ids=kw["input_ids"]
            h,calls=prefix_hidden(features,ids,req["sequence_block"],mode,limit,padding)
            h=h.to(head.weight.device)
            backbone_calls+=calls
            if index in (0,nfit):
                context=padded_prefix(ids,req["sequence_block"],limit,padding) if mode=="fixed_blocks" else ids
                raw=reader.forward(context, False)[0,ids.shape[1]-1]
                matched=features(context)
                backbone_calls+=1
                error=float((raw.double()-head(matched)[0,ids.shape[1]-1].double()).abs().max())
                if not np.isfinite(error) or error>req["max_control_error"]:
                    raise ValueError("native readout disagrees with anchor feature projection")
                checks.append(error)
            keep=slice(-window,None) if window is not None else slice(None)
            tokens=ids[0].to(h.device)
            _,x=collect(h[keep],head,tokens[keep],None,rows,delta,seq_block=req["sequence_block"],
                        vocab_block=req["vocab_block"],with_features=True)
            projected+=len(h[keep])
            if window is not None and index in (0,nfit):
                _,dense=collect(h,head,tokens,None,rows,delta,seq_block=req["sequence_block"],
                                vocab_block=req["vocab_block"],with_features=True)
                error=float(np.abs(x[-1]-dense[-1]).max())
                if not np.isfinite(error) or error>req["max_feature_error"]:
                    raise ValueError("abbreviated final-state observation differs from full-prefix features")
                window_checks.append(error)
                projected+=len(h)
            measurements.append(x[-1].tolist())
    return dict(parent_sha256=edit["expected_base_digest"],edit_sha256=edit["expected_candidate_sha256"],
                tokenizer_sha256=tok_hash,feature_names=list(FEATURES),values=measurements,
                anchor_sha256=digest(req["anchors"]),fit_count=nfit,backbone_calls=backbone_calls,
                projected_positions=projected,backbone_input_positions=sum(len(v) for v in encoded),
                prefix_shape=mode,sequence_block=req["sequence_block"],vocab_block=req["vocab_block"],padding_id=padding,context_limit=limit,
                projection_history=window,final_feature_control_errors=window_checks,
                parent_restored=True,external_targets_read=0,dense_control_errors=checks)
