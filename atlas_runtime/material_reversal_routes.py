"""Factor a policy contrast through the native readout and the changed upstream hidden states."""
import math

import numpy as np
import torch

from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .full_document_likelihood import _decomposition,_documents
from .material_reversal import leaves,validated_data
from .state_observations import collect,prefix_hidden,row_addresses
from .stream_training_loss import _inputs
from .transfer_fit import fixed_parent
from .weight_coordinates import WeightCoordinates


@torch.no_grad()
def routes(loaded,req,device):
    model=loaded.model; edit=req["edit"]; ref=req["bank"]
    if ref["parent_sha256"]!=edit["expected_base_digest"] or ref["edit_sha256"]!=edit["expected_candidate_sha256"]:
        raise ValueError("physical route experiment is bound to another intervention")
    if ref["panel_sha256"]!=req["document_file"]["sha256"]:raise ValueError("different external token panel")
    validated_data(req["document_file"])
    with np.load(validated_data(ref),allow_pickle=False) as bank:
        for key in ("parent_sha256","edit_sha256","panel_sha256"):
            if bank[key].item()!=ref[key]:raise ValueError("different measured "+key)
        names=bank["feature_names"].tolist(); levels=bank["amplitudes"].tolist()
        x=bank["features"]; old=bank["losses"]; all_ids=bank["document_ids"].tolist(); idx=bank["offsets"]
        for key in ("prefix_shape","sequence_block","vocab_block","padding_id"):
            if key in bank and bank[key].item()!=req.get(key,{"prefix_shape":"document","padding_id":0}.get(key)):
                raise ValueError("route measurement must match the bank numerical shape "+key)
    aa,ab=(leaves(p,names,x,"route contrast") for p in req["contrast"])
    if any(p["amplitudes"]!=levels for p in req["contrast"]):raise ValueError("different physical dose grids")
    ix={d:i for i,d in enumerate(all_ids)}
    docs=list(req["documents"])
    if len(set(docs))!=len(docs) or not docs or set(docs)-set(ix):raise ValueError("distinct measured documents required")
    tokens=dict((d,tok) for d,tok in _documents(req["document_file"]) if d in docs)
    positions={d:slice(idx[ix[d]],idx[ix[d]+1]) for d in docs}
    if set(docs)!=set(tokens) or any(len(tokens[d])-1!=s.stop-s.start for d,s in positions.items()):
        raise ValueError("token coordinates differ from response bank")
    used={float(a) for actions in (aa[1],ab[1]) for s in positions.values() for a in np.unique(actions[s])}
    seq,vocab=req["sequence_block"],req["vocab_block"]
    limit=req.get("context_limit",getattr(getattr(model,"config",None),"max_position_embeddings",None))
    tol=req["max_replay_error"]
    if not math.isfinite(tol) or tol<0:raise ValueError("finite nonnegative replay tolerance required")
    counter=dict(discovery_forwards=1,backbone_forwards=0,readout_target_positions=0,emitted_tokens=0)
    max_error=0.; observed={d:{} for d in docs}
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],edit["expected_base_digest"]),isolate_torch_rng(model):
        declaration,body,head=_decomposition(model,req,req["control_sequences"][0])
        rows=row_addresses(model,head,edit["axes"])
        embedding=model.get_input_embeddings() if hasattr(model,"get_input_embeddings") else None
        tied=embedding is not None and embedding.weight.data_ptr()==head.weight.data_ptr()
        def hidden(tok):
            ids=_inputs(model,{"input_ids":tok})[0]["input_ids"]
            h,count=prefix_hidden(body,ids[:,:-1],seq,req.get("prefix_shape","document"),limit,req.get("padding_id",0))
            counter["backbone_forwards"]+=count
            return h.detach().cpu(),ids[0].detach().cpu()
        def readout(h,ids):
            h=h.to(head.weight.device); ids=ids.to(h.device)
            counter["readout_target_positions"]+=len(h)
            return collect(h,head,ids[:-1],ids[1:],rows,None,seq_block=seq,vocab_block=vocab,with_features=False)[0]
        with WeightCoordinates(model,edit["axes"],req["tile_elements"],req.get("journal","disk")) as journal:
            def apply(a):
                journal.apply([a*v for v in edit["candidate_point"]])
                if a==1. and digest(journal.receipts())!=edit["expected_candidate_sha256"]:
                    raise ValueError("physical unit direction differs from frozen intervention")
            # Establish the unit identity even when neither controller selects it in a small panel.
            apply(1.); apply(0.)
            parents={d:hidden(tokens[d]) for d in docs}
            baseline={d:readout(*parents[d]) for d in docs}
            for d in docs:
                s=positions[d]
                max_error=max(max_error,float(abs(baseline[d]-old[s,levels.index(0.)]).max()))
                observed[d][0.]=np.zeros((len(baseline[d]),3))
            for alpha in sorted(used-{0.}):
                apply(alpha)
                changed={d:hidden(tokens[d])[0] for d in docs}
                direct={d:readout(*parents[d]) for d in docs}
                both={d:readout(changed[d],parents[d][1]) for d in docs}
                apply(0.)
                for d,s in positions.items():
                    upstream=readout(changed[d],parents[d][1])
                    interact=both[d]-direct[d]-upstream+baseline[d]
                    observed[d][alpha]=np.column_stack((direct[d]-baseline[d],upstream-baseline[d],interact))
                    max_error=max(max_error,float(abs(both[d]-old[s,levels.index(alpha)]).max()))
    if max_error>tol: raise ValueError(f"physical route replay exceeds tolerance: {max_error} vs {tol}")
    documents={}; closure=0.
    for d,s in positions.items():
        j=np.arange(s.stop-s.start)
        def selected(acts):
            out=np.zeros((len(j),3))
            for alpha in np.unique(acts):
                mask=acts==alpha; out[mask]=observed[d][alpha][mask]
            return out
        pairs=selected(aa[1][s])-selected(ab[1][s])
        contrast=old[s][j,[levels.index(a) for a in aa[1][s]]]-old[s][j,[levels.index(a) for a in ab[1][s]]]
        closure=max(closure,float(abs(pairs.sum(1)-contrast).max()))
        out,up,inter=pairs.mean(0)
        documents[d]=dict(targets=len(j),paired=float(contrast.mean()),readout_only=float(out),upstream_only=float(up),
                          interaction=float(inter),symmetric_upstream=float(up+.5*inter),symmetric_readout=float(out+.5*inter))
    if closure>2*tol+1e-12:raise ArithmeticError("independent factorial route measurements do not close")
    return dict(documents=documents,max_abs_original_endpoint_error=max_error,
                max_abs_contrast_closure_error=closure,parent_restored=True,observed_amplitudes=sorted(used),resources=counter,
                native_readout=declaration,tied_input_output_storage=bool(tied),identity=ref)
