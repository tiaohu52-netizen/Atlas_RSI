"""Test a transported attention-probability ambiguity by a real boundary query-weight intervention."""
from contextlib import ExitStack
from copy import copy
from itertools import combinations

import torch

from .attention_coordinate_weights import Projection
from .attention_identifiability import certificate
from .cache_intervention import _native_forward, _tokens, distribution_change
from .cache_intervention_layout import cache_tensors, fork_cache, isolated, observe
from .cooperative_lineage import digest
from .transfer_fit import fixed_parent


def _read(model, ids, parent, slots, spec):
    data = {}
    q = model.get_submodule(spec["query"]["module"])
    out = model.get_submodule(spec["writer"]["module"])
    att = model.get_submodule(spec["attention_module"])
    def query(m,args,ret):
        data["input"] = args[0][0,-1].detach().double().cpu()
        data["query"] = ret[0,-1,spec["query"]["indices"]].detach().double().cpu()
    def content(m,args):
        data["head"] = args[0][0,-1,spec["writer"]["indices"]].detach().double().cpu()
    def attention(m,args,kwargs,ret):
        p = ret[spec["attention_output"]]
        if not torch.is_tensor(p) or p.ndim != 4:
            raise ValueError("the declared output must expose actual [batch, head, query, visible key] weights")
        data["p"] = p[0,spec["query_head"],-1].detach().double().cpu()
        dim = len(spec["query"]["indices"])
        rotation = torch.eye(dim, dtype=torch.float64)
        if spec.get("rotary"):
            item = spec["rotary"]
            cos, sin = kwargs[item["argument"]]
            cos, sin = (x[0,-1].detach().double().cpu() for x in (cos,sin))
            indices = [i for plane in item["pairs"] for i in plane]
            if len(indices) != len(set(indices)) or set(indices) != set(range(len(cos))) or len(cos)>dim:
                raise ValueError("rotation planes must cover the observed rotated coordinates exactly once")
            for i,j in item["pairs"]:
                rotation[i,i],rotation[j,j]=cos[i],cos[j]
                rotation[i,j],rotation[j,i]=-sin[i],sin[j]
        data["rotation"] = rotation
        data["scale"] = float(getattr(m,spec["scaling_attribute"]))
    with ExitStack() as hooks:
        hooks.callback(q.register_forward_hook(query).remove)
        hooks.callback(out.register_forward_pre_hook(content).remove)
        hooks.callback(att.register_forward_hook(attention,with_kwargs=True).remove)
        logits, past = _native_forward(model, ids, isolated(parent,cache_tensors,slots,{},fork_cache), True)
    read = observe(cache_tensors,past)
    for name in ("key","value"):
        t = read[spec["layer"],name].permute(spec["cache_axes"])
        data[name] = t[0,spec["kv_head"]].double().cpu()
    if len(data["key"]) != len(data["p"]) or len(data["value"]) != len(data["p"]):
        raise ValueError("visible attention and materialized KV positions need matching support")
    data["logits"] = logits
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite logits at a query-witness boundary")
    return data


def _witness(model, tokens, spec, block):
    _, cache = _native_forward(model,tokens[:,:-1],None,True)
    slots = observe(cache_tensors,cache)
    old = _read(model,tokens[:,-1:],cache,slots,spec)
    p,k,v = old["p"],old["key"],old["value"]
    if not torch.isfinite(p).all() or (p<0).any() or p.sum()<=0:
        raise ValueError("invalid observed parent attention probabilities")
    pairs = [(i,j) for i,j in combinations(range(len(p)),2) if torch.equal(v[i],v[j]) and p[i]!=p[j]]
    if not pairs:
        return dict(status="no_distinct_probabilities_on_equal_value_pair",forwards=2)
    i,j = max(pairs,key=lambda pair:float(abs(p[pair[0]]-p[pair[1]])))
    rank = certificate(k.tolist(),v.tolist())
    score_basis = old["scale"]*(k@old["rotation"])
    scores = score_basis@old["query"]
    target_scores = scores.clone()
    target_scores[[i,j]] = scores[[j,i]]
    centered = score_basis-score_basis.mean(0)
    change = torch.linalg.lstsq(centered,target_scores-scores,driver="gelsd").solution
    target = p.clone()
    target[[i,j]] = p[[j,i]]
    # On the actually consumed hidden vector h, this is the least-Frobenius affine weight
    # displacement solving DeltaW h = Deltaq. Actual native stores may round these entries.
    h = old["input"]
    if not h.square().sum() or not torch.isfinite(change).all():
        raise ValueError("query displacement requires a nonzero finite affine input")
    delta = change[:,None]*h[None,:]/h.square().sum()
    try:
        physical_delta = delta.movedim(0,block.axis).to(block.params[0].device)
        block.write(block.params[0], block.original[0].double() + physical_delta)
        displacement = block.params[0].index_select(block.axis,block.ix).double()-block.original[0].double()
        after = _read(model,tokens[:,-1:],cache,slots,spec)
    finally:
        block.restore()
    if not torch.equal(k,after["key"]) or not torch.equal(v,after["value"]) or not torch.equal(h,after["input"]):
        raise ValueError("the intervention also changed keys, values or incoming hidden state")
    replay = _read(model,tokens[:,-1:],cache,slots,spec)
    actual = after["p"]
    if not torch.equal(replay["logits"],old["logits"]) or not torch.equal(replay["p"],p):
        errors = {name:float((replay[name]-old[name]).abs().max()) for name in ("query","p","head","logits")}
        raise ValueError(f"parent boundary failed after restoring the physical weights: {errors}")
    numeric_target = torch.softmax(score_basis@(old["query"]+change), 0)
    target_probability = scores.softmax(0)
    target_probability[[i,j]] = target_probability[[j,i]]
    return dict(status="measured",forwards=4, visible_positions=len(p),exact_affine_key_rank=rank["affine_key_rank"],
                exact_simplex_nullity=rank["simplex_nullity"],zero_based_pair=[i,j], parent_pair=p[[i,j]].tolist(),
                target_pair=target[[i,j]].tolist(), actual_pair=actual[[i,j]].tolist(),
                parent_attention_mass=float(p.sum()), actual_attention_mass=float(actual.sum()),
                target_tv=float(.5*((p-target)/p.sum()).abs().sum()),
                measured_tv=float(.5*(p/p.sum()-actual/actual.sum()).abs().sum()),
                attention_l1_error=float((target-actual).abs().sum()),
                analytical_mean_equal_by_identical_rows=True,
                parent_qk_formula_max_probability_error=float((p-scores.softmax(0)).abs().max()),
                parent_probability_times_value_error=float((p@v-old["head"]).abs().max()),
                actual_probability_times_value_error=float((actual@v-after["head"]).abs().max()),
                continuous_query_target_probability_max_error=float((numeric_target-target_probability).abs().max()),
                continuous_query_delta_norm=float(change.norm()), stored_weight_delta_frobenius=float(displacement.norm()),
                stored_weight_delta_sha256=digest(displacement.cpu().tolist()),
                parent_vs_actual_head_max_abs=float((old["head"]-after["head"]).abs().max()),
                parent_vs_actual_logits=distribution_change(old["logits"],after["logits"]),
                stored_keys_and_values_equal=True, parent_boundary_replayed=True)


@torch.no_grad()
def measure(loaded, req, device):
    spec, model = req["query_witness"], loaded.model
    docs = req["documents"]
    if not docs or len({d["id"] for d in docs}) != len(docs):
        raise ValueError("provide identified documents")
    attention = model.get_submodule(spec["attention_module"])
    cfg = getattr(attention,"config",None)
    if cfg is None or not hasattr(cfg,"_attn_implementation"):
        raise NotImplementedError("needs_backend: configure an attention implementation exposing probabilities")
    if sorted(spec["cache_axes"]) != [0,1,2,3]:
        raise ValueError("provide batch,head,position,coordinate cache axes")
    rows = []
    with fixed_parent(loaded, req["fingerprint_chunk_bytes"], req.get("expected_parent")) as parent:
        exposed = copy(cfg)
        exposed._attn_implementation = spec["implementation"]
        try:
            attention.config = exposed
            block = Projection(model,spec["query"],False)
            for doc in docs:
                ids = _tokens(doc["tokens"],device)
                if ids.shape[0]!=1 or ids.shape[1]<2:
                    raise ValueError("one causal prefix of length at least two per intervention")
                rows.append(dict(document=doc["id"], material=doc.get("material"), **_witness(model,ids,spec,block)))
        finally:
            attention.config = cfg
    return dict(parent_sha256=parent,restored_parent=True,attention_implementation=spec["implementation"],
                forwards=sum(r["forwards"] for r in rows), emitted_tokens=0, documents=rows)

