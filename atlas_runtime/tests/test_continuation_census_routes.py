from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from atlas_runtime.continuation_census import census
from atlas_runtime.tests.test_parameter_carriers import Tied,candidate


@pytest.mark.parametrize("other_path",[False,True])
def test_route_census_matches_untied_direct_model_calls_and_restores(other_path):
    m=Tied(other_path)
    edit=candidate(m)
    req=dict(prefix=[1],edit=edit,first_token_batch=3,single_row_controls=[0,2,6],max_paths=49,
             fingerprint_chunk_bytes=64,tile_elements=2,tied_routes={"max_reconstructed_score_error":1e-12})
    actual=census(SimpleNamespace(model=m,manifest={}),req,"cpu")
    old=m.emb.weight.detach().clone()
    changed=old.clone()
    changed[2]+=torch.tensor(edit["axes"][0]["direction"],dtype=old.dtype)
    def joint(up,output):
        def prob(seq):
            ix=torch.tensor(seq)
            position_offset=torch.tensor(len(seq)-1,dtype=torch.long)*.03
            h=torch.tanh(up[ix].sum(0)+position_offset)
            if other_path:
                h+=up[2]*.5
            return F.linear(h,output,m.out.bias).softmax(0)
        return torch.stack([p*prob([1,i]) for i,p in enumerate(prob([1]))])
    parent=joint(old,old)
    def tv(up,out):
        return (parent-joint(up,out)).abs().sum().item()/2
    assert actual["joint_tv"]==pytest.approx(tv(changed,changed),abs=1e-14)
    routes=actual["tied_routes"]
    assert routes["arms"]["upstream_only"]["joint_tv"]==pytest.approx(tv(changed,old),abs=1e-14)
    assert routes["arms"]["readout_only"]["joint_tv"]==pytest.approx(tv(old,changed),abs=1e-14)
    assert (routes["max_abs_pre_readout_hidden_change"]["no_edited_row"]>0)==other_path
    assert sum(g["tokens"] for g in routes["first_token_groups"].values())==7
    assert torch.equal(m.emb.weight,old)
