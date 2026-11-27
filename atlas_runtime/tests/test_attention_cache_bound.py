from decimal import Decimal, localcontext
from fractions import Fraction
import math

import pytest
import torch

from atlas_runtime.attention_cache_bound import attention_cache_bound
from atlas_runtime.attention_cache_bound_interval import score_intervals


def test_two_keys_attain_both_envelopes_at_the_hilbert_extremum():
    result = attention_cache_bound([[1]], [[0], [-1.5]], [[0.,0.], [3.,4.]], scale=1.,
                                  decoded_key=[[0], [1.5]], key_block=1)
    row = result["rows"][0]
    with localcontext() as ctx:
        ctx.prec = 70
        e = Decimal("1.5").exp()
        exact = (e-1)/(e+1)
        assert Decimal.from_float(row["bound"]["tv_upper"]) >= exact
        assert Decimal.from_float(row["bound"]["context_l2_upper"]) >= 5*exact
    assert row["observed"]["tv"] == pytest.approx(float(exact), abs=1e-14)
    assert row["observed"]["context_l2"] == pytest.approx(5*float(exact), abs=1e-14)
    assert row["bound"]["context_l2_upper"] - row["observed"]["context_l2"] < 2e-13
    assert row["bound"]["max_value_error_upper"] == 0


def test_mask_excludes_extreme_values_and_empty_rows_keep_their_coordinates():
    query = [[2.], [3.], [1.]]
    key, value = [[0.], [1.], [math.nan]], [[0.,0.], [1.,2.], [math.inf, 3.]]
    altered = [[3.,4.], [4.,6.], [math.nan, math.nan]]
    result = attention_cache_bound(query, key, value, scale=.75, decoded_value=altered,
        mask=[[True,True,False], [False,False,False], [True,True,True]],
        bias=[[0,0,0], [0,0,0], [0,-math.inf,-math.inf]], key_block=2)
    a, empty, c = result["rows"]
    for row in (a, c):
        assert row["bound"]["tv_upper"] == row["observed"]["tv"] == 0
        assert row["observed"]["context_l2"] == pytest.approx(5, abs=1e-14)
        assert 5 <= row["bound"]["context_l2_upper"] <= 5+2e-14
    assert empty["coordinates"] == [1] and empty["status"] == "undefined" and "observed" not in empty
    assert c["visible_keys"] == 1
    assert result["visible_pairs"] == 3


def test_constant_decoded_value_shift_does_not_inherit_probability_normalization_error():
    row = attention_cache_bound([[1.]], [[0.], [.3]], [[0.], [0.]], scale=1.,
                                decoded_value=[[1.], [1.]], return_contexts=True)["rows"][0]
    assert row["bound"]["context_l2_upper"] == row["observed"]["context_l2"] == 1.
    assert row["observed"]["context_l2_excess"] == 0.
    assert row["observed"]["decoded_context"] == [1.]


def test_layout_gqa_mapping_ranges_and_chunking_match_independent_dense_attention():
    rng = torch.Generator().manual_seed(308)
    def rnd(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.float64)
    # Physical order [batch, position, head, feature]. The explicit KV map is deliberately nonmonotonic.
    q, k, v = rnd(2, 3, 4, 5), rnd(2, 7, 2, 5), rnd(2, 7, 2, 6)
    shifted_k, shifted_v = k + .4*rnd(*k.shape), v + .3*rnd(*v.shape)
    mapping = [1,0,1,0]
    config = dict(scale=-.37, decoded_key=shifted_k, decoded_value=shifted_v,
        layouts={name:[0,2,1,3] for name in ("query","key","value")}, kv_head_map=mapping, head_axis=1,
        key_ranges=[[0,3],[1,5],[3,7]], return_contexts=True)
    results = [attention_cache_bound(q,k,v, key_block=n, **config)["rows"] for n in (2, 30)]
    for row, other in zip(*results):
        b, h, i = row["coordinates"]
        l, r = config["key_ranges"][i]
        project = lambda kk, vv: ((kk[b,l:r,mapping[h]] @ q[b,i,h]) * config["scale"]).softmax(0) @ vv[b,l:r,mapping[h]]
        a, a2 = project(k,v), project(shifted_k,shifted_v)
        x = row["observed"]
        assert torch.allclose(torch.tensor(x["context"],dtype=torch.float64),a,atol=1e-14)
        assert torch.allclose(torch.tensor(x["decoded_context"],dtype=torch.float64),a2,atol=1e-14)
        assert x["context_l2"] == pytest.approx(torch.linalg.norm(a2-a).item(),abs=1e-14)
        assert x["tv_excess"] == 0 and x["context_l2_excess"] == 0
        assert x["context_l2"] == pytest.approx(other["observed"]["context_l2"],abs=1e-14)
        assert row["bound"] == other["bound"]
    with pytest.raises(ValueError,match="key/value head"):
        attention_cache_bound(q,k,v,**dict(config,kv_head_map=[3,0,1,0]))
    with pytest.raises(ValueError,match="shapes must agree"):
        attention_cache_bound([[1.,2.]], [[1.]], [[1.]], scale=1)
    with pytest.raises(ValueError,match="boolean"):
        attention_cache_bound([[1.]], [[1.]], [[1.]], scale=1, mask=[1.0])


def test_outward_dot_bounds_contain_exact_rational_inputs_despite_cancellation():
    q = torch.tensor([2.**54, 1., -2.**54, .17, -.43],dtype=torch.float64)
    k = torch.tensor([[0.,0.,0.,1.1,-.97],[0.,0.,0.,.11,-.3]],dtype=torch.float64)
    k2 = torch.tensor([[1.,1.,1.,1.18,-.93],[0.,0.,0.,.12,-.29]],dtype=torch.float64)
    for scale in (-.83,0.,1.):
        lo, hi = score_intervals(q,k,k2,torch.tensor(scale,dtype=torch.float64))
        for i in range(len(k)):
            exact = Fraction(scale)*sum(Fraction(float(t))*(Fraction(float(b))-Fraction(float(a)))
                               for t,a,b in zip(q,k[i],k2[i]))
            assert Fraction(lo[i].item()) <= exact <= Fraction(hi[i].item())
    one = attention_cache_bound(q[None],k,[[0.],[1.]],decoded_key=k2,scale=1.,observe=False)["rows"][0]
    assert one["bound"]["score_oscillation_upper"] >= 1 and "observed" not in one


def test_worker_reads_named_safetensors_and_bound_only_does_no_forward(tmp_path):
    from safetensors.torch import save_file
    from python.worker_op_attention_cache_bound import op_attention_cache_bound
    f = tmp_path/"local.safetensors"
    save_file({"q":torch.ones(1,1),"k":torch.ones(2,1),"v":torch.ones(2,2)},str(f))
    result = op_attention_cache_bound(None,dict(safetensors=str(f),tensor_names=dict(query="q",key="k",value="v"),
                                               scale=1.,observe=False))[0]["done"]
    rb = result["output"]["value"]["rows"][0]
    assert result["n_forward"]==0 and result["n_rows"]==1
    assert rb["bound"]["context_l2_upper"] == 0 and "observed" not in rb


@pytest.mark.parametrize("factor", [1.e-200, 1.e200])
def test_value_bound_when_only_the_norm_itself_is_representable(factor):
    row = attention_cache_bound([[1]],[[0.]],[[0.,0.]],scale=1.,decoded_value=[[3*factor,4*factor]])["rows"][0]
    assert 1. <= row["bound"]["context_l2_upper"] / (5*factor) < 1. + 1.e-14
    assert row["observed"]["context_l2"] / (5*factor) == pytest.approx(1.)
