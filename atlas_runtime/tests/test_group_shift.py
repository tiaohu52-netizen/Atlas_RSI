"""Independent probability-space checks of the KL ball and physical paired measurements."""
from decimal import Decimal, localcontext
import math
from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.group_shift import group_shift
from atlas_runtime.resident_research import paired_shift


def normalized(values):
    d = [Decimal.from_float(float(w)) for w in values]
    total = sum(d)
    return [w/total for w in d]


def divergence(q, p):
    return sum(x*(x/y).ln() for x,y in zip(q,p) if x)


@pytest.mark.parametrize("prior,q1,losses", [
    ([.5,.5], ".75", [-3.,4.]),
    ([.5,.5], ".5000000000005", [0.,1.]),
    ([.8,.2], ".37", [-1e-180,3e-180]),
    ([.8,.2], ".37", [-1e308,1e308]),
    ([1.,1e-300], ".00025", [0.,1.]),
])
def test_known_bernoulli_endpoint_and_transmitted_witness(prior, q1, losses):
    # Bernoulli KL increases monotonically above the high-loss group's nominal
    # probability, so constructing the radius from q1 sets an analytic endpoint.
    with localcontext() as c:
        c.prec = 400
        p, x = normalized(prior), Decimal(q1)
        target = [1-x, x]
        radius = math.nextafter(float(divergence(target,p)), math.inf)
        out = group_shift(dict(enumerate(losses)), dict(enumerate(prior)), radius)
        q = normalized(out["witness"].values())
        real_kl = divergence(q, p)
        expected = sum(w*Decimal.from_float(z) for w,z in zip(target,losses))
        assert real_kl <= Decimal.from_float(radius)
        assert float(real_kl) == pytest.approx(out["witness_kl_nats"], rel=1e-14, abs=0.)
        assert Decimal.from_float(out["upper"]) >= expected
        assert out["witness_mean"] == pytest.approx(float(expected), rel=3e-14, abs=0.)
        assert abs(out["upper"] - out["witness_mean"]) <= max(abs(v) for v in losses)*1e-13


def test_rare_mass_cannot_disappear_at_a_smaller_radius():
    with localcontext() as c:
        c.prec = 400
        prior = {"common":1., "rare":1e-300}
        out = group_shift({"common":1.,"rare":0.}, prior, 1e-305)
        q, p = normalized(out["witness"].values()), normalized(prior.values())
        assert q[1] > 0 and divergence(q,p) <= Decimal.from_float(1e-305)
        assert float(divergence(q,p)) == pytest.approx(out["witness_kl_nats"], rel=1e-14, abs=0.)


def test_support_tied_maximum_and_exact_nominal_under_cancellation():
    z = group_shift({"a":1e300,"b":1e-12,"c":-1e300}, {"a":.25,"b":.5,"c":.25}, 0.)
    assert z["nominal"] == z["witness_mean"] == z["upper"] == 5e-13
    r = group_shift({"a":1.,"b":1.,"c":-3.,"absent":999.}, {"a":.2,"b":.2,"c":.6,"absent":0.}, 1.)
    assert r["witness"] == {"a":.5,"b":.5,"c":0.,"absent":0.} and r["upper"] == 1.
    assert r["witness_kl_nats"] == pytest.approx(-math.log(.4))


def test_three_group_bound_from_gibbs_inequality():
    # For losses log(q_i/p_i), E_r[loss] = KL(r||p) - KL(r||q).
    # At radius KL(q||p) the upper bound is attained by the declared q.
    p, q = [.5,.375,.125], [.125,.375,.5]
    values = [math.log(a/b) for a,b in zip(q,p)]
    radius = math.nextafter(.375*math.log(4.), math.inf)
    out = group_shift(dict(enumerate(values)), dict(enumerate(p)), radius)
    assert list(out["witness"].values()) == pytest.approx(q, abs=3e-15)
    assert out["upper"] == pytest.approx(.375*math.log(4.), abs=1e-15)


def model_study():
    class Image(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gain = torch.nn.Parameter(torch.tensor([2.]))
            self.calls = 0
        def forward(self, image):
            self.calls += 1
            return {"vision":{"levels":[self.gain * image]}}
    live = SimpleNamespace(model=Image(), device="cpu", weight_chain="parent")
    def row(target):
        return {"inputs":{"image":[[1.,2.],[3.,4.]]},"target":target}
    study = dict(groups={"near":[row([2.,4.])],"far":[row([6.,12.])]},
                 objective={"kind":"coordinate_mse","path":["vision","levels",0],"coordinates":[1,3]},
                 axes=[dict(parameter="gain")], reference_point=[-1.], candidate_point=[1.],
                 expected_weight_chain="parent", tile_elements=1, journal="cpu",
                 prior={"near":.5,"far":.5}, radii_nats=[0,.1])
    return live,study


def test_nonlanguage_coordinates_two_arms_and_rollback():
    live, study = model_study()
    result = paired_shift(live,study)
    assert result["changes"] == {"near":40.,"far":-40.}
    assert result["parent_weight_chain"] == "parent" and result["objective"] == study["objective"]
    assert result["reference_edits"][0]["after_digest"] != result["candidate_edits"][0]["after_digest"]
    assert {r["rows"] for r in result["panels"].values()} == {1}
    assert not result["committed"] and live.model.gain.item() == 2. and live.model.calls == 4
    with pytest.raises(ValueError, match="weight chain"):
        paired_shift(live, dict(study,expected_weight_chain="different-parent"))
    assert live.model.calls == 4
    with pytest.raises(ValueError, match="frozen edit receipts"):
        paired_shift(live, dict(study,expected_candidate_sha256="different-candidate"))
    assert live.model.gain.item() == 2.


def test_pairing_rejects_changed_rows_and_restores_nonzero_reference():
    live, study = model_study()
    first,second = study["groups"].values()
    class Changing:
        def __init__(self):
            self.arm = iter([first,second])
        def __iter__(self):
            return iter(next(self.arm))
    study["groups"] = dict(near=Changing(),far=second)
    with pytest.raises(ValueError, match="panel changed"):
        paired_shift(live,study)
    assert live.model.gain.item() == 2.
