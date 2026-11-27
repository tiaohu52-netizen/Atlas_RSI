import hashlib
import math

import pytest
import torch

from atlas_runtime.live_distribution import measure, score_digest
from atlas_runtime.parameter_edit import ParameterEditSpec, apply_parameter_edit
from atlas_runtime.tests.test_worker_live import PrefixModel, at, station


@pytest.mark.parametrize("chunk", [1, 7, 50])
def test_entropy_likelihood_and_cross_revision_kl_match_dense(chunk):
    gen = torch.Generator().manual_seed(117)
    old = torch.randn(78, dtype=torch.float64, generator=gen)[::2]
    row = torch.randn(78, dtype=torch.float64, generator=gen)[::2] + 1e12
    logp, logq = old.log_softmax(0), row.log_softmax(0)
    r = measure(row, 33, chunk, old)
    assert r["largest_tile_elements"] == min(len(row), chunk)
    assert r["chunks"] == math.ceil(len(row)/chunk)
    assert r["selected_nll_nats"] == pytest.approx(-logq[33].item(), abs=1e-12)
    assert r["entropy_nats"] == pytest.approx(float(-(logq.exp()*logq).sum()), abs=1e-12)
    assert r["kl_reference_to_current_nats"] == pytest.approx(float((logp.exp()*(logp-logq)).sum()), abs=1e-12)
    assert score_digest(row, chunk) == hashlib.sha256(row.contiguous().numpy().tobytes()).hexdigest()


def test_causal_intervention_and_correction_share_one_boundary(monkeypatch):
    net = PrefixModel()
    request, calls = station(net,monkeypatch)
    state = request("open", model="fixture", input_ids=[0,1], observe={"vocab_chunk_size":2})
    first = request("peek", **at(state), reference_token=2)
    stepped = request("step", **at(first))
    assert first["position"] == 0 and stepped["prediction_reused"] and len(net.calls)==1
    before = request("peek", **at(stepped), distribution_reference="capture", include_logits=True)
    def scale(state, value):
        return request("edit", **at(state), metric_inline_limit=1, journal_chunk_bytes=9,
                       edits=[dict(parameter="readout.weight", op="scale", value=value)])
    child = scale(before,.5)
    assert child["edits"][0]["rollback_storage"]["largest_transfer_bytes"] == 8
    after = request("peek", **at(child), distribution_reference="compare", include_logits=True)
    a,b = (torch.tensor(r["logits"], dtype=torch.float64).log_softmax(0) for r in [before,after])
    assert after["distribution"]["kl_reference_to_current_nats"] == pytest.approx((a.exp()*(a-b)).sum().item())
    assert after["distribution"]["kl_reference_to_current_nats"] > 0
    restored = scale(after, 2)
    corrected = request("peek", **at(restored), distribution_reference="compare", include_logits=True)
    assert corrected["logits"] == before["logits"] and corrected["distribution"]["kl_reference_to_current_nats"] == 0.
    assert corrected["tokens"] == after["tokens"] == before["tokens"]
    assert before["forward"] == "decode" and after["forward"] == corrected["forward"] == "prefill"
    progressed = request("step", **at(corrected))
    assert progressed["prediction_reused"] and progressed["token"]==before["token"]
    assert net.calls == [(2,False),(1,True),(3,False),(3,False)]
    with pytest.raises(ValueError,match="capture"):
        request("peek", **at(progressed), distribution_reference="compare")
    assert calls["load"] == ["fixture"]


def test_returned_logit_positions_follow_declared_capability(monkeypatch):
    class Tail(PrefixModel):
        def forward(self, input_ids, past_key_values=None, use_cache=False, logits_to_keep=0):
            o = super().forward(input_ids, past_key_values, use_cache)
            o.logits=o.logits[:, -logits_to_keep:]
            return o
    for requested, size in [(True,1),(False,3)]:
        request,_=station(Tail(),monkeypatch)
        state=request("open", model="tail",input_ids=[0,1,0],observe={"last_position_only":requested})
        observed=request("peek",**at(state),include_logits=True)
        assert observed["logits"] == [7.,1.,-1.]
        assert observed["readout_storage"]["returned_logits_shape"] == [1,size,3]
        assert observed["readout_storage"]["retained_prediction_bytes"] == 12
        state=request("peek",**at(observed),distribution_reference="capture")
        released=request("peek",**at(state),distribution_reference="release")
        assert state["reference_storage_bytes"] == 12 and released["reference_storage_bytes"] == 0


@pytest.mark.parametrize("commit", [False, True])
def test_disk_journal_keeps_exact_stored_bits_and_bounds_undo(tmp_path, monkeypatch, commit):
    monkeypatch.setenv("ATLAS_TMPDIR", str(tmp_path))
    p = torch.tensor([-0., 1., 2., -5., 3., 4., .25], dtype=torch.bfloat16)
    original = p.clone()
    specs = [ParameterEditSpec("p", "scale", .5, 2, 7), ParameterEditSpec("p","set", 3., 0, 2)]
    with apply_parameter_edit({"p":p}, specs, 1, journal_chunk_bytes=5) as tx:
        assert [r["rollback_storage"]["journal_bytes"] for r in tx.readings] == [10,4]
        assert all(r["rollback_storage"]["largest_transfer_bytes"] == 4 for r in tx.readings)
        for row in tx.readings:
            start, stop = row["flat_range"]
            assert row["before_digest"] == "sha256:"+score_digest(original[start:stop], 2)
        if commit:
            tx.commit()
    if commit:
        torch.testing.assert_close(p[2:], original[2:]*.5)
    else:
        assert torch.equal(p.view(torch.uint8), original.view(torch.uint8))
    assert not list(tmp_path.iterdir())


def test_failed_disk_commit_restores_all_bits_and_removes_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR", str(tmp_path))
    p = torch.tensor([-0., 4., 7., 65000., -5.], dtype=torch.float16)
    original = p.clone()
    with pytest.raises(ValueError, match="non-finite"):
        with apply_parameter_edit({"p":p}, [ParameterEditSpec("p","scale",20)], 1, journal_chunk_bytes=5) as tx:
            tx.commit()
    assert torch.equal(p.view(torch.uint8), original.view(torch.uint8))
    assert not list(tmp_path.iterdir())


def test_scale_uses_the_actual_parameter_precision():
    p = torch.arange(5, dtype=torch.float64)
    with apply_parameter_edit({"p":p}, [ParameterEditSpec("p", "scale", 1e40)], 1) as tx:
        tx.commit()
    assert torch.equal(p, torch.arange(5, dtype=torch.float64) * 1e40)


def test_wrapper_rejecting_tail_during_decode_replays_uncorrupted_prefix(monkeypatch):
    class Wrapper(PrefixModel):
        def forward(self,input_ids,past_key_values=None,use_cache=False,logits_to_keep=None):
            if past_key_values is not None and logits_to_keep:
                past_key_values["state"].fill_(1e5)
                raise TypeError("downstream got an unexpected keyword argument 'logits_to_keep'")
            return super().forward(input_ids,past_key_values,use_cache)

    net = Wrapper()
    request,_ = station(net,monkeypatch)
    opened = request("open", model="wrapped", input_ids=[0,1])
    step = request("step", **at(opened))
    actual = request("peek", **at(step),include_logits=True)
    assert actual["forward"] == "prefill"
    assert "unexpected keyword" in actual["readout_storage"]["last_position_rejection"]
    assert actual["logits"] == net(torch.tensor([step["tokens"]])).logits[0,-1].tolist()
