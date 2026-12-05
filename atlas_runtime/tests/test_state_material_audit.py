import numpy as np
import pytest
import json

from atlas_runtime.state_material_audit import evaluate,stratified
from atlas_runtime.state_response_bank import save_bank


def test_policy_value_separates_timing_amplitude_and_undo(tmp_path):
    ids=["a","b","c","d"]
    x=np.tile([1.,0.,1.,0.],4)
    zero=np.ones(len(x))
    # Dose 0.5 at high-state boundaries is beneficial, holding it at low boundaries is harmful.
    half=zero+np.where(x>0,-.2,.4)
    full=zero+np.where(x>0,-.1,.8)
    ref=save_bank(tmp_path/"bank.npz",features=x[:,None],losses=np.stack([zero,half,full],axis=1),
        offsets=np.arange(0,17,4),document_ids=np.array(ids),feature_names=np.array(["hidden"]),
        amplitudes=np.array([0.,.5,1.]),parent_sha256="p",edit_sha256="e",panel_sha256="f")
    req=dict(bank=ref,materials={"first":ids[:2],"second":ids[2:]},material_weights={"first":.5,"second":.5},
        parent_sha256="p",edit_sha256="e",panel_sha256="f",bootstrap=dict(seed=7,level=.95,draws=64),
        policy=dict(amplitudes=[0.,.5,1.],tree=dict(feature="hidden",threshold=.5,low=dict(action=0.),high=dict(action=.5))))
    r=evaluate(req)
    assert r["primary_pass"] and r["material_equal"]["state"]["mean"]==pytest.approx(-.1)
    assert r["material_equal"]["state_minus_delay_one_withdrawal"]["mean"]==pytest.approx(-.2)
    assert r["material_equal"]["state_minus_full_on_same_boundaries"]["mean"]==pytest.approx(-.05)
    assert r["materials"]["first"]["withdrawals"]==4
    assert r["material_equal"]["state_minus_permutation"]["mean"]==0
    with pytest.raises(ValueError,match="different frozen"):
        evaluate(dict(req,parent_sha256="wrong"))
    with pytest.raises(ValueError,match="exactly one"):
        evaluate(dict(req,materials={"a":ids,"b":ids[:1]}))


def test_material_weight_is_not_document_or_token_count():
    r=stratified({"a":[-.2]*2,"b":[.8]*50},{"a":.5,"b":.5},dict(seed=2,draws=60,level=.95))
    assert r["mean"]==pytest.approx(.3) and r["interval"]==pytest.approx([.3,.3])


def test_observation_profile_can_only_be_recovered_from_its_actual_worker_attempt(tmp_path):
    from atlas_runtime.state_material_audit import _recorded_profile
    from atlas_runtime.state_response_bank import checksum
    bank={"path":str(tmp_path/"data.npz"),"sha256":"a"}
    profile=dict(prefix_shape="fixed_blocks",sequence_block=96,vocab_block=4096,padding_id=0)
    raw=tmp_path/"result.ndjson"
    raw.write_text(json.dumps({"done":{"output":{"value":{"bank":bank,"prefix_shape":"fixed_blocks"}}}}),encoding="utf8")
    task=tmp_path/"task.json"
    attempt=dict(number=2,status="ready",artifact=str(raw),request={"request":dict(profile,op="state_response_bank",bank_path=bank["path"])})
    task.write_text(json.dumps(dict(steps=[dict(id="bank",attempts=[attempt])])),encoding="utf8")
    ref=dict(task_file=str(task),task_sha256=checksum(task),step="bank",attempt=2,artifact_sha256=checksum(raw))
    assert _recorded_profile(ref,bank)==profile
    with pytest.raises(ValueError,match="does not attest"):
        _recorded_profile(ref,dict(bank,sha256="b"))
    raw.write_text("{}",encoding="utf8")
    with pytest.raises(ValueError,match="unverified"):
        _recorded_profile(ref,bank)
