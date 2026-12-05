import pytest

from atlas_runtime.transfer_evaluation import evaluate


def run(arms):
    return evaluate(arms, ["a","b"],group_weights={"x":.75,"y":.25},draws=64,level=.95,seed=7,
                    reference_arm="old")


def test_document_strata_and_shared_arm_draws():
    rows=lambda prefix,n: {prefix+str(i):{"x":i,"y":-3*i} for i in range(n)}
    parent={"a":rows("doc",3),"b":rows("other",5)}
    new={p:{k:dict(x=v["x"]-2,y=v["y"]+2) for k,v in docs.items()} for p,docs in parent.items()}
    report=run({"old":parent,"candidate":new})
    assert report["versus_parent"]["old"]["primary_interval"]==[0,0]
    assert report["versus_parent"]["candidate"]["primary_interval"]==[-1,-1]
    assert report["versus_reference"]["candidate"]["primary_pass"]


def test_document_overlap_missing_group_and_unpaired_input_are_rejected():
    s={"1":{"x":0,"y":1},"2":{"x":0,"y":3}}
    with pytest.raises(ValueError,match="overlap"):
        run({"old":{"a":s,"b":s}})
    other={"3":{"x":0,"y":1},"4":{"x":0}}
    with pytest.raises(ValueError,match="coordinates"):
        run({"old":{"a":s,"b":other}})
