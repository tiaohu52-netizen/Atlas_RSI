"""Independently verify resident studies against closed-form logits and the frozen held-out design."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def verify(root):
    def load(name):
        return json.loads((root/name).read_bytes())
    def close(x,y,atol=1e-7):
        assert math.isclose(x,y,rel_tol=0,abs_tol=atol),(x,y)
    record = {}
    for kind in ("analytic","pretrained","shift"):
        report = load(kind+"/report.json")
        assert report["load_counts"] == {"attempts":1,"loads":1,"hits":0}
        assert report["peak_spilled_bytes"] > 0 and report["projection_storage"] == "disk"
        rows = report["outputs"]
        line = dict(load_counts=report["load_counts"],forwards=sum(s["forwards"] for s in report["steps"]),
                    process_peak_rss_bytes=report["final_memory"]["process_peak_rss_bytes"],
                    peak_spilled_bytes=report["peak_spilled_bytes"],
                    report_sha256=hashlib.sha256((root/kind/"report.json").read_bytes()).hexdigest())
        record[kind] = line
        if kind == "shift":
            freeze=load("shift/freeze.json")
            assert set(freeze["documents"]["development"]).isdisjoint(freeze["documents"]["audit"])
            for name in ("development","audit"):
                res = rows[name]
                assert res["candidate_edits_sha256"]==freeze["candidate_edits_sha256"]
                assert set(res["block_changes"])==set(freeze["documents"][name])
                assert res["measured_forward_calls"]==2*3*12 and not res["committed"]
                for group in res["changes"]:
                    close(res["changes"][group], math.fsum(b[group] for b in res["block_changes"].values())/12)
                line[name]=dict(changes=res["changes"],shifts=res["shifts"],panel_digests=res["panels"])
            assert all(s["revision"] in (None,0) for s in report["steps"])
            line["documents"]=rows["documents"]
            assert rows["documents"]["total_assignments"]==math.comb(24,12)
            line["freeze"]=freeze
            continue
        get=lambda k:rows[k]["research"]
        assert rows["advance"]["prediction_reused"] and rows["endtoken"]["prediction_reused"]
        assert get("revisit")["recursion"]["prior_status"]=="prediction only"
        assert not get("revisit")["committed"] and rows["search"]["position"]==rows["base"]["position"]
        state=get("score2")["continuation"]["score"]
        assert state["events"]==2
        exact=-math.log(math.fsum(state["prior"][k]*math.exp(-v) for k,v in state["cumulative"].items()))
        close(state["mixed_nll"],exact,1e-12)
        assert exact<=get("score2")["mixture_nll_upper"]
        s,t=get("search"),get("train")
        line.update(base_model_digest=rows["base"]["base_model_digest"],axes=s["axes"],
                    fit=[s["baseline_fit"],s["candidate_fit"]],validation=[s["validation_before"],s["validation_candidate"]],
                    search_committed=s["committed"],training_committed=t["committed"],training_step=t["chosen_step"],
                    train_validation=[t["validation_before"],t["validation_after"]],journal_bytes=s["journal_bytes"],
                    child_queries=[get(k)["recursion"]["virtual_calls"] for k in ("search","revisit")],
                    prequential_mixture_nll=exact,prequential_upper=get("score2")["mixture_nll_upper"],
                    revisions={k:rows[k]["revision"] for k in ("base","search","train","revisit")},
                    kl_at_fixed_prefix=rows["changed"]["distribution"]["kl_reference_to_current_nats"])
        if kind=="analytic":
            loss=lambda x:math.log(12)+math.log(math.cosh(x))-x
            close(s["baseline_fit"],loss(0))
            close(s["candidate_fit"],loss(1))
            close(line["kl_at_fixed_prefix"], math.log(math.cosh(1)))
            close(get("coordinate")["value"],1)
            close(t["validation_after"],loss(1+1-math.tanh(1)),3e-6)
            assert not get("reject")["committed"] and line["revisions"]=={"base":0,"search":1,"train":2,"revisit":2}
            g=get("guarded")["shift_guard"]
            assert not get("guarded")["committed"] and g["nominal"]<0<g["witness_mean"]
            line["guarded_edit"]=g
        else:
            assert s["candidate_fit"] < s["baseline_fit"] and s["validation_candidate"] > s["validation_before"]
            assert not s["committed"] and not t["committed"] and set(line["revisions"].values())=={0}
    return record


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("evidence",type=Path)
    args=parser.parse_args()
    args.evidence.write_text(json.dumps(verify(args.directory),indent=2,ensure_ascii=False)+"\n",encoding="utf8")
