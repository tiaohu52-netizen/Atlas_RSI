"""Build the compact scientific record from frozen requests, independent replays and the full census."""
import argparse
from pathlib import Path

from examples.measure_edit_locality import checksum,save
from examples.transfer_confirmation import read


def export(root,destination,census_dir):
    primary,tail=root/"locality",root/"tail"
    protocol=read(primary/"protocol.json")
    second=read(tail/"protocol.json")
    result={"first_protocol_sha256":checksum(primary/"protocol.json"),
            "followup_protocol_sha256":checksum(tail/"protocol.json"),
            "horizon":protocol["horizon"],"family_alpha":second["family_alpha"],"models":{}}
    for name,entry in protocol["models"].items():
        reference=read(primary/(name+"-request.json"))
        case_defs={c["name"]:c for c in reference["cases"]}
        r=read(primary/(name+".json"))
        s=read(tail/(name+".json"))
        replay=read(primary/(name+"-replay.json"))
        replay_tail=read(tail/(name+"-replay.json"))
        if (entry["request_sha256"]!=checksum(primary/(name+"-request.json")) or
            entry["request_sha256"]!=replay["request_sha256"] or
            second["models"][name]["request_sha256"]!=replay_tail["request_sha256"]):
            raise ValueError("replay differs from frozen selection")
        if not (r["parent_restored"] and s["parent_restored"] and replay["parent_verified"] and replay_tail["parent_verified"]):
            raise ValueError("missing restoration check")
        record={"parent_sha256":r["parent_sha256"],"candidate_sha256":r["candidate_sha256"],
                "primary_forwards":r["forward_calls"],"tail_forwards":s["forward_calls"],"materials":{}}
        for material,row in r["cases"].items():
            b=row["continuation"]
            result_1=b["trace"][0]
            record["materials"][material]=dict(prefix=row["prefix"],sources=entry["materials"][material],
                reference_weights=case_defs[material]["reference_weights"],
                comparison_weights=case_defs[material]["comparison_weights"],target_shift=row["target_shift"],
                first_tv_lower=result_1["lower"],two_step_interval=[b["lower"],b["upper"]],
                checked_prefixes=b["queried_prefixes"],independent_replay=replay["cases"][material])
        m,case=next(iter(s["cases"].items()))
        t=case["continuation"]["tail_sampling"]
        record["tail_integration"]={"material":m,"conditional_report_sha256":checksum(tail/(name+".json")),
            "point":t["point_estimate"],"confidence_interval":t["confidence_interval"],"alpha":t["alpha"],
            "draws":t["samples"],"distinct_tail_indices":t["distinct_tail_indices"],"draw_source":t["draw_source"],
            "deterministic_interval":t["deterministic_interval"],"independent_replay":replay_tail["cases"][m]}
        result["models"][name]=record
    full=read(census_dir/"report.json")
    c=dict(full["census"])
    arr=c.pop("first_token_integrals")
    if checksum(Path(arr["path"]))!=arr["sha256"]:
        raise ValueError("census integrals changed")
    result["census"]={**full,"census":dict(c,integrals_sha256=arr["sha256"])}
    events=root/"events"
    event_plan=read(events/"protocol.json")
    event_models={}
    for name,spec in event_plan["models"].items():
        event=read(events/(name+".json"))
        replay=read(events/(name+"-replay.json"))
        if (replay["request_sha256"]!=spec["request_sha256"] or not replay["parent_verified"]
                or not event["parent_restored"]):
            raise ValueError("canonical event replay lacks a verified request or restored parent")
        measured=event["cases"]["canonical_text_event"]["continuation"]
        event_models[name]={"reference":spec,"parent_sha256":event["parent_sha256"],"edit_sha256":event["candidate_sha256"],
            "forward_calls":event["forward_calls"],"queried_prefixes":measured["queried_prefixes"],
            "measured":{k:measured[k] for k in ("parent","edited","edited_minus_parent")},
            "independent_replay":replay["cases"]["canonical_text_event"]}
    result["canonical_text_event"]={**event_plan,"models":event_models}
    save(destination,result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("out",type=Path);p.add_argument("--census",type=Path,required=True)
    a=p.parse_args();export(a.root,a.out,a.census)
