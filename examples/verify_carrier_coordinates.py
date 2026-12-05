"""Summarize byte-verified physical interventions, preserving model and native precision separately."""
import argparse
import json
import math
from pathlib import Path

from examples.state_materials import MODELS
from examples.transfer_confirmation import read,sha


def verify(root):
    lock=read(root/"controller-lock.json")["direction_and_input"]
    result={}
    for key in MODELS:
        d=root/"coordinates"/key
        q=read(d/"report.json"); panel=read(d/"protocol.json")
        assert q["stored_state_restored"] and q["base_sha256"]==lock[key]["model_sha256"] and q["edit_sha256"]==lock[key]["edit_sha256"]
        assert sha(d/"panel.jsonl")==panel["panel_sha256"]
        ranks=q["target_ranks_among_selected_rows"]
        positions=read(d/"positions.json")
        assert positions["stored_state_restored"] and positions["edits_sha256"]==q["edit_sha256"]
        case=dict(rows=q["rows"],width=q["width"],norms=q["norms"],orientation=q["orientation"],forwards=q["forwards"],
               shared_input_output=q["shared_input_output"],relabel_max_abs=q["relabel_max_abs"],
               tested_prefixes=len(q["relabel_samples"]),natural_targets_in_affected_vocabulary=len(ranks),
               native_mean_target_rank=math.fsum(x["native"] for x in ranks)/len(ranks),
               shuffled_mean_target_rank=math.fsum(x["reassigned"] for x in ranks)/len(ranks),
               mean_effect_across_positions={arm:math.fsum(v["mean_delta_nll"]*v["count"] for v in g.values())/
                                            sum(v["count"] for v in g.values()) for arm,g in q["by_arm"].items()},
               by_arm=q["by_arm"],parent=q["base_sha256"],candidate=q["edit_sha256"],native_source_sha256=sha(d/"report.json"),
               positional_effect=positions["offsets"],native_position_zero_error=positions["explicit_zero_max_error"])
        assert q["relabel_max_abs"]["mapped"]<q["relabel_max_abs"]["wrong_row"]
        if key!="source":
            lifted=read(d/"positions-float.json")
            assert lifted["panel"]==positions["panel"] and lifted["edits_sha256"]==positions["edits_sha256"]
            assert lifted["stored_state_restored"] and lifted["additional_float32_bytes"]>0
            case["same_stored_bits_in_fp32"]=lifted["offsets"]
            case["fp32_working_copy_bytes"]=lifted["additional_float32_bytes"]
        result[key]=case
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("evidence",type=Path)
    a=p.parse_args()
    a.evidence.write_text(json.dumps(verify(a.root),ensure_ascii=False,indent=2)+"\n",encoding="utf8")
