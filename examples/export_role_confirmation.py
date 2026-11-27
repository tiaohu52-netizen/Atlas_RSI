"""Independently verify the preregistration, measured doses and paired document arithmetic."""
import argparse
import json
from pathlib import Path

import numpy as np

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.state_control import actions
from atlas_runtime.state_response_bank import checksum
from examples.transfer_confirmation import freeze,read,sha


def export(root,out):
    directory=root/"reversal"/"role-confirmation"
    proto=read(directory/"protocol.json")
    req=read(directory/"confirmation-request.json")
    report=read(directory/"confirmation.json")
    bound=read(root/"frozen.json")
    if (sha(directory/"protocol.json")!=report["protocol_sha256"] or sha(root/"frozen.json")!=proto["policies_sha256"]
            or sha(directory/"sources.jsonl")!=proto["source_sha256"] or sha(directory/"tokens.jsonl")!=proto["tokens_sha256"]
            or req["primary"]!=proto["primary_policy"] or req["materials"]!=proto["materials"]):
        raise ValueError("model execution, external data or physical schedule changed after preregistration")
    if not all(report[k] for k in ("parent_zero_dose_equal","parent_state_features_equal","retied_parent_verified",
                                    "physical_receipts_equal")):
        raise ValueError("native role or parent control failed")
    pairs={}
    for tag in ("tied","readout_only"):
        measured=report[tag];ref=measured["bank"]
        if not measured["parent_restored"] or measured["resources"]["emitted_tokens"]!=0 or checksum(ref["path"])!=ref["sha256"]:
            raise ValueError("missing or altered measured bank")
        with np.load(ref["path"],allow_pickle=False) as f:
            pairs[tag]={k:f[k] for k in ("losses","document_ids","offsets","features","feature_names","amplitudes","parent_sha256","edit_sha256","panel_sha256")}
            if f["panel_sha256"].item()!=proto["tokens_sha256"] or f["edit_sha256"].item()!=req["edit"]["expected_candidate_sha256"]:
                raise ValueError("external target or frozen weight bytes changed")
    a,b=pairs.values()
    if a["parent_sha256"].item()==b["parent_sha256"].item():raise ValueError("alias topology lost")
    for key in ("document_ids","offsets","features","feature_names","amplitudes"):
        if not np.array_equal(a[key],b[key]):raise ValueError("unmatched parent scores or observations")
    if not np.array_equal(a["losses"][:,0],b["losses"][:,0]) or a["amplitudes"][0]!=0:
        raise ValueError("parent losses are not matched")
    max_error=0.
    for tag,pol in req["policies"].items():
        if pol!=bound[tag] or digest(pol)!=report["policies"][tag]["policy_sha256"]:
            raise ValueError("policy differs from the frozen reference")
        level=actions(pol,a["feature_names"].tolist(),a["features"])
        arm=np.array([pol["amplitudes"].index(x) for x in level]);row=np.arange(len(level))
        tied_delta=a["losses"][row,arm]-a["losses"][:,0]; readout_delta=b["losses"][row,arm]-b["losses"][:,0]
        for i,doc in enumerate(a["document_ids"]):
            v=report["policies"][tag]["docs"][str(doc)]; lo,hi=a["offsets"][i:i+2]
            expected={"tied_vs_parent":tied_delta[lo:hi].mean(),"readout_vs_parent":readout_delta[lo:hi].mean(),
                      "readout_vs_tied":(readout_delta[lo:hi]-tied_delta[lo:hi]).mean()}
            for k,n in expected.items():max_error=max(max_error,abs(float(n)-v[k]))
    if max_error>1e-12:raise ValueError("per-document independent arithmetic differs")
    primary=report["policies"][proto["primary_policy"]]["contrasts"]
    verdict=all(primary[k]["pooled"]["interval"][1]<0 for k in ("readout_vs_parent","readout_vs_tied"))
    if verdict!=report["adopt"]:raise ValueError("decision differs from registered rule")
    docs={r["document"]:r["source"] for line in (directory/"sources.jsonl").read_bytes().splitlines() if (r:=json.loads(line))}
    freeze(out,dict(protocol=proto,measurement=report,native_request_sha256=sha(directory/"confirmation-request.json"),
                    native_report_sha256=sha(directory/"confirmation.json"),sources=docs,
                    independently_recalculated_max_abs_doc_error=max_error,
                    scope="one model and the registered equal mixture of these source collections; observed external NLL, fixed numerical shape"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path);parser.add_argument("output",type=Path);args=parser.parse_args()
    export(args.root.resolve(),args.output)
